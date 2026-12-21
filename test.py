from __future__ import annotations

import copy
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from data import get_dataset, get_ood_loaders
from model import build_prior_model, get_model, initialize_bnn_prior
from prior import ORDER_ALGORITHMS, PAPER_SCORES
from utils import amp_context, load_config, set_seed, training_rng_state


def main(path, output_dir=None):
    args = load_evaluation_config(path, output_dir)
    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu' and getattr(args, 'amp_dtype', 'off') == 'bf16':
        logger.info('Using FP32 for CPU evaluation')
        args.amp_dtype = 'off'
    model = build_evaluation_model(args, device, logger)
    model.load_state_dict(load_model_weights(args.best_model_path))
    _, _, test_loader = get_dataset(args, logger)
    ood_loaders = get_ood_loaders(args, logger)
    return evaluate(model, test_loader, ood_loaders, device, args, logger)


def evaluate(model, test_loader, ood_loaders, device, args, logger, *, dnn_metrics=None):
    """Evaluate each dataset once, sharing the ID predictions across all metrics."""
    model.to(device).eval()
    mean_model = posterior_mean_model(model, args, logger) if getattr(args, 'decompose', False) else None
    mc_runs = getattr(args, 'eval_mc_runs', 30) if args.type == 'uni' else 1
    options = dict(device=device, mc_runs=mc_runs, amp=amp_context(args, device))

    set_seed(args.seed)
    if getattr(args, 'prior_only', False):
        torch.manual_seed(stable_condition_seed(args.seed, 'id', args.data))
    clean = evaluate_loader(model, test_loader, description=args.data, collect_classification=True,
                            mean_model=mean_model, **options)
    id_metrics = {
        'accuracy': compute_accuracy(clean),
        'nll': compute_nll(clean),
        'ece': compute_ece(clean),
    }
    if clean.decomposition:
        id_metrics.update(clean.decomposition)
    logger.info('ID %s %s', args.data, id_metrics)

    ood_metrics = {}
    for name, loader in ood_loaders.items():
        torch.manual_seed(stable_condition_seed(args.seed, 'ood', name))
        shifted = evaluate_loader(model, loader, description=name, collect_classification=False, **options)
        ood_metrics[name] = {
            'auroc_entropy': compute_auroc(clean.scores.entropy, shifted.scores.entropy),
            'fpr95_entropy': compute_fpr95(clean.scores.entropy, shifted.scores.entropy),
        }
        logger.info('OOD %s %s', name, ood_metrics[name])

    return save_results(args, id_metrics, ood_metrics, mc_runs, dnn_metrics, logger)


def compute_accuracy(evaluation):
    return evaluation.predictions.eq(evaluation.targets).float().mean().item()


def compute_nll(evaluation):
    # Weight the final, possibly shorter batch by its sample count.
    return evaluation.nll_sum / len(evaluation.targets)


def compute_ece(evaluation, n_bins=15):
    confidence = evaluation.scores.msp.numpy()
    correct = evaluation.predictions.eq(evaluation.targets).numpy()
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges, edges[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs(confidence[mask].mean() - correct[mask].mean())
    return float(ece)


def compute_auroc(id_entropy, ood_entropy):
    labels = np.r_[np.zeros(len(id_entropy)), np.ones(len(ood_entropy))]
    scores = torch.cat([id_entropy, ood_entropy]).float().cpu().numpy()
    return float(roc_auc_score(labels, scores))


def compute_fpr95(id_entropy, ood_entropy):
    """Fraction of OOD samples accepted at the strict 95% ID retention threshold."""
    clean = id_entropy.detach().float().cpu().numpy()
    ood = ood_entropy.detach().float().cpu().numpy()
    if not clean.size or not ood.size or not np.isfinite(clean).all() or not np.isfinite(ood).all():
        raise ValueError('FPR95 requires non-empty, finite ID and OOD scores')
    threshold = np.sort(-clean)[round(0.05 * clean.size)]
    return float(np.mean(-ood > threshold))


@dataclass(frozen=True)
class UncertaintyScores:
    msp: torch.Tensor | None
    entropy: torch.Tensor
    mi: torch.Tensor | None = None


@dataclass(frozen=True)
class LoaderEvaluation:
    scores: UncertaintyScores
    predictions: torch.Tensor | None
    targets: torch.Tensor | None
    nll_sum: float
    brier_sum: float | None = None
    decomposition: dict[str, float] | None = None


@torch.inference_mode()
def evaluate_loader(model, loader, *, device, mc_runs, description, collect_classification,
                    amp=None, mean_model=None, max_samples=None, corruption_metrics=False):
    """Use the same posterior draws for prediction and Table 3 decomposition."""
    model.eval()
    if amp is None:
        amp = torch.autocast(device.type, enabled=False)
    if mean_model is not None:
        if not collect_classification:
            raise ValueError('Posterior decomposition requires labeled data')
        mean_model.to(device).eval()
        mean_loss = torch.zeros((), device=device, dtype=torch.float64)
        sample_loss = torch.zeros_like(mean_loss)

    confidence, entropy, predictions, labels, mi = [], [], [], [], []
    nll_sum = brier_sum = 0.0
    count = 0
    for images, targets in tqdm(loader, desc=description):
        if max_samples is not None:
            images, targets = images[:max_samples - count], targets[:max_samples - count]
        images = images.to(device, non_blocking=True)
        if collect_classification:
            targets = targets.to(device, non_blocking=True)
        if mean_model is not None:
            with amp:
                mu_logits = mean_model(images)
            mean_loss += F.cross_entropy(mu_logits.float(), targets, reduction='sum')

        samples = []
        for _ in range(mc_runs):
            with amp:
                output = model(images)
            logits = (output[0] if isinstance(output, tuple) else output).float()
            samples.append(logits.softmax(dim=1))
            if mean_model is not None:
                sample_loss += F.cross_entropy(logits, targets, reduction='sum')

        draws = torch.stack(samples)
        probs = draws.mean(0)
        uncertainty = -(probs * (probs + 1e-8).log()).sum(1)
        entropy.append(uncertainty.cpu())
        if collect_classification:
            conf, pred = probs.max(1)
            confidence.append(conf.cpu())
            predictions.append(pred.cpu())
            labels.append(targets.cpu())
            nll_sum += F.nll_loss(probs.clamp_min(1e-12).log(), targets, reduction='sum').item()
            if corruption_metrics:
                sample_entropy = -(draws * (draws + 1e-8).log()).sum(2)
                mi.append((uncertainty - sample_entropy.mean(0)).cpu())
                brier_sum += (probs - F.one_hot(targets, probs.size(1))).square().sum(1).sum().item()
        count += images.size(0)
        if max_samples is not None and count >= max_samples:
            break

    if not count:
        raise ValueError(f'Empty evaluation dataset: {description}')
    decomposition = None
    if mean_model is not None:
        l_mu, l_bma = mean_loss.item() / count, nll_sum / count
        decomposition = dict(l_mu=l_mu, l_samples=sample_loss.item() / (count * mc_runs),
                             l_bma=l_bma, delta_bma=l_mu - l_bma)
    scores = UncertaintyScores(torch.cat(confidence) if confidence else None, torch.cat(entropy),
                               torch.cat(mi) if mi else None)
    return LoaderEvaluation(scores, torch.cat(predictions) if predictions else None,
                            torch.cat(labels) if labels else None, nll_sum,
                            brier_sum if corruption_metrics else None, decomposition)


def save_results(args, id_metrics, ood_metrics, mc_runs, dnn_metrics, logger):
    info = dict(getattr(args, 'training_settings', {}))
    info.update(type=args.type, model=args.model, data=args.data, ood=args.ood)
    if getattr(args, 'pretrained_weight', None):
        info['weight'] = args.pretrained_weight
    if getattr(args, 'prior_type', None):
        info['prior_type'] = args.prior_type
    prior_only = getattr(args, 'prior_only', False)
    if prior_only:
        info.update(method='prior-only', bn_calibration=args.bn_calibration,
                    calibration=getattr(args, 'calibration', None))
    else:
        checkpoint = getattr(args, 'best_model_path', None) or Path(args.log_path) / 'best_nll_model.pth'
        info['best_model_path'] = str(Path(checkpoint).resolve())

    info.update(test_date=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                eval_mc_runs=mc_runs, eval_bs=args.bs, eval_seed=args.seed)
    if dnn_metrics is not None:
        info['dnn_acc'], info['dnn_loss'] = map(float, dnn_metrics)

    if ood_metrics:
        info['fpr95_definition'] = 'OOD acceptance at 95% ID retention (strict confidence threshold)'
        info['ood_average'] = {key: float(np.mean([v[key] for v in ood_metrics.values()]))
                               for key in ('auroc_entropy', 'fpr95_entropy')}
    result = {'info': info, 'id_performance': id_metrics, 'ood_performance': ood_metrics}
    path = Path(args.log_path) / 'result.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as output:
        json.dump(result, output, indent=4)
    logger.info('Saved results to %s', path)
    return result


@torch.no_grad()
def calibrate_batchnorm(args, model, train_loader, device):
    """Reestimate BN statistics from unlabeled inputs with fresh prior draws."""
    bn_layers = {
        name: module for name, module in model.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
        and module.track_running_stats
    }
    seed = stable_condition_seed(args.seed, 'bn_calibration', args.data) % (2**32)
    info = {
        'status': 'skipped_no_batchnorm' if not bn_layers else 'calibrated',
        'method': 'sample_weighted_average_of_training_batch_moments',
        'bn_layer_names': list(bn_layers), 'num_bn_layers': len(bn_layers),
        'num_batches': 0, 'num_samples': 0, 'max_batches': args.bn_calibration_batches,
        'seed': seed, 'labels_used': False, 'affine_parameters_updated': False,
        'posterior_parameters_updated': False, 'weight_draws_per_batch': 1,
    }
    if not bn_layers:
        return info
    saved_stats = {
        name: {key: getattr(module, key).detach().clone()
               for key in ('running_mean', 'running_var', 'num_batches_tracked')}
        for name, module in bn_layers.items()
    }
    saved_modes = {module: module.training for module in model.modules()}
    saved_momenta = {module: module.momentum for module in bn_layers.values()}
    rng_state = training_rng_state(train_loader)
    generator = getattr(train_loader, 'generator', None)
    amp = amp_context(args, device)
    completed = False
    try:
        set_seed(seed)
        if generator is not None:
            generator.manual_seed(seed)
        model.eval()
        for module in bn_layers.values():
            module.reset_running_stats()
            module.train()
        batch_count = min(len(train_loader), args.bn_calibration_batches)
        for images, _ in tqdm(train_loader, total=batch_count, desc='BN calibration (training inputs)'):
            batch_size = images.shape[0]
            for module in bn_layers.values():
                module.momentum = batch_size / (info['num_samples'] + batch_size)
            with amp:
                output = model(images.to(device, non_blocking=True))
            logits = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.isfinite(logits).all():
                raise ValueError('Non-finite logits during BN calibration')
            info['num_samples'] += int(batch_size)
            info['num_batches'] += 1
            if info['num_batches'] >= batch_count:
                break
        if not info['num_batches']:
            raise ValueError('Cannot calibrate BN with an empty training loader')
        for name, module in bn_layers.items():
            if not torch.isfinite(module.running_mean).all() or not torch.isfinite(module.running_var).all():
                raise ValueError(f'Non-finite calibrated BN statistics: {name}')
        completed = True
        return info
    finally:
        if not completed:
            for name, module in bn_layers.items():
                for key, value in saved_stats[name].items():
                    getattr(module, key).copy_(value)
        for module, momentum in saved_momenta.items():
            module.momentum = momentum
        for module, training in saved_modes.items():
            module.training = training
        training_rng_state(train_loader, rng_state)


def stable_condition_seed(base_seed: int, role: str, dataset_name: str) -> int:
    digest = hashlib.sha256(
        f"{base_seed}:{role}:{dataset_name}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def load_model_weights(path):
    """Read a saved state dict or the model inside a training checkpoint."""
    # NumPy's MT19937 state is part of checkpoint_latest.pt.
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.UInt32DType]):
        state = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f'Expected model weights at {path}')
    return state.get('model_state_dict', state.get('state_dict', state))


def load_evaluation_config(path, output_dir=None):
    """Use the training config beside the requested checkpoint."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / 'best_nll_model.pth'
    elif path.name == 'config.txt':
        path = path.with_name('best_nll_model.pth')
    settings = load_config(path.with_name('config.txt'))
    args = SimpleNamespace(**settings)
    args.training_settings = settings
    args.pretrained_weight = settings.get('weight')
    args.best_model_path = str(path)
    args.log_path = str(output_dir or path.parent)
    args.eval_mc_runs = 30 if args.type == 'uni' else 1
    args.decompose = (args.type == 'uni' and settings.get('data') == 'cifar10'
                      and settings.get('prior_type') == 'normal' and bool(args.pretrained_weight))

    if settings.get('method') == 'ours':
        if settings.get('order') not in ORDER_ALGORITHMS:
            raise ValueError(f"Unsupported prior order: {settings.get('order')}")
        if args.order != 'opposite' and settings.get('precision_mapping') != 'eq10':
            raise ValueError('Expected an Eq. 10 training run for proposed or shuffled priors')
        if settings.get('score') not in PAPER_SCORES:
            raise ValueError(f"Unsupported sensitivity score: {settings.get('score')}")
    return args


def build_evaluation_model(args, device, logger):
    """Only centered spike-and-slab needs the source DNN for prediction."""
    if args.type == 'dnn':
        return get_model(args, logger)
    if not getattr(args, 'pretrained_weight', None) or args.prior_type not in ('horseshoe', 'spike-and-slab'):
        return get_model(args, logger)

    source = copy.copy(args)
    source.type = 'dnn'
    dnn = get_model(source, logger)
    if args.prior_type == 'horseshoe':
        # The structured posterior stores its anchors in the state dict.
        return build_prior_model(dnn, args, device, logger)
    dnn.load_state_dict(load_model_weights(args.pretrained_weight))
    model = get_model(args, logger)
    prior = copy.copy(args)
    prior.sigma0 = 1.0
    initialize_bnn_prior(dnn, model, prior, None)
    return model


def posterior_key_candidates(deterministic_key: str) -> tuple[str, ...]:
    """Return exact and posterior-mean candidates for one DNN state key."""
    candidates = [deterministic_key]
    if deterministic_key.endswith(".weight"):
        prefix = deterministic_key[: -len(".weight")]
        candidates.extend((f"{prefix}.mu_kernel", f"{prefix}.mu_weight"))
    elif deterministic_key.endswith(".bias"):
        prefix = deterministic_key[: -len(".bias")]
        candidates.append(f"{prefix}.mu_bias")
    return tuple(candidates)


def posterior_mean_model(model, args, logger):
    """Rebuild the deterministic network, including learned normalization state."""
    if args.type != 'uni' or args.prior_type != 'normal':
        raise ValueError('Table 3 requires a Gaussian BNN')
    dnn_args = copy.copy(args)
    dnn_args.type = 'dnn'
    dnn = get_model(dnn_args, logger)
    target = getattr(dnn, 'base_model', dnn)
    source = getattr(model, 'base_model', model)
    posterior = source.state_dict()
    state = {}
    for key in target.state_dict():
        candidate = next((k for k in posterior_key_candidates(key) if k in posterior), None)
        if candidate is None:
            raise ValueError(f'Missing posterior mean or buffer for {key}')
        state[key] = posterior[candidate]
    target.load_state_dict(state)
    return dnn.eval()


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        raise SystemExit('Usage: python test.py RUN_DIR_OR_CHECKPOINT [OUTPUT_DIR]')
    main(*sys.argv[1:])
