"""Sensitivity scores, raw score caches and weight-wise priors."""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, grad, vmap
from tqdm import tqdm

from utils import atomic_torch_save, training_rng_state, checkpoint_sha256

EB_METHODS = ('eb-global', 'eb-diagonal')
SHUFFLE_SEED = 0

ORDER_ALGORITHMS = ('proposed', 'opposite', 'shuffle')
PAPER_SCORES = {
    'second-order': 'MC_GGN_abs',
    'first-order': 'MC_GGN_abs_1st',
    'abs-weight': 'ABS_W',
}


def _derive_mc_ggn_score(score_method, weight, mean_gradient, mc_ggn_diagonal=None):
    """Derive an MC-GGN score from shared raw per-weight statistics."""

    first_order = -weight * mean_gradient
    if score_method == "MC_GGN_abs_1st":
        return first_order.abs()
    if score_method not in ("MC_GGN", "MC_GGN_abs") or mc_ggn_diagonal is None:
        raise ValueError(f"Expected a second-order score with MC-GGN curvature, got {score_method}")
    # Eq. 8 uses the magnitude of the combined loss change. Keep the signed
    # change in the shared raw cache used by the empirical Bayes baselines.
    change = first_order + 0.5 * weight.square() * mc_ggn_diagonal
    return change.abs() if score_method == "MC_GGN_abs" else change


def _weight_layers(model):
    return [(name, layer.weight) for name, layer in model.named_modules()
            if isinstance(layer, (nn.Conv2d, nn.Linear))]


def compute_weight_sensitivities(model, train_loader, device, score_method='MC_GGN', ggn_mc_samples=3, ggn_seed=0):
    """Compute weight magnitudes, first-order scores or shared signed MC-GGN scores."""
    layers = _weight_layers(model)
    if not layers:
        raise ValueError('No convolutional or linear weights found')
    index, params = [], {}
    start = 0
    for name, weight in layers:
        key = f'{name}.weight' if name else 'weight'
        params[key] = weight
        end = start + weight.numel()
        index.append(dict(module_name=name, parameter_name=key, start=start, end=end, shape=tuple(weight.shape)))
        start = end

    info = dict(score_method=score_method, total_weights=start, num_samples=0, num_batches=0)
    if score_method == 'ABS_W':
        weights = torch.cat([w.detach().flatten().cpu() for w in params.values()])
        return weights.abs(), {'weight': weights}, index, info

    def sample_loss(weights, image, label):
        logits = functional_call(model, weights, (image.unsqueeze(0),))
        return nn.functional.cross_entropy(logits, label.unsqueeze(0), reduction='sum')

    gradient_sum = {key: torch.zeros_like(w) for key, w in params.items()}
    use_ggn = score_method == 'MC_GGN'
    if use_ggn:
        sample_grad = vmap(grad(sample_loss), in_dims=(None, 0, 0))
        generator = torch.Generator(device=layers[0][1].device).manual_seed(ggn_seed)
        curvature_sum = {key: torch.zeros_like(w) for key, w in params.items()}
        info.update(ggn_mc_samples=ggn_mc_samples, ggn_seed=ggn_seed)
    elif score_method != 'MC_GGN_abs_1st':
        raise ValueError(f'Unknown cache method {score_method}')

    microbatch = 16
    info.update(dataset_size=len(train_loader.dataset), microbatch_size=microbatch)
    was_training = model.training
    model.eval()
    try:
        for images, labels in tqdm(train_loader, desc=score_method):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            for x, y in zip(images.split(microbatch), labels.split(microbatch), strict=True):
                logits = model(x)
                loss = nn.functional.cross_entropy(logits, y, reduction='sum')
                gradients = torch.autograd.grad(loss, tuple(params.values()))
                for key, gradient in zip(params, gradients):
                    gradient_sum[key] += gradient.detach()
                if not use_ggn:
                    continue

                # Average squared per-example gradients over labels sampled from the DNN.
                probs = logits.detach().softmax(-1)
                draws = torch.multinomial(probs, ggn_mc_samples, replacement=True, generator=generator)
                for draw in draws.unbind(1):
                    sampled = sample_grad(params, x, draw)
                    for key, gradient in sampled.items():
                        curvature_sum[key] += gradient.detach().square().sum(0) / ggn_mc_samples
            info['num_samples'] += len(images)
            info['num_batches'] += 1
    finally:
        model.train(was_training)

    n = info['num_samples']
    if not n:
        raise ValueError('Empty sensitivity data loader')
    values = {'weight': [], 'mean_gradient': [], 'scores': []}
    if use_ggn:
        values['mc_ggn_diagonal'] = []
    for key, param in params.items():
        weight = param.detach()
        gradient = gradient_sum[key] / n
        curvature = curvature_sum[key].div(n).clamp_min_(0) if use_ggn else None
        score = _derive_mc_ggn_score(score_method, weight, gradient, curvature)
        values['weight'].append(weight.flatten().cpu())
        values['mean_gradient'].append(gradient.flatten().cpu())
        values['scores'].append(score.flatten().cpu())
        if use_ggn:
            values['mc_ggn_diagonal'].append(curvature.flatten().cpu())
    stats = {key: torch.cat(parts) for key, parts in values.items()}
    scores = stats.pop('scores')
    if not torch.isfinite(scores).all():
        raise ValueError('Non-finite sensitivity scores')
    return scores, stats, index, info


def _validate_score_index(index, size):
    names = set()
    offset = 0
    for layer in index:
        name, end = layer['module_name'], layer['end']
        if name in names or layer['start'] != offset or end <= offset or end - offset != math.prod(layer['shape']):
            raise ValueError(f'Invalid score index at {name}')
        names.add(name)
        offset = end
    if not names or offset != size:
        raise ValueError('Layer index must cover all scores')
    return index


def normalize_score_cache(cache):
    """Earlier schemas used a shared method prefix on score and index keys."""
    if not isinstance(cache, dict) or "scores" in cache or "score_index" in cache:
        return cache
    prefixes = [key.removesuffix("_scores") for key in cache
                if isinstance(key, str) and key.endswith("_scores")
                and key.removesuffix("_scores") + "_index" in cache]
    if len(prefixes) != 1:
        return cache
    prefix = prefixes[0]
    return dict(cache, scores=cache[prefix + "_scores"], score_index=cache[prefix + "_index"])


def load_score_cache(path, args, dnn, method):
    cache = normalize_score_cache(torch.load(path, map_location='cpu', weights_only=True))
    # Published experiment caches store score metadata under fisher_info.
    info = cache.get('score_info', cache.get('fisher_info'))
    if not info or not {'scores', 'score_statistic', 'score_index'} <= cache.keys():
        raise ValueError('Incomplete score cache')
    if cache.get('score_method', method) != method or info.get('score_method', method) != method:
        raise ValueError('Score cache method mismatch')
    source = cache.get('source_checkpoint')
    if source is not None and source.get('sha256') != checkpoint_sha256(args.weight):
        raise ValueError('Score cache source checkpoint mismatch')

    fields = ['weight']
    if method != 'ABS_W':
        fields.append('mean_gradient')
        # ImageNet loaders may drop the last incomplete batch.
        if info.get('dataset_size') != args.prior_N or not 0 < info.get('num_samples', 0) <= args.prior_N:
            raise ValueError('Score cache training dataset size mismatch')
    if method == 'MC_GGN':
        fields.append('mc_ggn_diagonal')
        if info.get('ggn_mc_samples') != args.ggn_mc_samples or info.get('ggn_seed') != args.ggn_seed:
            raise ValueError('MC-GGN sample count or seed mismatch')

    stats = cache['score_statistic']
    size = cache['scores'].numel()
    if info.get('total_weights') != size or not torch.isfinite(cache['scores']).all():
        raise ValueError('Invalid cached scores')
    for key in fields:
        if key not in stats or stats[key].numel() != size or not torch.isfinite(stats[key]).all():
            raise ValueError(f'Invalid cached statistic {key}')

    # Some experiment caches have no source hash. Check every layer against the DNN.
    index = _validate_score_index(cache['score_index'], size)
    layers = _weight_layers(dnn)
    if len(layers) != len(index):
        raise ValueError('Score cache layer count mismatch')
    for (name, weight), entry in zip(layers, index):
        key = f'{name}.weight' if name else 'weight'
        if (name != entry['module_name'] or tuple(entry['shape']) != weight.shape
                or entry.get('parameter_name', key) != key):
            raise ValueError(f'Score cache layer mismatch at {name}')
        block = stats['weight'].flatten()[entry['start']:entry['end']]
        if not torch.equal(block, weight.detach().flatten().cpu()):
            raise ValueError(f'Score cache source weight mismatch at {name}')
    return cache


def empirical_cdf(scores):
    """Equal scores share the fraction of weights at or below their value."""
    scores = scores.detach().cpu().flatten()
    if not scores.numel() or not torch.isfinite(scores).all():
        raise ValueError('Expected nonempty finite sensitivity scores')
    _, inverse, counts = torch.unique(scores, sorted=True, return_inverse=True, return_counts=True)
    return (counts.cumsum(0).double() / scores.numel())[inverse]


def weight_wise_prior_std(prior_std, score_index):
    std = prior_std.detach().cpu().flatten()
    layers = _validate_score_index(score_index, std.numel())
    if not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Prior standard deviations must be finite and positive")
    return {
        layer["module_name"]: std[layer["start"]:layer["end"]].reshape(layer["shape"])
        for layer in layers
    }


def _within_layer_permutation(score_index, num_scores):
    """Use one CPU generator across layers, as in the Table 4 experiments."""
    if score_index is None:
        raise ValueError("Within-layer shuffle requires a complete score_index")
    layers = _validate_score_index(score_index, num_scores)
    generator = torch.Generator(device="cpu").manual_seed(SHUFFLE_SEED)
    permutation = torch.empty(num_scores, dtype=torch.long, device="cpu")
    for layer in layers:
        start, end = layer["start"], layer["end"]
        permutation[start:end] = start + torch.randperm(end - start, generator=generator, device="cpu")
    return permutation


def apply_prior_ordering(empirical_cdf, mode="proposed", *, score_index=None):
    """Return the coefficient of lambda_max in the precision interpolation."""
    if empirical_cdf.ndim != 1 or not torch.isfinite(empirical_cdf).all():
        raise ValueError("Expected a finite, flat ECDF tensor")
    if mode not in ORDER_ALGORITHMS:
        raise ValueError(f"Unsupported sensitivity ordering mode={mode!r}")

    u = empirical_cdf.detach()
    # Eq. 10 uses 1 - u for lambda_max. Opposite swaps the two coefficients.
    coefficient = u.clone() if mode == "opposite" else 1.0 - u
    if mode == "shuffle":
        permutation = _within_layer_permutation(score_index, u.numel())
        coefficient = coefficient.index_select(0, permutation.to(u.device))
    return coefficient


def sensitivity_prior_std(all_scores, score_index, eta, num_data, ordering_mode='proposed'):
    """Eq. 10 assigns precision u * lambda_min + (1 - u) * lambda_max."""
    if not 0 < eta <= num_data:
        raise ValueError('Expected 0 < eta <= N')
    u = empirical_cdf(all_scores)
    coefficient = apply_prior_ordering(u, ordering_mode, score_index=score_index)
    strong_precision = 1.0 / (eta / num_data)
    std = torch.rsqrt((1.0 - coefficient) + coefficient * strong_precision)
    if all_scores.is_floating_point():
        std = std.to(all_scores.dtype)
    return weight_wise_prior_std(std, score_index), u, coefficient


def compute_sensitivity_prior(args, dnn, train_loader, device, logger):
    """Reuse signed MC-GGN statistics for second-order and optional first-order scoring."""
    score_method = PAPER_SCORES[args.score]
    shared = args.score == 'second-order' or (args.score == 'first-order' and args.score_cache_path)
    method = 'MC_GGN' if shared else score_method
    suffix = f'_S{args.ggn_mc_samples}_seed{args.ggn_seed}' if shared else ''
    requested = args.score_cache_path
    if train_loader is None:
        requested = requested or getattr(args, 'sensitivity_cache_file', None)
    path = Path(requested) if requested else Path(args.weight).with_name(f'score_cache_{method.lower()}{suffix}.pt')
    path = path.expanduser().resolve()

    if path.is_file():
        cache = load_score_cache(path, args, dnn, method)
        scores, stats, index = cache['scores'], cache['score_statistic'], cache['score_index']
        logger.info('Loaded score cache %s', path)
    else:
        if train_loader is None:
            raise FileNotFoundError(f'Missing score cache for resume: {path}')
        rng = training_rng_state(train_loader)
        try:
            scores, stats, index, info = compute_weight_sensitivities(
                dnn, train_loader, device, method, args.ggn_mc_samples, args.ggn_seed)
        finally:
            training_rng_state(train_loader, rng)
        source = dict(path=str(args.weight), sha256=checkpoint_sha256(args.weight))
        cache = dict(scores=scores, score_statistic=stats, score_index=index, score_info=info,
                     score_method=method, source_checkpoint=source)
        atomic_torch_save(cache, path)
        logger.info('Saved score cache %s', path)

    args.sensitivity_cache_file = str(path)
    if shared:
        scores = _derive_mc_ggn_score(score_method, stats['weight'], stats['mean_gradient'], stats['mc_ggn_diagonal'])
    scales, _, _ = sensitivity_prior_std(scores, index, args.prior_eta, args.prior_N, args.order)
    return scales


def _log_evidence(precision, gradient_squared, curvature):
    """Eq. 6 up to constants, using sums over the training set."""
    return 0.5 * (-torch.log1p(curvature / precision) + gradient_squared / (curvature + precision))


def empirical_bayes_precision(method, gradient, curvature, maximum):
    """Optimize shared or per-weight precision in [1, N / eta]."""
    if method not in EB_METHODS or not math.isfinite(maximum) or maximum < 1:
        raise ValueError('Invalid empirical Bayes method or precision bound')
    if gradient.shape != curvature.shape or not torch.isfinite(gradient).all():
        raise ValueError('Expected matching gradient and curvature shapes and finite gradients')
    if not torch.isfinite(curvature).all() or (curvature < 0).any():
        raise ValueError('Expected finite nonnegative curvature')
    squared = gradient.double().square()
    curvature = curvature.double()
    if maximum == 1:
        return torch.ones_like(curvature)

    if method == 'eb-diagonal':
        # Compare both boundaries and the interior stationary point. Ties favor the upper bound.
        low = _log_evidence(1., squared, curvature)
        high = _log_evidence(maximum, squared, curvature)
        precision = torch.where(high >= low, torch.full_like(curvature, maximum), 1.)
        stationary = torch.zeros_like(curvature)
        interior = squared > curvature
        stationary[interior] = curvature[interior].square() / (squared[interior] - curvature[interior])
        valid = (stationary >= 1) & (stationary <= maximum)
        score = _log_evidence(stationary[valid], squared[valid], curvature[valid])
        precision[valid] = torch.where(score > torch.maximum(low[valid], high[valid]),
                                       stationary[valid], precision[valid])
        return precision

    from scipy.optimize import minimize_scalar

    def evidence(log_precision):
        value = _log_evidence(math.exp(log_precision), squared, curvature).sum().item()
        if not math.isfinite(value):
            raise FloatingPointError('Non-finite global evidence')
        return value

    grid = np.linspace(0, math.log(maximum), 65)
    values = [evidence(x) for x in grid]
    candidates = [(values[0], 1.), (values[-1], maximum)]
    for i in range(1, len(grid) - 1):
        if values[i - 1] <= values[i] >= values[i + 1]:
            result = minimize_scalar(lambda x: -evidence(x), bounds=(grid[i - 1], grid[i + 1]),
                                     method='bounded', options={'xatol': 1e-10})
            if not result.success:
                raise RuntimeError(result.message)
            candidates.append((-result.fun, math.exp(result.x)))
    return torch.full_like(curvature, max(candidates)[1])


def compute_eb_prior(args, dnn):
    """Fit a Gaussian prior once and restore the same scales on resume."""
    if args.resume:
        artifact = torch.load(args.laplace_eb_prior_artifact, map_location='cpu', weights_only=True)
        return weight_wise_prior_std(artifact['prior_std'], artifact['parameter_index'])

    cache = load_score_cache(args.score_cache_path, args, dnn, 'MC_GGN')
    stats, n = cache['score_statistic'], args.prior_N
    weight = stats['weight'].double().flatten()
    gradient = stats['mean_gradient'].double().flatten()
    curvature = stats['mc_ggn_diagonal'].double().flatten()
    scores = _derive_mc_ggn_score('MC_GGN', weight, gradient, curvature)
    cached = cache['scores'].double().flatten()
    if cached.shape != scores.shape or not torch.allclose(cached, scores, rtol=1e-5, atol=1e-7):
        raise ValueError('Cached scores do not match the MC-GGN statistics')

    # The cache contains averages of data NLL derivatives, excluding weight decay.
    precision = empirical_bayes_precision(args.method, gradient * n, curvature * n, n / args.prior_eta)
    std = precision.rsqrt()
    index = cache['score_index']
    scales = weight_wise_prior_std(std, index)
    args.laplace_eb_prior_artifact = str(Path(args.log_path) / 'laplace_eb_prior.pt')
    atomic_torch_save(dict(precision=precision, prior_std=std, parameter_index=index), args.laplace_eb_prior_artifact)
    return scales
