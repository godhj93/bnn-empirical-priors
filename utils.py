import ast
import copy
import hashlib
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from termcolor import colored
from tqdm import tqdm


def set_seed(seed):
    """Seed Python, NumPy and PyTorch and enable deterministic cuDNN behavior."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Keep execution state and evaluation metrics out of config.txt.
_RUNTIME_KEYS = {'scheduler', 'resume', 'run_dir', 'log_path', 'training_settings',
                 'eval_mc_runs', 'dnn_acc', 'dnn_loss', 'prior_std_mean', 'fisher_num_samples'}


def save_config(args, log_path):
    settings = {k: v for k, v in vars(args).items() if k not in _RUNTIME_KEYS}
    for key in ('data_root', 'ood_root', 'weight', 'score_cache_path', 'sensitivity_cache_file', 'laplace_eb_prior_artifact'):
        if settings.get(key):
            settings[key] = str(Path(settings[key]).expanduser().resolve())
    path = Path(log_path) / 'config.txt'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(f'{k}: {v}\n' for k, v in settings.items()), encoding='utf-8')
    return settings


def load_config(path):
    settings = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        key, sep, value = line.partition(':')
        if not sep or not key.isidentifier() or key.startswith('_') or key in _RUNTIME_KEYS:
            continue
        try:
            settings[key] = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            settings[key] = value.strip()
    return settings


def training_file_hashes(config_path, expected=None):
    hashes = {'config.txt': checkpoint_sha256(config_path)}
    if expected is not None and hashes['config.txt'] != expected.get('config.txt'):
        raise ValueError('config.txt changed since the checkpoint was saved')
    settings = load_config(config_path)
    for key in ('weight', 'sensitivity_cache_file', 'laplace_eb_prior_artifact'):
        if settings.get(key):
            hashes[key] = checkpoint_sha256(settings[key])
            if expected is not None and hashes[key] != expected.get(key):
                raise ValueError(f'Changed training input: {key}')
    return hashes


def atomic_torch_save(payload, path):
    """Durably replace a torch file without exposing a partial checkpoint."""

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f'.{destination.name}.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as checkpoint_file:
            torch.save(payload, checkpoint_file)
            checkpoint_file.flush()
            os.fsync(checkpoint_file.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_training_checkpoint(path):
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f'Expected a training checkpoint dictionary at {checkpoint_path}')
    required = {'model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict', 'next_epoch',
                'best_nll', 'best_acc', 'rng_state', 'file_hashes', 'training_complete'}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"Training checkpoint is missing required keys: {', '.join(sorted(missing))}")

    if not isinstance(checkpoint['file_hashes'], dict) or not isinstance(checkpoint['rng_state'], dict):
        raise ValueError('Invalid checkpoint file hashes or RNG state')
    training_file_hashes(checkpoint_path.with_name('config.txt'), checkpoint['file_hashes'])
    return checkpoint


def training_rng_state(loader, state=None):
    """Capture RNG state, or restore a previously captured state."""
    generator = getattr(loader, 'generator', None)
    if state is None:
        return {
            'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'data_loader_generator': generator.get_state() if generator is not None else None,
        }

    cuda, sampler = state['torch_cuda'], state['data_loader_generator']
    if cuda is not None and torch.cuda.is_available():
        if len(cuda) != torch.cuda.device_count():
            raise ValueError("CUDA device count changed since checkpoint creation")
        torch.cuda.set_rng_state_all(cuda)
    if sampler is not None:
        if generator is None:
            raise ValueError("Missing DataLoader generator for saved RNG state")
        generator.set_state(sampler.cpu())
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'].cpu())


def amp_context(args, device):
    mode = getattr(args, 'amp_dtype', 'off')
    if mode not in ('off', 'bf16'):
        raise ValueError(f"Unsupported AMP dtype: {mode!r}")
    if mode == 'bf16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 AMP requires a BF16-capable CUDA device")
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=mode == 'bf16')


def _iter_device_batches(loader, device):
    if device.type != 'cuda':
        for data, target in loader:
            yield data.to(device), target.to(device)
        return

    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    batches = iter(loader)

    def preload():
        batch = next(batches, None)
        if batch is not None:
            with torch.cuda.stream(stream):
                return tuple(t.to(device, non_blocking=True) for t in batch)

    batch = preload()
    while batch is not None:
        current.wait_stream(stream)
        for tensor in batch:
            tensor.record_stream(current)
        ready, batch = batch, preload()
        yield ready


def train_BNN(epoch, model, train_loader, test_loader, optimizer, device, writer, args, logger,
              *, checkpoint_path=None, resume_checkpoint=None):
    model.to(device)
    amp = amp_context(args, device)
    logger.info("Forward AMP: %s", getattr(args, 'amp_dtype', 'off'))
    best_nll_path = Path(writer.log_dir) / 'best_nll_model.pth'
    best_acc_path = Path(writer.log_dir) / 'best_acc_model.pth'
    last_model_path = Path(writer.log_dir) / 'last_model.pth'
    start_epoch, best_nll, best_acc, best_model_weight = 0, float('inf'), 0.0, None
    if resume_checkpoint is not None:
        state = resume_checkpoint
        start_epoch = state['next_epoch']
        if start_epoch > epoch:
            raise ValueError(f"Checkpoint next_epoch={start_epoch} exceeds configured epochs={epoch}")
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        args.scheduler.load_state_dict(state['scheduler_state_dict'])
        best_nll, best_acc = state['best_nll'], state['best_acc']
        if np.isfinite(best_nll):
            best_model_weight = torch.load(best_nll_path, map_location='cpu', weights_only=True)
        training_rng_state(train_loader, state['rng_state'])
        if state['training_complete']:
            logger.info("Training already complete at epoch %s", start_epoch)
            return best_model_weight
        file_hashes = state['file_hashes']
        logger.info("Resumed at epoch %s/%s", start_epoch, epoch)
    elif checkpoint_path is not None:
        file_hashes = training_file_hashes(Path(checkpoint_path).with_name('config.txt'))

    next_epoch = start_epoch
    scaling = len(train_loader.dataset)
    accum_steps = getattr(args, 'accumulation_steps', 1)

    def save_checkpoint(*, complete):
        if checkpoint_path is None:
            return
        payload = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': args.scheduler.state_dict(),
            'next_epoch': next_epoch,
            'best_nll': float(best_nll),
            'best_acc': float(best_acc),
            'rng_state': training_rng_state(train_loader),
            'file_hashes': file_hashes,
            'training_complete': bool(complete),
        }
        atomic_torch_save(payload, checkpoint_path)
        logger.info("Training checkpoint saved after epoch %s/%s: %s", next_epoch, epoch, checkpoint_path)

    for e in range(start_epoch, epoch):
        model.train()
        nll_total, kl_total = [], []
        correct = total = 0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(_iter_device_batches(train_loader, device), total=len(train_loader))

        for step, (data, target) in enumerate(pbar, 1):
            nlls, kls, probs = [], [], []
            for _ in range(args.mc_runs):
                with amp:
                    output, kl = model(data)
                output = output.float()
                nlls.append(F.cross_entropy(output, target))
                kls.append(kl.float())
                probs.append(output.detach().softmax(dim=1))

            # Average over MC samples, then sum any remaining parameter-wise KL terms.
            nll = torch.stack(nlls).mean()
            scaled_kl = torch.stack(kls).mean(0).sum() / scaling
            loss = nll * (1 / args.t) + scaled_kl
            if not torch.isfinite(loss):
                raise ValueError(f"NaN or Inf detected in loss at epoch {e+1}, batch {step}")
            (loss / accum_steps).backward()
            if step % accum_steps == 0 or step == len(train_loader):
                optimizer.step()
                if hasattr(model, 'fixed_point_update'):
                    model.fixed_point_update()
                optimizer.zero_grad(set_to_none=True)

            nll_total.append(nll.detach().cpu())
            kl_total.append(scaled_kl.detach().cpu())
            predicted = torch.stack(probs).mean(0).argmax(1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            acc = correct / total
            train_nll, train_kl = np.mean(nll_total), np.mean(kl_total)
            pbar.set_description(colored(
                f"[Train] Epoch: {e+1}/{epoch}, Acc: {acc:.5f}, NLL: {train_nll:.5f}, "
                f"KL: {train_kl:.5f}, KL scaling: {scaling}, LR: {optimizer.param_groups[0]['lr']:.3f}", 'blue'
            ))

        args.scheduler.step()

        acc_test, nll, kl = test_BNN(model, test_loader=test_loader, device=device, args=args)
        logger.info(f"[Test] Acc: {acc_test:.5f}, NLL: {nll:.5f}, KL: {kl:.5f}, KL scaling: {scaling}, LR: {optimizer.param_groups[0]['lr']:.3f}")

        writer.add_scalar('Train/Accuracy', acc, e)
        writer.add_scalar('Train/loss/NLL', train_nll, e)
        writer.add_scalar('Train/loss/KL', train_kl, e)
        writer.add_scalar('Train/loss/ELBO', -(train_nll * (1 / args.t) + train_kl), e)
        writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], e)
        writer.add_scalar('Test/accuracy', acc_test, e)
        writer.add_scalar('Test/loss/NLL', nll, e)
        writer.add_scalar('Test/loss/KL', kl, e)

        if best_nll > float(nll):
            best_nll = float(nll)
            atomic_torch_save(model.state_dict(), best_nll_path)
            logger.info(f"Best NLL model saved at epoch {e}")

            best_model_weight = copy.deepcopy(model.state_dict())

        if best_acc < float(acc_test):
            best_acc = float(acc_test)
            atomic_torch_save(model.state_dict(), best_acc_path)
            logger.info(f"Best ACC model saved at epoch {e}")

        next_epoch = e + 1
        writer.flush()
        save_checkpoint(complete=False)

    atomic_torch_save(model.state_dict(), last_model_path)
    logger.info("Last model saved")
    save_checkpoint(complete=True)

    return best_model_weight


@torch.no_grad()
def test_BNN(model, test_loader, device, args):
    mc_runs = getattr(args, 'val_mc_runs', args.mc_runs)
    if mc_runs == 1:
        mc_runs = 5
        print(colored("Using 5 MC samples for validation to reduce variance.", 'red'))
    model.eval()
    amp = amp_context(args, device)
    correct = total = 0
    nll_total, kl_total = [], []
    batches = _iter_device_batches(test_loader, device)
    for data, target in tqdm(batches, total=len(test_loader), desc=f'Testing [MC_runs={mc_runs}]'):
        kls, probs = [], []
        for _ in range(mc_runs):
            with amp:
                output, kl = model(data)
            kls.append(kl.float())
            probs.append(output.float().softmax(dim=1))

        # Predictive NLL uses the mean probability across posterior samples.
        mean_prob = torch.stack(probs).mean(0)
        nll = F.nll_loss(mean_prob.clamp_min(1e-8).log(), target)
        scaled_kl = torch.stack(kls).mean(0).sum() / args.prior_N
        nll_total.append(nll.item())
        kl_total.append(scaled_kl.item())
        total += target.size(0)
        correct += (mean_prob.argmax(1) == target).sum().item()

    return correct / total, np.mean(nll_total), np.mean(kl_total)


def train_DNN(epoch, model, train_loader, test_loader, optimizer, device, writer, args, logger):
    model.to(device)
    best_loss, best_model_weight = torch.inf, None
    accum_steps = getattr(args, 'accumulation_steps', 1)
    for e in range(epoch):
        model.train()
        correct = total = 0
        nlls = []
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, ncols=0)
        for step, (data, target) in enumerate(pbar, 1):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = F.cross_entropy(output, target)
            (loss / accum_steps).backward()

            if step % accum_steps == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            nlls.append(loss.item())
            correct += (output.argmax(1) == target).sum().item()
            total += target.size(0)
            acc_train = correct / total

            train_nll = np.mean(nlls)
            pbar.set_description(colored(
                f"[Train] Epoch: {e+1}/{epoch}, Acc: {acc_train:.3f}, NLL: {train_nll:.3f}, "
                f"LR: {optimizer.param_groups[0]['lr']:.10f}", 'blue'
            ))
        args.scheduler.step()
        acc_test, nll_test = test_DNN(model, test_loader, device)
        logger.info(f"[Test] Acc: {acc_test:.3f}, NLL: {nll_test:.3f}")

        writer.add_scalar('Train/LearningRate', optimizer.param_groups[0]['lr'], e)
        writer.add_scalar('Train/accuracy', acc_train, e)
        writer.add_scalar('Train/loss/NLL', train_nll, e)
        writer.add_scalar('Test/accuracy', acc_test, e)
        writer.add_scalar('Test/loss/NLL', nll_test, e)
        if best_loss > nll_test:
            best_loss = nll_test
            torch.save(model.state_dict(), Path(writer.log_dir) / 'best_nll_model.pth')
            logger.info(f"Best NLL model saved at epoch {e+1}")

            best_model_weight = copy.deepcopy(model.state_dict())

    torch.save(model.state_dict(), os.path.join(writer.log_dir, 'last_model.pth'))
    logger.info("Last model saved")

    return best_model_weight


@torch.no_grad()
def test_DNN(model, test_loader, device):
    model.eval()
    correct = total = 0
    nlls = []
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        nlls.append(F.cross_entropy(output, target).item())
        correct += (output.argmax(1) == target).sum().item()
        total += target.size(0)
    return correct / total, np.mean(nlls)


def build_scheduler(optimizer, epochs, warmup_epochs=5, min_lr=1e-5):
    """Linear warmup followed by cosine decay."""
    lr = torch.optim.lr_scheduler
    if warmup_epochs <= 0:
        return lr.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=min_lr)
    warmup = lr.LinearLR(optimizer, start_factor=0.01, total_iters=min(epochs, warmup_epochs))
    if warmup_epochs >= epochs:
        return warmup
    cosine = lr.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=min_lr)
    return lr.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])


def checkpoint_sha256(checkpoint_path):
    """Return the SHA-256 digest for a checkpoint file."""

    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
