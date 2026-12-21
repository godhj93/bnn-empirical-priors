import argparse
import copy
import datetime
import logging
import math
import os
import sys
from pathlib import Path

import torch
from termcolor import colored
from torch.utils.tensorboard import SummaryWriter

from data import DATASET_SPECS, PAPER_OOD, get_dataset, get_ood_loaders
from model import MODEL_INPUT_SIZES, PriorPredictor, build_prior_model, get_model, initialize_bnn_prior
from prior import EB_METHODS, ORDER_ALGORITHMS, PAPER_SCORES, compute_eb_prior, compute_sensitivity_prior
from test import calibrate_batchnorm, evaluate
from utils import (
    amp_context, build_scheduler, load_config, load_training_checkpoint, save_config, set_seed, test_DNN, train_BNN,
)

PAPER_METHODS = ('ours', 'weak', 'strong', *EB_METHODS)


def resolve_run_and_checkpoint_paths(args, default_log_path):
    resume = getattr(args, 'resume', None)
    explicit_run_dir = (
        os.path.abspath(os.path.expanduser(args.run_dir)) if getattr(args, 'run_dir', None) else None
    )

    if resume is None:
        log_path = explicit_run_dir or default_log_path
        checkpoint_path = os.path.join(log_path, 'checkpoint_latest.pt')
        return log_path, checkpoint_path, None

    if resume == 'auto':
        if explicit_run_dir is None:
            raise ValueError("--resume auto requires an explicit --run-dir")
        log_path = explicit_run_dir
        resume_path = os.path.join(log_path, 'checkpoint_latest.pt')
    else:
        resume_path = os.path.abspath(os.path.expanduser(resume))
        if os.path.isdir(resume_path):
            resume_path = os.path.join(resume_path, 'checkpoint_latest.pt')
        checkpoint_run_dir = os.path.dirname(resume_path)
        if explicit_run_dir is not None and explicit_run_dir != checkpoint_run_dir:
            raise ValueError(
                "--run-dir must match the parent directory of the explicit "
                f"resume checkpoint: {checkpoint_run_dir}"
            )
        log_path = explicit_run_dir or checkpoint_run_dir

    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    return log_path, resume_path, resume_path


def restore_run_config(args, argv):
    """Restore training settings before creating the model, loaders and optimizer."""
    root, _, checkpoint = resolve_run_and_checkpoint_paths(args, None)
    settings = load_config(Path(root) / 'config.txt')
    required = {'model', 'data', 'weight', 'prior_type', 'prior_N', 'prior_eta', 'seed',
                'optimizer', 'lr', 'warmup_epochs', 'min_lr', 'epochs', 'bs', 'mc_runs',
                'accumulation_steps', 'num_workers', 'amp_dtype'}
    missing = sorted(key for key in required if settings.get(key) is None)
    if missing:
        raise ValueError(f"Missing training settings in config.txt: {', '.join(missing)}")
    if settings.get('type') != 'uni' or settings.get('method') not in (None, *PAPER_METHODS):
        raise ValueError('Expected a train_with_good_prior.py run')
    if settings.get('method') == 'ours':
        if settings.get('score') not in PAPER_SCORES or settings.get('order') not in ORDER_ALGORITHMS:
            raise ValueError('Invalid sensitivity score or order in config.txt')
        if settings['order'] != 'opposite' and settings.get('precision_mapping') != 'eq10':
            raise ValueError('Expected an Eq. 10 training run')
        if not settings.get('sensitivity_cache_file'):
            raise ValueError('Missing sensitivity_cache_file in config.txt')
    if settings.get('method') in EB_METHODS and not settings.get('laplace_eb_prior_artifact'):
        raise ValueError('Missing laplace_eb_prior_artifact in config.txt')

    # Allow the original command to be repeated, but never silently override the saved run.
    for token in argv:
        if not token.startswith('--'):
            continue
        key = token[2:].split('=', 1)[0].replace('-', '_')
        if key in ('resume', 'run_dir'):
            continue
        value = getattr(args, key)
        if key in ('weight', 'data_root', 'ood_root', 'score_cache_path'):
            value = str(Path(value).expanduser().resolve())
        if value != settings.get(key):
            raise ValueError(f'{token} conflicts with config.txt. Resume with --resume {root}')
    vars(args).update(settings)
    args.training_settings = settings
    args.run_dir, args.resume = root, checkpoint


def prepare_run_directory(log_path, *, resuming):
    if resuming:
        if not os.path.isdir(log_path):
            raise FileNotFoundError(f"Resume run directory not found: {log_path}")
        return
    if os.path.isdir(log_path) and os.listdir(log_path):
        raise FileExistsError(
            f"Refusing to overwrite non-empty run directory: {log_path}"
        )
    os.makedirs(log_path, exist_ok=True)


def evaluate_prior_only(args, dnn, train_loader, test_loader, root, device, logger):
    """Table 5 uses identical prior draws before and after BN calibration."""
    scales = compute_sensitivity_prior(args, dnn.eval(), train_loader, device, logger)
    predictor = PriorPredictor(dnn, scales)
    ood_loaders = get_ood_loaders(args, logger)
    args.method = 'prior-only'
    args.bn_calibration_batches = 100
    args.training_settings = save_config(args, root)
    args.bn_calibration = False
    args.log_path = str(root / 'original')
    evaluate(predictor, test_loader, ood_loaders, device, args, logger)

    args.calibration = calibrate_batchnorm(args, predictor, train_loader, device)
    if args.calibration['status'] == 'calibrated':
        args.bn_calibration = True
        args.log_path = str(root / 'recalibrated')
        evaluate(predictor, test_loader, ood_loaders, device, args, logger)
    else:
        logger.info('No BatchNorm layers, skipping recalibration.')


def main(args):
    resume_checkpoint = load_training_checkpoint(args.resume) if args.resume else None
    set_seed(args.seed)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_context(args, device)
    date = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    args_dnn = copy.deepcopy(args)
    args_dnn.type = 'dnn'

    dnn = get_model(args = args_dnn, logger = logger)
    weight = torch.load(args.weight, map_location='cpu', weights_only=True)

    dnn.load_state_dict(weight, strict=True)
    del weight
    dnn.to(device)
    # Start fresh workers each epoch so the saved generator also restores augmentation seeds.
    train_loader, val_loader, test_loader = get_dataset(args_dnn, logger, persistent_workers=False)

    if resume_checkpoint is not None and args.prior_N != len(train_loader.dataset):
        raise ValueError('Training set size differs from prior_N in config.txt')
    if resume_checkpoint is None:
        args.prior_eta = args.lr
        args.prior_N = len(train_loader.dataset)
    if args.prior_only:
        root = Path(args.run_dir or f'runs/{args.data}/{args.model}/prior-only/{date}')
        prepare_run_directory(root, resuming=False)
        logger.addHandler(console_handler)
        return evaluate_prior_only(args, dnn, train_loader, test_loader, root, device, logger)

    bnn = build_prior_model(dnn, args, device, logger)

    if args.optimizer == 'adam':
        optim = torch.optim.Adam(bnn.parameters(), lr=args.lr)
        args.scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1.0)
    else:
        optim = torch.optim.SGD(bnn.parameters(), lr=args.lr, momentum=args.momentum)
        args.scheduler = build_scheduler(optimizer=optim, epochs=args.epochs, warmup_epochs=args.warmup_epochs, min_lr=args.min_lr)

    logging.info(colored(f"Optimizer: {args.optimizer}, Learning rate: {args.lr}, Weight decay: {args.weight_decay}, Momentum: {args.momentum}", 'green'))

    log_params = {
        'model': args.model,
        'method': args.method or args.prior_type,
        'score': args.score or '',
        'posterior_init': args.posterior_init,
        'ordering_mode': args.order,
        'seed': f"{args.seed:02d}",
        'date': date,
    }

    param_str = '_'.join(value for value in log_params.values() if value)
    default_log_path = f"runs/{args.data}/{args.model}/{args.type}/{param_str}"
    log_path, checkpoint_path, resume_path = resolve_run_and_checkpoint_paths(
        args,
        default_log_path,
    )
    prepare_run_directory(log_path, resuming=resume_path is not None)
    logger.info(colored(f"Logging to: {log_path}", 'green'))
    args.log_path = log_path

    purge_step = int(resume_checkpoint['next_epoch']) if resume_checkpoint else None
    writer = SummaryWriter(log_dir=log_path, purge_step=purge_step)

    file_handler = logging.FileHandler(log_path + '/log.txt')
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    if resume_path is not None:
        logger.info(colored(f"Resume checkpoint: {resume_path}", 'cyan'))

    acc, loss = test_DNN(dnn, test_loader, device)
    logger.info(colored("Testing DNN", 'green'))
    logger.info(colored(f"Acc: {acc:.2f}, Loss: {loss:.4f}", 'green'))

    std_by_module = None
    if args.method == 'ours':
        std_by_module = compute_sensitivity_prior(args, dnn, None if resume_checkpoint else train_loader, device, logger)
    elif args.method in EB_METHODS:
        std_by_module = compute_eb_prior(args, dnn)
    elif args.method == 'strong':
        args.sigma0 = math.sqrt(args.prior_eta / args.prior_N)
    elif args.method == 'weak' or args.prior_type != 'normal':
        args.sigma0 = 1.0
    else:
        raise ValueError(f"Unsupported prior method: {args.method}")

    if args.prior_type != 'horseshoe':
        initialize_bnn_prior(dnn, bnn, args, std_by_module)
    del dnn, std_by_module
    if resume_path is None:
        args.training_settings = save_config(args, log_path)

    best_model_weight = train_BNN(
        epoch = args.epochs,
        model = bnn.to(device),
        train_loader = train_loader,
        test_loader = val_loader,
        optimizer = optim,
        writer = writer,
        device = device,
        args = args,
        logger = logger,
        checkpoint_path = checkpoint_path,
        resume_checkpoint = resume_checkpoint,
    )

    writer.close()

    if best_model_weight is not None:
        bnn.load_state_dict(best_model_weight)
        ood_loaders = get_ood_loaders(args, logger)
        evaluate(bnn, test_loader, ood_loaders, device, args, logger, dnn_metrics=(acc, loss))
    else:
        logger.info(colored("No best model weight found. Skipping evaluation.", 'red'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a BNN with a prior centered at pretrained DNN weights', allow_abbrev=False)
    parser.add_argument('--model', choices=tuple(MODEL_INPUT_SIZES), help='Model matching the DNN checkpoint, e.g. resnet20 or vit-small')
    parser.add_argument('--data', choices=tuple(DATASET_SPECS), help='Training dataset, e.g. cifar10')
    parser.add_argument('--weight', help='Pretrained DNN state dict')
    parser.add_argument('--data-root', help='Root containing ImageNet train/ and val/')
    parser.add_argument('--ood-root', help='Parent of the OOD image directories (see README)')
    parser.add_argument('--ood', nargs='*', help='Out-of-distribution datasets, e.g. tinyimagenet places textures')
    parser.add_argument('--seed', type=int, default=42, help='Training seed')

    parser.add_argument('--prior_type', choices=['normal', 'correlated', 'spike-and-slab', 'horseshoe'], help='Prior family (normal alone selects weak)')
    parser.add_argument('--method', choices=PAPER_METHODS, help='Gaussian precision allocation (default ours)')
    parser.add_argument('--posterior_init', choices=['random', 'moped', 'moped-star'], default='random', help='Table A2 posterior initialization (default random)')
    parser.add_argument('--prior-only', action='store_true', help='Table 5: sample our prior before and after BN recalibration, without training')
    parser.add_argument('--score', choices=tuple(PAPER_SCORES), help='Sensitivity criterion for ours (default second-order)')
    parser.add_argument('--order', choices=ORDER_ALGORITHMS, help='Assignment for ours (default proposed, Eq. 10)')
    parser.add_argument('--score-cache-path', help='Raw MC-GGN cache to load or create (required for empirical Bayes)')

    parser.add_argument('--epochs', type=int, default=90, help='Number of training epochs')
    parser.add_argument('--bs', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, help='Peak learning rate (0.005 for horseshoe, 0.1 otherwise)')
    parser.add_argument('--accumulation_steps', type=int, help='Gradient accumulation steps (CIFAR-10 1, ImageNet 2)')
    parser.add_argument('--amp-dtype', choices=['off', 'bf16'], help='Forward autocast (off for horseshoe, bf16 otherwise)')
    parser.add_argument('--num_workers', type=int, default=8, help='DataLoader worker count')
    parser.add_argument('--run-dir', '--run_dir', help='Output directory for checkpoints, config, logs and results')
    parser.add_argument('--resume', metavar='DIR|FILE|auto', help='Restore config.txt and training state from a run directory, checkpoint file or --run-dir with auto')
    # Fixed paper settings are saved with the run for evaluation and resume.
    parser.set_defaults(type='uni', mc_runs=1, ggn_mc_samples=3, ggn_seed=0,
                        val_ratio=0.1, split_seed=42,
                        t=1.0, resnet18_downsample='bayesian',
                        momentum=0.9, weight_decay=0.0, min_lr=1e-3)
    args = parser.parse_args()

    if args.prior_only and args.resume:
        parser.error('--prior-only does not resume training')
    if args.resume:
        try:
            restore_run_config(args, sys.argv[1:])
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    elif not all((args.model, args.data, args.weight)):
        parser.error('New runs require --model, --data and --weight')
    elif args.prior_type is None:
        args.prior_type = 'normal'
        args.method = args.method or 'ours'
    elif args.prior_type == 'normal':
        args.method = args.method or ('ours' if args.prior_only else 'weak')
    elif args.method is not None:
        parser.error('--method requires a normal prior')

    if args.posterior_init != 'random' and (args.prior_only or args.prior_type == 'horseshoe'):
        parser.error('MOPED initialization is unavailable for prior-only evaluation and structured horseshoe')
    if args.method == 'ours':
        args.score = args.score or 'second-order'
        args.order = args.order or 'proposed'
        if args.order != 'opposite':
            args.precision_mapping = 'eq10'
    elif args.order is not None or args.score is not None:
        parser.error('--order and --score require --method ours')
    if args.prior_only:
        if args.method != 'ours':
            parser.error('--prior-only requires --method ours')
        if args.ood is None:
            args.ood = [PAPER_OOD[args.data][0]]
    if args.method in EB_METHODS:
        if not args.score_cache_path:
            parser.error('Empirical Bayes requires --score-cache-path')
    elif args.score_cache_path and args.method != 'ours':
        parser.error('--score-cache-path requires ours or an empirical Bayes method')
    if args.prior_type == 'correlated' and not args.model.startswith('resnet'):
        parser.error('The correlated prior requires a ResNet')
    if args.prior_type in ('horseshoe', 'spike-and-slab') and args.data != 'cifar10':
        parser.error('The weight-centered shrinkage experiments use CIFAR-10')
    if not set(args.ood or ()).issubset(PAPER_OOD[args.data]):
        parser.error(f"--data {args.data} supports --ood {' '.join(PAPER_OOD[args.data])}")

    imagenet = args.data in ('imagenet100', 'imagenet1k')
    horseshoe = args.prior_type == 'horseshoe'
    if not args.resume:
        args.optimizer = 'adam' if horseshoe else 'sgd'
        args.warmup_epochs = 5 if imagenet else 0
        if horseshoe:
            args.val_mc_runs = 30
    if args.lr is None:
        args.lr = 0.005 if horseshoe else 0.1
    if args.amp_dtype is None:
        args.amp_dtype = 'off' if horseshoe or args.prior_only else 'bf16'
    if args.accumulation_steps is None:
        args.accumulation_steps = 2 if imagenet else 1
    if args.lr <= 0 or min(args.epochs, args.bs, args.accumulation_steps) <= 0:
        parser.error('--lr, --epochs, --bs and --accumulation_steps must be positive')
    if args.num_workers < 0:
        parser.error('--num_workers must be non-negative')

    main(args)
