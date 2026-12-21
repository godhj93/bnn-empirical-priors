import argparse
import datetime
import logging

import torch
from torch.utils.tensorboard import SummaryWriter

from data import DATASET_SPECS, PAPER_OOD, get_dataset, get_ood_loaders
from model import MODEL_INPUT_SIZES, get_model
from test import evaluate
from utils import build_scheduler, save_config, set_seed, train_BNN, train_DNN


def main(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    model = get_model(args=args, logger=logger).to(device)
    train_loader, val_loader, test_loader = get_dataset(args=args, logger=logger)
    if args.type == 'uni':
        args.prior_N = len(train_loader.dataset)

    if args.optimizer == 'sgd':
        optim = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    else:
        optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.scheduler = build_scheduler(optim, args.epochs, args.warmup_epochs, args.min_lr)

    date = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
    run_name = f'{args.model}_{args.prior_type}_{date}'
    args.log_path = f'runs/{args.data}/{args.model}/{args.type}/{run_name}'
    with SummaryWriter(log_dir=args.log_path) as writer:
        args.training_settings = save_config(args, args.log_path)

        handler = logging.FileHandler(f'{args.log_path}/log.txt')
        handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
        try:
            train = train_DNN if args.type == 'dnn' else train_BNN
            best_model_weight = train(
                epoch=args.epochs,
                model=model,
                train_loader=train_loader,
                test_loader=val_loader,
                optimizer=optim,
                writer=writer,
                device=device,
                args=args,
                logger=logger,
            )
            if best_model_weight is not None:
                model.load_state_dict(best_model_weight)
                ood_loaders = get_ood_loaders(args, logger)
                evaluate(model, test_loader, ood_loaders, device, args, logger)
            else:
                logger.warning('No best model weight found. Skipping evaluation.')
        finally:
            logger.removeHandler(handler)
            handler.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a DNN or mean-field BNN from scratch', allow_abbrev=False)
    parser.add_argument('--type', required=True, choices=['dnn', 'uni'], help='Deterministic or Bayesian model')
    parser.add_argument('--model', choices=tuple(MODEL_INPUT_SIZES), required=True, help='Model architecture, e.g. resnet20 or vit-small')
    parser.add_argument('--data', choices=tuple(DATASET_SPECS), required=True, help='Training dataset, e.g. cifar10')
    parser.add_argument('--data-root', help='Root containing ImageNet train/ and val/')
    parser.add_argument('--ood-root', help='Parent of the OOD image directories (see README)')
    parser.add_argument('--ood', nargs='*', default=[], help='Out-of-distribution datasets, e.g. tinyimagenet')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--prior_type', choices=['normal', 'laplace', 'spike-and-slab', 'horseshoe'], help='BNN prior (default normal)')

    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--bs', type=int, default=128, help='Batch size')
    parser.add_argument('--optimizer', choices=['sgd', 'adamw'], help='Optimizer')
    parser.add_argument('--lr', type=float, help='Initial learning rate')
    parser.add_argument('--weight_decay', type=float, help='Weight decay (zero for BNNs)')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum')
    parser.add_argument('--warmup_epochs', type=int, help='Linear warmup epochs (SGD 0, AdamW 5)')
    parser.add_argument('--min_lr', type=float, help='Minimum cosine learning rate')
    args = parser.parse_args()
    if not set(args.ood).issubset(PAPER_OOD[args.data]):
        parser.error(f"--data {args.data} supports --ood {' '.join(PAPER_OOD[args.data])}")

    # Apply experiment defaults only when the caller omitted the option.
    defaults = dict(optimizer='sgd', lr=0.1, epochs=90, weight_decay=5e-4)
    if args.data == 'imagenet100' and args.model == 'deit-tiny':
        defaults.update(optimizer='adamw', lr=5e-4, epochs=100, weight_decay=5e-2)
        if args.type == 'uni' and args.prior_type == 'spike-and-slab':
            defaults['epochs'] = 90
    elif args.data == 'imagenet100' and args.model == 'resnet18':
        defaults['weight_decay'] = 1e-4

    if args.type == 'uni':
        args.prior_type = args.prior_type or 'normal'
        if args.weight_decay not in (None, 0.0):
            parser.error('BNN training requires --weight_decay 0')
        defaults['weight_decay'] = 0.0
        args.t = 1.0
        args.mc_runs = 1
    elif args.prior_type is not None:
        parser.error('--prior_type requires --type uni')

    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.min_lr is None:
        args.min_lr = args.lr / 100 if args.optimizer == 'sgd' else 1e-5
    if args.warmup_epochs is None:
        args.warmup_epochs = 0 if args.optimizer == 'sgd' else 5

    main(args)
