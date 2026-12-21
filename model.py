"""Deterministic and Bayesian classifiers used in the paper."""

import copy

import torch
from timm import create_model
from torch import nn

from bayesian_torch.layers import Conv2dReparameterization, LinearReparameterization
from bayesian_torch.models.bayesian import resnet_variational, resnet_variational_large
from bayesian_torch.models.bayesian.vit_tiny_uni import vit_tiny_uni
from bayesian_torch.models.deterministic import resnet, resnet_large
from bayesian_torch.models.deterministic.vit_tiny_dnn import vit_tiny_dnn

from data import DATASET_SPECS

MODEL_INPUT_SIZES = {
    'resnet20': 32,
    'vit-small': 32,
    'resnet18': 224,
    'resnet50-v2': 224,
    'deit-tiny': 224,
}


def get_model(args, logger):
    """Build the classifier for the training dataset, including its output head."""
    if args.type not in ('dnn', 'uni'):
        raise ValueError(f'Unknown model type: {args.type}')
    if args.data not in DATASET_SPECS:
        raise ValueError(f'Unknown training dataset: {args.data}')

    num_classes, size = DATASET_SPECS[args.data]
    bayesian = args.type == 'uni'
    name = args.model
    if name not in MODEL_INPUT_SIZES:
        raise ValueError(f'Unknown model: {name}')
    if MODEL_INPUT_SIZES[name] != size:
        raise ValueError(f'{name} does not support {size}x{size} inputs from {args.data}')

    logger.info('Creating %s %s model for %s', args.type, name, args.data)
    if bayesian:
        # Correlation is applied to the Gaussian prior after loading the DNN weights.
        prior_type = 'normal' if args.prior_type == 'correlated' else args.prior_type
    if name == 'resnet20':
        if bayesian:
            model = resnet_variational.resnet20(num_classes=num_classes, prior_type=prior_type)
        else:
            model = resnet.resnet20(num_classes=num_classes)
    elif name in ('resnet18', 'resnet50-v2'):
        if bayesian:
            factory = resnet_variational_large.resnet18 if name == 'resnet18' else resnet_variational_large.resnet50
            model = factory(num_classes=num_classes, prior_type=prior_type, args=args)
        else:
            factory = resnet_large.resnet18 if name == 'resnet18' else resnet_large.resnet50
            model = factory(num_classes=num_classes, pretrained=False)
    elif bayesian:
        model = vit_tiny_uni(model=name, img_size=size, num_classes=num_classes, prior_type=prior_type)
    elif name == 'vit-small':
        model = vit_tiny_dnn(model=name, img_size=size, num_classes=num_classes)
    else:
        # Keep the unwrapped timm state dict used by the pretrained DeiT checkpoints.
        model = create_model('deit_tiny_patch16_224', pretrained=False, num_classes=num_classes, drop_path_rate=0.05)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('Total parameters: %s, Trainable parameters: %s', f'{total:,}', f'{trainable:,}')
    return model


def get_conv_layers(model):
    return [layer for layer in model.modules() if isinstance(layer, (nn.Conv2d, Conv2dReparameterization))]


def get_linear_layers(model):
    return [layer for layer in model.modules() if isinstance(layer, (nn.Linear, LinearReparameterization))]


def build_prior_model(dnn, args, device, logger):
    if args.prior_type != 'horseshoe':
        return get_model(args, logger).to(device)

    from bayesian_torch.models.structured_horseshoe import (
        StructuredHorseshoeConfig, convert_to_structured_horseshoe,
    )
    config = StructuredHorseshoeConfig(anchor_weights=True)
    return convert_to_structured_horseshoe(copy.deepcopy(dnn).cpu(), config).to(device)


@torch.no_grad()
def initialize_bnn_prior(dnn, bnn, args, std_by_module):
    """Use the pretrained solution as the center of each weight prior."""
    prior_type = args.prior_type
    init = getattr(args, 'posterior_init', 'random')
    module_names = {module: name for name, module in dnn.named_modules()}
    groups = (
        (get_conv_layers, 'mu_kernel', 'rho_kernel'),
        (get_linear_layers, 'mu_weight', 'rho_weight'),
    )
    for get_layers, mu_attr, rho_attr in groups:
        for source, target in zip(get_layers(dnn), get_layers(bnn), strict=True):
            name = module_names[source]
            if not hasattr(target, mu_attr):
                # Deterministic projections have no variational weights.
                continue
            weight = source.weight
            mu, rho = getattr(target, mu_attr), getattr(target, rho_attr)
            if weight.shape != mu.shape or weight.shape != rho.shape:
                raise ValueError(f"DNN/BNN weight shape mismatch for {name}")

            target.prior_weight_mu.copy_(weight)
            if std_by_module is None:
                target.prior_weight_sigma.fill_(args.sigma0)
            else:
                sigma = std_by_module[name]
                if sigma.shape != weight.shape:
                    raise ValueError(f"Prior scale shape mismatch for {name}")
                target.prior_weight_sigma.copy_(sigma)

            if prior_type == 'correlated':
                if mu_attr == 'mu_kernel':
                    target.configure_correlated_prior()
                if source.bias is not None:
                    target.prior_bias_mu.copy_(source.bias)
            elif prior_type == 'spike-and-slab':
                gate = target.log_alpha if mu_attr == 'mu_kernel' else target.log_alpha_weight
                gate.normal_(mean=-2.5, std=0.01)
                target.wstar_shrinkage_prior = True

            # Table A2 varies the initial posterior while keeping the prior fixed.
            if init == 'random':
                continue
            mu.copy_(weight)
            if init == 'moped':
                rho.fill_(-3.0)
            elif init == 'moped-star':
                scale = (0.1 * weight.abs()).clamp_min(1e-8)
                rho.copy_(scale + torch.log(-torch.expm1(-scale)))  # inverse softplus
            else:
                raise ValueError(f'Unknown posterior initialization: {init}')


class PriorPredictor(nn.Module):
    """Sample only Conv/Linear weights, preserving all other pretrained state."""

    def __init__(self, dnn, std_by_module):
        super().__init__()
        self.dnn = dnn.requires_grad_(False).eval()
        layers = {name: m for name, m in dnn.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))}
        if layers.keys() != std_by_module.keys():
            raise ValueError('Prior scales must cover all and only Conv2d/Linear weights')
        self.keys = []
        for name, layer in layers.items():
            sigma = std_by_module[name].detach().to(layer.weight)
            if sigma.shape != layer.weight.shape or not torch.isfinite(sigma).all() or (sigma <= 0).any():
                raise ValueError(f'Invalid prior scale at {name}')
            self.register_buffer(f'std_{len(self.keys)}', sigma, persistent=False)
            self.keys.append(f'{name}.weight' if name else 'weight')

    def forward(self, inputs):
        # Use the native deterministic operations with a fresh weight draw. BN
        # buffers remain on the model so calibration updates persist across draws.
        sampled = {}
        for i, key in enumerate(self.keys):
            mean = self.dnn.get_parameter(key)
            sampled[key] = mean + getattr(self, f'std_{i}') * torch.randn_like(mean)
        return torch.func.functional_call(self.dnn, sampled, (inputs,))
