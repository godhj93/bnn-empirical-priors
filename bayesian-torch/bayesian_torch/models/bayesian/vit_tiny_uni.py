import torch
import torch.nn as nn
from typing import Type
from functools import partial
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer
from bayesian_torch.models.dnn_to_bnn import dnn_to_bnn, get_kl_loss
from bayesian_torch.layers.variational_layers.linear_variational import LinearReparameterization
from bayesian_torch.models.deterministic.vit_tiny_dnn import (
    ClassificationViT_dnn,
    is_vit_tiny_cifar10_variant,
    vit_tiny_cifar10_variant_config,
)

__all__ = ['ViT_Tiny_uni', 'vit_tiny_uni', 'ClassificationViT_uni', 'classification_vit_uni']


class ClassificationViT_uni(nn.Module):
    def __init__(
        self,
        img_size=28,
        in_channels=1,
        num_classes=10,
        patch_size=7,
        embed_dim=32,
        depth=6,
        num_heads=2,
        mlp_hidden_dim=64,
        prior_type=None,
        spike_and_slab_pi=0.5,
    ):
        super().__init__()
        assert prior_type in ['normal', 'laplace', 'student-t', 'spike-and-slab', 'horseshoe'], (
            "prior_type must be either 'normal', 'laplace', 'student-t', 'spike-and-slab', or 'horseshoe'."
        )
        const_bnn_prior_parameters = {
            'prior_mu': 0.0,
            'prior_sigma': 1.0,
            'prior_type': prior_type,
            'posterior_mu_init': 0.0,
            'posterior_rho_init': -3.0,
            'type': 'Reparameterization',
            'moped_enable': False,
            'moped_delta': 0.5,
            'spike_and_slab_pi': spike_and_slab_pi,
        }
        self.base_model = ClassificationViT_dnn(
            img_size=img_size,
            in_channels=in_channels,
            num_classes=num_classes,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_hidden_dim=mlp_hidden_dim,
        )
        dnn_to_bnn(self.base_model, const_bnn_prior_parameters)

    def forward(self, x):
        out = self.base_model(x)
        kl = get_kl_loss(self.base_model)
        return out, kl


def classification_vit_uni(
    img_size=28,
    in_channels=1,
    num_classes=10,
    patch_size=7,
    embed_dim=32,
    depth=6,
    num_heads=2,
    mlp_hidden_dim=64,
    prior_type=None,
    spike_and_slab_pi=0.5,
):
    return ClassificationViT_uni(
        img_size=img_size,
        in_channels=in_channels,
        num_classes=num_classes,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        prior_type=prior_type,
        spike_and_slab_pi=spike_and_slab_pi,
    )

class ViT_Tiny_uni(nn.Module):
    def __init__(self, num_classes=100, model = 'nano', img_size = 32, prior_type=None, spike_and_slab_pi=0.5):
        super().__init__()
        
        assert prior_type in ['normal', 'laplace', 'student-t', 'spike-and-slab', 'horseshoe'], "prior_type must be either 'normal', 'laplace', 'student-t', 'spike-and-slab', or horseshoe."
        const_bnn_prior_parameters = {
            'prior_mu': 0.0,
            'prior_sigma': 1.0,
            'prior_type': prior_type,
            'posterior_mu_init': 0.0,
            'posterior_rho_init': -3.0,
            'type': 'Reparameterization',
            'moped_enable': False,
            'moped_delta': 0.5,
            'spike_and_slab_pi': spike_and_slab_pi,  # Add spike_and_slab_pi parameter
        }

    
        if is_vit_tiny_cifar10_variant(model):
            spec = vit_tiny_cifar10_variant_config(model)
            self.base_model = VisionTransformer(
                img_size=img_size,
                patch_size=spec['patch_size'],
                in_chans=3,
                embed_dim=spec['embed_dim'],
                depth=spec['depth'],
                num_heads=spec['num_heads'],
                mlp_ratio=spec['mlp_ratio'],
                qkv_bias=True,
                drop_rate=0.0,
                attn_drop_rate=0.0,
                drop_path_rate=0.0,
                norm_layer=nn.LayerNorm,
                num_classes=num_classes,
            )
        

        elif model == 'deit-tiny':
            from timm import create_model
            self.base_model = create_model(
                "deit_tiny_patch16_224",
                pretrained=False,
                num_classes=num_classes,
                drop_path_rate=0.0
            )
          
        else:
            raise ValueError("Unsupported model type. Use 'small' or 'deit-tiny'.")
            
        num_ftrs = self.base_model.head.in_features
        self.base_model.head = nn.Linear(num_ftrs, num_classes)

        # Apply BNN conversion first
        dnn_to_bnn(self.base_model, const_bnn_prior_parameters)
        
    def forward(self, x):
        out = self.base_model(x)
        kl = get_kl_loss(self.base_model)
        return out, kl

def vit_tiny_uni(num_classes=100, model='nano', img_size=32, prior_type=None, spike_and_slab_pi=0.5):
    """
    Create a ViT Tiny model with Bayesian conversion.
    
    Args:
        num_classes (int): Number of output classes.
        model (str): Model variant, e.g., 'nano', 'micro', etc.
        img_size (int): Input image size.
        prior_type (str): Prior type for Bayesian layers.
        spike_and_slab_pi (float): Mixture coefficient for spike-and-slab prior (default: 0.5).
    
    Returns:
        ViT_Tiny_uni: A ViT Tiny model with Bayesian layers.
    """
    return ViT_Tiny_uni(num_classes=num_classes, model=model, img_size=img_size, prior_type=prior_type, spike_and_slab_pi=spike_and_slab_pi)
