import torch
import torch.nn as nn
from typing import Type
from functools import partial
import torch.nn.functional as F
from timm.models.vision_transformer import VisionTransformer, Attention as TimmAttention
from bayesian_torch.models.dnn_to_bnn import dnn_to_bnn, get_kl_loss

__all__ = [
    'ViT_Tiny_dnn',
    'vit_tiny_dnn',
    'ClassificationViT_dnn',
    'classification_vit_dnn',
    'is_vit_tiny_cifar10_variant',
    'vit_tiny_cifar10_variant_config',
]


VIT_TINY_CIFAR10_VARIANTS = {
    'vit_small': dict(patch_size=4, embed_dim=192, depth=12, num_heads=3, mlp_ratio=2.0),
    'vit_small_mlp4_l6_h3': dict(patch_size=4, embed_dim=192, depth=6, num_heads=3, mlp_ratio=4.0),
    'vit_small_mlp4_l6_h6': dict(patch_size=4, embed_dim=192, depth=6, num_heads=6, mlp_ratio=4.0),
    'vit_small_mlp4_l12_h3': dict(patch_size=4, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4.0),
    'vit_small_mlp4_l12_h6': dict(patch_size=4, embed_dim=192, depth=12, num_heads=6, mlp_ratio=4.0),
}

VIT_TINY_CIFAR10_ALIASES = {
    'small': 'vit_small',
    'deit_tiny_l6_h3': 'vit_small_mlp4_l6_h3',
    'deit_tiny_l6_h6': 'vit_small_mlp4_l6_h6',
    'deit_tiny_l12_h3': 'vit_small_mlp4_l12_h3',
    'deit_tiny_l12_h6': 'vit_small_mlp4_l12_h6',
}


def _normalize_vit_tiny_variant(model):
    key = str(model).replace('-', '_')
    return VIT_TINY_CIFAR10_ALIASES.get(key, key)


def is_vit_tiny_cifar10_variant(model):
    return _normalize_vit_tiny_variant(model) in VIT_TINY_CIFAR10_VARIANTS


def vit_tiny_cifar10_variant_config(model):
    key = _normalize_vit_tiny_variant(model)
    if key not in VIT_TINY_CIFAR10_VARIANTS:
        raise ValueError(f"Unknown ViT CIFAR-10 variant: {model}")
    return dict(VIT_TINY_CIFAR10_VARIANTS[key])


class ClassificationViTMLPBlock(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class ClassificationViTAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch_size, num_tokens, dim = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(batch_size, num_tokens, dim)
        return self.proj(x)


class ClassificationViTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_hidden_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = ClassificationViTAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = ClassificationViTMLPBlock(dim, mlp_hidden_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ClassificationViT_dnn(nn.Module):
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
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")
        self.img_size = img_size
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.blocks = nn.Sequential(*[
            ClassificationViTBlock(embed_dim, num_heads, mlp_hidden_dim)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.view(x.shape[0], self.in_channels, self.img_size, self.img_size)
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        x = self.blocks(x)
        x = self.norm(x)
        return self.head(x[:, 0])


def classification_vit_dnn(
    img_size=28,
    in_channels=1,
    num_classes=10,
    patch_size=7,
    embed_dim=32,
    depth=6,
    num_heads=2,
    mlp_hidden_dim=64,
):
    return ClassificationViT_dnn(
        img_size=img_size,
        in_channels=in_channels,
        num_classes=num_classes,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_hidden_dim=mlp_hidden_dim,
    )

class ViT_Tiny_dnn(nn.Module):
    def __init__(self, img_size = 32, num_classes=100, model = 'nano'):
        super().__init__()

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
            raise ValueError(f"Unsupported ViT model variant: {model}")
        
        # replace head
        num_ftrs = self.base_model.head.in_features
        self.base_model.head = nn.Linear(num_ftrs, num_classes)
       
        
    def forward(self, x):
        out = self.base_model(x)
        return out

def vit_tiny_dnn(img_size, num_classes=100, model='nano'):
    """
    Create a ViT Tiny model with DNN to BNN conversion.
    
    Args:
        num_classes (int): Number of output classes.
        model (str): Model variant ('original', 'nano', 'micro', 'pico').
    
    Returns:
        ViT_Tiny_dnn: Configured ViT Tiny model.
    """
    model = ViT_Tiny_dnn(img_size, num_classes=num_classes, model=model)
    
    return model
