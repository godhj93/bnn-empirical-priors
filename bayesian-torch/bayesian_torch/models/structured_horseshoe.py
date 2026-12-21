"""Model conversion and bookkeeping for structured horseshoe BNNs."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from bayesian_torch.layers.structured_horseshoe import (
    HorseshoeOutputLinear,
    SharedInverseGammaSlab,
    StructuredHorseshoeConv2d,
    StructuredHorseshoeLinear,
)


@dataclass(frozen=True)
class StructuredHorseshoeConfig:
    local_scale: float = 1.0
    global_scale: float = 1e-5
    slab_shape: float = 2.0
    slab_rate: float = 6.0
    output_scale: float = 5.0
    unit_norm: bool = True
    anchor_weights: bool = False


HiddenLayer = (StructuredHorseshoeLinear, StructuredHorseshoeConv2d)


def _last_linear_name(model: nn.Module) -> str:
    names = [name for name, module in model.named_modules() if isinstance(module, nn.Linear)]
    if not names:
        raise ValueError(
            "Structured horseshoe conversion requires a final nn.Linear output layer"
        )
    return names[-1]


def _replace_layers(
    module: nn.Module,
    slab: SharedInverseGammaSlab,
    config: StructuredHorseshoeConfig,
    output_name: str,
    prefix: str = "",
) -> None:
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if isinstance(child, nn.Conv2d):
            replacement = StructuredHorseshoeConv2d.from_deterministic(
                child,
                slab,
                local_scale=config.local_scale,
                global_scale=config.global_scale,
                unit_norm=config.unit_norm,
                anchor_weight=config.anchor_weights,
            )
            setattr(module, child_name, replacement)
        elif isinstance(child, nn.Linear):
            if full_name == output_name:
                replacement = HorseshoeOutputLinear.from_deterministic(
                    child,
                    kappa_scale=config.output_scale,
                    anchor_weight=config.anchor_weights,
                )
            else:
                replacement = StructuredHorseshoeLinear.from_deterministic(
                    child,
                    slab,
                    local_scale=config.local_scale,
                    global_scale=config.global_scale,
                    unit_norm=config.unit_norm,
                    anchor_weight=config.anchor_weights,
                )
            setattr(module, child_name, replacement)
        else:
            _replace_layers(
                child,
                slab,
                config,
                output_name,
                prefix=full_name,
            )


def _iter_adjacent_conv_batchnorm_pairs(
    model: nn.Module,
) -> Iterable[Tuple[StructuredHorseshoeConv2d, nn.Module]]:
    """Find conventional Conv->BatchNorm siblings (including shortcuts)."""

    for parent in model.modules():
        children = list(parent.children())
        for index, child in enumerate(children[:-1]):
            next_child = children[index + 1]
            if isinstance(child, StructuredHorseshoeConv2d) and isinstance(
                next_child, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
            ):
                if next_child.num_features == child.out_channels:
                    yield child, next_child


class StructuredHorseshoeModel(nn.Module):
    """Wrap a converted backbone and expose a model-level ELBO interface."""

    def __init__(
        self,
        backbone: nn.Module,
        slab: SharedInverseGammaSlab,
        config: StructuredHorseshoeConfig,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.slab = slab
        self.config = config
        self.batchnorm_gate_pair_count = 0
        self._batchnorm_hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._install_batchnorm_gate_hooks()

    def _install_batchnorm_gate_hooks(self) -> None:
        for handle in self._batchnorm_hook_handles:
            handle.remove()
        self._batchnorm_hook_handles.clear()
        self.batchnorm_gate_pair_count = 0

        # Post-BN gating is valid for the zero-centered parameterization
        # s*beta, but not for w* + s*beta.  In the anchored model the anchor
        # and displacement are combined in weight space before BatchNorm.
        if self.config.anchor_weights:
            return

        for source, batchnorm in _iter_adjacent_conv_batchnorm_pairs(self.backbone):
            source.defer_scale_to_post_norm(True)
            source_ref = weakref.ref(source)

            def gate_batchnorm_output(_module, _inputs, output, ref=source_ref):
                layer = ref()
                if layer is None:
                    raise RuntimeError("Paired horseshoe Conv2d no longer exists")
                return layer.apply_deferred_scale(output)

            self._batchnorm_hook_handles.append(
                batchnorm.register_forward_hook(gate_batchnorm_output)
            )
            self.batchnorm_gate_pair_count += 1

    def hidden_layers(self) -> Iterable[nn.Module]:
        for module in self.backbone.modules():
            if isinstance(module, HiddenLayer):
                yield module

    def output_layers(self) -> Iterable[HorseshoeOutputLinear]:
        for module in self.backbone.modules():
            if isinstance(module, HorseshoeOutputLinear):
                yield module

    def forward(self, input: Tensor) -> Tuple[Tensor, Tensor]:
        self.slab.begin_sample()
        try:
            output = self.backbone(input)
        finally:
            self.slab.end_sample()
        return output, self.kl_loss()

    def kl_components(self) -> Dict[str, Tensor]:
        components: Dict[str, Tensor] = {"shared_slab_c2": self.slab.kl_loss()}
        for index, layer in enumerate(self.hidden_layers()):
            for name, value in layer.kl_components().items():
                components[f"hidden_{index}.{name}"] = value
        for index, layer in enumerate(self.output_layers()):
            for name, value in layer.kl_components().items():
                components[f"output_{index}.{name}"] = value
        return components

    def kl_loss(self) -> Tensor:
        return sum(self.kl_components().values())

    @torch.no_grad()
    def fixed_point_update(self) -> None:
        for layer in self.hidden_layers():
            layer.fixed_point_update()
        for layer in self.output_layers():
            layer.fixed_point_update()

def convert_to_structured_horseshoe(
    model: nn.Module,
    config: Optional[StructuredHorseshoeConfig] = None,
) -> StructuredHorseshoeModel:
    """Convert Conv2d/Linear layers while preserving the original architecture."""

    config = config or StructuredHorseshoeConfig()
    output_name = _last_linear_name(model)
    slab = SharedInverseGammaSlab(
        prior_shape=config.slab_shape,
        prior_rate=config.slab_rate,
    )
    _replace_layers(model, slab, config, output_name)
    return StructuredHorseshoeModel(model, slab, config)


__all__ = [
    "StructuredHorseshoeConfig",
    "StructuredHorseshoeModel",
    "convert_to_structured_horseshoe",
]
