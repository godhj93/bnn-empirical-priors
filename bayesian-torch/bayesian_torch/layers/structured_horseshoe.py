"""Structured regularized-horseshoe layers.

This module implements the structured variational family from Ghosh et al.
(2018) without changing the legacy reparameterization layers.  Hidden units
are represented by a matrix-normal posterior over ``[beta; log(tau^2)]`` and
use conditional local reparameterization.  Positive horseshoe variables use
the inverse-gamma auxiliary representation of a half-Cauchy prior.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


_EPS = 1e-8
_LOG_2PI = math.log(2.0 * math.pi)


def anchored_coefficient(
    anchor: Tensor, displacement: Tensor, scale: Tensor, mask: Tensor
) -> Tensor:
    """Combine an immutable anchor with a masked posterior displacement."""

    return anchor + mask * scale * displacement


def _inverse_softplus(value: float) -> float:
    value_tensor = torch.tensor(float(value))
    return float((value_tensor + torch.log(-torch.expm1(-value_tensor))).item())


def _positive_std(raw: Tensor) -> Tensor:
    return F.softplus(raw) + _EPS


def _safe_exp(value: Tensor) -> Tensor:
    # The bound is outside the useful FP32 posterior range and only prevents
    # numerical overflow while an optimizer is recovering from a bad step.
    return torch.exp(value.clamp(min=-60.0, max=60.0))


def regularized_horseshoe_variance(
    c2: Tensor, tau2: Tensor, upsilon2: Tensor
) -> Tensor:
    """Return c² tau² upsilon² / (c² + tau² upsilon²)."""

    unregularized_variance = tau2 * upsilon2
    return c2 * unregularized_variance / (
        c2 + unregularized_variance
    ).clamp_min(_EPS)


def _normal_expected_log_q(std: Tensor) -> Tensor:
    return -0.5 * (_LOG_2PI + 1.0 + 2.0 * torch.log(std))


def _expected_log_transformed_inverse_gamma(
    mean_log_x: Tensor,
    var_log_x: Tensor,
    prior_shape: float,
    expected_log_rate: Tensor,
    expected_rate: Tensor,
) -> Tensor:
    """E[log p(log x)] for x~IG(shape, rate).

    The ``+ log|dx/dlog(x)|`` Jacobian is included.  ``rate`` may itself be
    random (the reciprocal of an inverse-gamma auxiliary variable), in which
    case its two required expectations are supplied separately.
    """

    shape = mean_log_x.new_tensor(float(prior_shape))
    expected_reciprocal_x = _safe_exp(-mean_log_x + 0.5 * var_log_x)
    return (
        shape * expected_log_rate
        - torch.lgamma(shape)
        - shape * mean_log_x
        - expected_rate * expected_reciprocal_x
    )


def _inverse_gamma_auxiliary_kl(
    posterior_rate: Tensor,
    half_cauchy_scale: float,
) -> Tensor:
    """KL(q(lambda)||p(lambda)) for the half-Cauchy auxiliary.

    q(lambda)=IG(1, posterior_rate) is the coordinate-optimal factor and
    p(lambda)=IG(1/2, 1 / half_cauchy_scale**2).
    """

    q_shape = posterior_rate.new_tensor(1.0)
    p_shape = posterior_rate.new_tensor(0.5)
    p_rate = posterior_rate.new_tensor(1.0 / float(half_cauchy_scale) ** 2)
    expected_log_lambda = torch.log(posterior_rate) - torch.digamma(q_shape)
    expected_reciprocal_lambda = q_shape / posterior_rate

    expected_log_q = (
        q_shape * torch.log(posterior_rate)
        - torch.lgamma(q_shape)
        - (q_shape + 1.0) * expected_log_lambda
        - posterior_rate * expected_reciprocal_lambda
    )
    expected_log_p = (
        p_shape * torch.log(p_rate)
        - torch.lgamma(p_shape)
        - (p_shape + 1.0) * expected_log_lambda
        - p_rate * expected_reciprocal_lambda
    )
    return expected_log_q - expected_log_p


def _half_cauchy_hierarchy_kl(
    mean_log_x: Tensor,
    var_log_x: Tensor,
    posterior_aux_rate: Tensor,
    half_cauchy_scale: float,
    expected_log_q: Tensor,
) -> Tensor:
    """KL for q(log x)q(lambda) against the half-Cauchy hierarchy."""

    q_aux_shape = posterior_aux_rate.new_tensor(1.0)
    expected_log_prior_rate = (
        torch.digamma(q_aux_shape) - torch.log(posterior_aux_rate)
    )
    expected_prior_rate = q_aux_shape / posterior_aux_rate
    expected_log_prior_x = _expected_log_transformed_inverse_gamma(
        mean_log_x=mean_log_x,
        var_log_x=var_log_x,
        prior_shape=0.5,
        expected_log_rate=expected_log_prior_rate,
        expected_rate=expected_prior_rate,
    )
    return (
        expected_log_q
        - expected_log_prior_x
        + _inverse_gamma_auxiliary_kl(
            posterior_aux_rate, half_cauchy_scale
        )
    )


class LogNormalHalfCauchyScale(nn.Module):
    """Log-normal variational factor with a half-Cauchy hierarchy prior."""

    def __init__(
        self,
        half_cauchy_scale: float,
        init_log_squared_scale: float = 0.0,
        init_log_std: float = 0.1,
    ) -> None:
        super().__init__()
        if half_cauchy_scale <= 0:
            raise ValueError("half_cauchy_scale must be positive")
        self.half_cauchy_scale = float(half_cauchy_scale)
        self.mean = nn.Parameter(torch.tensor(float(init_log_squared_scale)))
        self.rho = nn.Parameter(
            torch.tensor(_inverse_softplus(float(init_log_std)))
        )
        initial_rate = math.exp(-float(init_log_squared_scale)) + (
            1.0 / self.half_cauchy_scale**2
        )
        self.register_buffer("aux_rate", torch.tensor(initial_rate))
        self.register_buffer(
            "fixed_point_updates", torch.zeros((), dtype=torch.long)
        )

    @property
    def std(self) -> Tensor:
        return _positive_std(self.rho)

    @property
    def variance(self) -> Tensor:
        return self.std.square()

    def rsample_log_squared(self) -> Tensor:
        return self.mean + self.std * torch.randn_like(self.mean)

    def rsample_squared(self) -> Tensor:
        return _safe_exp(self.rsample_log_squared())

    def expected_reciprocal(self) -> Tensor:
        return _safe_exp(-self.mean + 0.5 * self.variance)

    @torch.no_grad()
    def fixed_point_update(self) -> None:
        new_rate = self.expected_reciprocal() + (
            1.0 / self.half_cauchy_scale**2
        )
        self.aux_rate.copy_(new_rate)
        self.fixed_point_updates.add_(1)

    def kl_loss(self) -> Tensor:
        expected_log_q = _normal_expected_log_q(self.std)
        return _half_cauchy_hierarchy_kl(
            mean_log_x=self.mean,
            var_log_x=self.variance,
            posterior_aux_rate=self.aux_rate,
            half_cauchy_scale=self.half_cauchy_scale,
            expected_log_q=expected_log_q,
        ).sum()


class SharedInverseGammaSlab(nn.Module):
    """Model-wide q(log(c^2)) with an inverse-gamma prior."""

    def __init__(
        self,
        prior_shape: float = 2.0,
        prior_rate: float = 6.0,
        init_log_squared_scale: Optional[float] = None,
        init_log_std: float = 0.1,
    ) -> None:
        super().__init__()
        if prior_shape <= 0 or prior_rate <= 0:
            raise ValueError("inverse-gamma shape and rate must be positive")
        self.prior_shape = float(prior_shape)
        self.prior_rate = float(prior_rate)
        if init_log_squared_scale is None:
            # Initialize at the inverse-gamma mode.
            init_log_squared_scale = math.log(
                self.prior_rate / (self.prior_shape + 1.0)
            )
        self.mean = nn.Parameter(torch.tensor(float(init_log_squared_scale)))
        self.rho = nn.Parameter(
            torch.tensor(_inverse_softplus(float(init_log_std)))
        )
        object.__setattr__(self, "_current_sample", None)

    @property
    def std(self) -> Tensor:
        return _positive_std(self.rho)

    @property
    def variance(self) -> Tensor:
        return self.std.square()

    def begin_sample(self) -> Tensor:
        sample = _safe_exp(self.mean + self.std * torch.randn_like(self.mean))
        object.__setattr__(self, "_current_sample", sample)
        return sample

    def end_sample(self) -> None:
        object.__setattr__(self, "_current_sample", None)

    def current_sample(self) -> Tensor:
        sample = self._current_sample
        if sample is None:
            raise RuntimeError(
                "Shared slab was requested outside a model sampling context"
            )
        return sample

    def kl_loss(self) -> Tensor:
        expected_log_q = _normal_expected_log_q(self.std)
        prior_rate = self.mean.new_tensor(self.prior_rate)
        expected_log_prior = _expected_log_transformed_inverse_gamma(
            mean_log_x=self.mean,
            var_log_x=self.variance,
            prior_shape=self.prior_shape,
            expected_log_rate=torch.log(prior_rate),
            expected_rate=prior_rate,
        )
        return (expected_log_q - expected_log_prior).sum()


class _StructuredHorseshoeHidden(nn.Module):
    """Shared structured-posterior and hierarchy implementation."""

    def __init__(
        self,
        coefficient_count: int,
        group_count: int,
        slab: SharedInverseGammaSlab,
        *,
        local_scale: float = 1.0,
        global_scale: float = 1e-5,
        unit_norm: bool = True,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if coefficient_count <= 0 or group_count <= 0:
            raise ValueError("coefficient_count and group_count must be positive")
        if local_scale <= 0 or global_scale <= 0:
            raise ValueError("horseshoe scales must be positive")

        self.coefficient_count = int(coefficient_count)
        self.group_count = int(group_count)
        self.local_scale = float(local_scale)
        self.unit_norm = bool(unit_norm)
        self.has_bias = bool(bias)
        object.__setattr__(self, "_slab", slab)

        self.beta_mean = nn.Parameter(
            torch.empty(self.group_count, self.coefficient_count)
        )
        self.log_tau2_mean = nn.Parameter(torch.zeros(self.group_count))

        row_count = self.coefficient_count + 1
        self.psi_unconstrained = nn.Parameter(
            torch.full((row_count,), _inverse_softplus(1.0))
        )
        self.h_unconstrained = nn.Parameter(torch.empty(row_count))
        self.v_unconstrained = nn.Parameter(
            torch.full((self.group_count,), _inverse_softplus(1.0))
        )
        nn.init.normal_(self.h_unconstrained, mean=0.0, std=1.0)

        self.global_scale = LogNormalHalfCauchyScale(
            half_cauchy_scale=global_scale,
            # Starting open avoids a near-zero network before the likelihood
            # has produced a useful gradient; the prior still supplies the
            # paper's bg=1e-5 shrinkage pressure through the ELBO.
            init_log_squared_scale=0.0,
            init_log_std=0.1,
        )
        initial_tau_rate = torch.ones(self.group_count) * (
            1.0 + 1.0 / self.local_scale**2
        )
        self.register_buffer("tau_aux_rate", initial_tau_rate)
        self.register_buffer(
            "fixed_point_updates", torch.zeros((), dtype=torch.long)
        )
        # Retain the buffer for strict loading of the paper checkpoints.
        self.register_buffer("group_mask", torch.ones(self.group_count))

    def _positive_unit(self, raw: Tensor) -> Tensor:
        value = F.softplus(raw) + _EPS
        if self.unit_norm:
            value = value / value.norm(p=2).clamp_min(_EPS)
        return value

    def covariance_factors(self) -> Tuple[Tensor, Tensor, Tensor]:
        """Return diag(Psi), h, and diag(V)."""

        psi = self._positive_unit(self.psi_unconstrained)
        v = self._positive_unit(self.v_unconstrained)
        h = self.h_unconstrained
        if self.unit_norm:
            h = h / h.norm(p=2).clamp_min(_EPS)
        return psi, h, v

    def marginal_log_tau2(self) -> Tuple[Tensor, Tensor]:
        psi, h, v = self.covariance_factors()
        u_nn = psi[-1] + h[-1].square()
        return self.log_tau2_mean, u_nn * v

    def _sample_conditional_parameters(
        self,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Sample log(tau^2) and condition q(beta | log(tau^2))."""

        psi, h, v = self.covariance_factors()
        psi_beta = psi[:-1]
        h_beta = h[:-1]
        psi_nu = psi[-1]
        h_nu = h[-1]
        u_nn = psi_nu + h_nu.square()
        log_tau2_var = u_nn * v
        log_tau2 = self.log_tau2_mean + torch.sqrt(
            log_tau2_var.clamp_min(_EPS)
        ) * torch.randn_like(self.log_tau2_mean)

        conditional_shift = (
            (log_tau2 - self.log_tau2_mean) * h_nu / u_nn
        )
        conditional_beta_mean = self.beta_mean + (
            conditional_shift[:, None] * h_beta[None, :]
        )
        conditional_rank_coefficient = psi_nu / u_nn
        return (
            log_tau2,
            conditional_beta_mean,
            psi_beta,
            h_beta,
            conditional_rank_coefficient,
        )

    def _regularized_scale(self, log_tau2: Tensor) -> Tensor:
        tau2 = _safe_exp(log_tau2)
        upsilon2 = self.global_scale.rsample_squared()
        c2 = self._slab.current_sample()
        return torch.sqrt(
            regularized_horseshoe_variance(c2, tau2, upsilon2).clamp_min(_EPS)
        )

    def _matrix_normal_expected_log_q(
        self, psi: Tensor, h: Tensor, v: Tensor
    ) -> Tensor:
        row_count = self.coefficient_count + 1
        column_count = self.group_count
        # Matrix determinant lemma for U=diag(psi)+h h^T.
        logdet_u = torch.log(psi).sum() + torch.log1p(
            (h.square() / psi).sum()
        )
        logdet_v = torch.log(v).sum()
        entropy = 0.5 * (
            row_count * column_count * (1.0 + _LOG_2PI)
            + column_count * logdet_u
            + row_count * logdet_v
        )
        return -entropy

    def kl_components(self) -> Dict[str, Tensor]:
        psi, h, v = self.covariance_factors()
        expected_log_q_b = self._matrix_normal_expected_log_q(psi, h, v)

        beta_variance = (
            (psi[:-1] + h[:-1].square())[:, None] * v[None, :]
        ).transpose(0, 1)
        expected_beta_square = self.beta_mean.square() + beta_variance
        expected_log_prior_beta = -0.5 * (
            self.coefficient_count * self.group_count * _LOG_2PI
            + expected_beta_square.sum()
        )

        log_tau2_variance = (psi[-1] + h[-1].square()) * v
        q_aux_shape = self.tau_aux_rate.new_tensor(1.0)
        expected_log_tau_rate = (
            torch.digamma(q_aux_shape) - torch.log(self.tau_aux_rate)
        )
        expected_tau_rate = q_aux_shape / self.tau_aux_rate
        expected_log_prior_tau = _expected_log_transformed_inverse_gamma(
            mean_log_x=self.log_tau2_mean,
            var_log_x=log_tau2_variance,
            prior_shape=0.5,
            expected_log_rate=expected_log_tau_rate,
            expected_rate=expected_tau_rate,
        ).sum()
        tau_auxiliary = _inverse_gamma_auxiliary_kl(
            self.tau_aux_rate, self.local_scale
        ).sum()

        structured = (
            expected_log_q_b
            - expected_log_prior_beta
            - expected_log_prior_tau
            + tau_auxiliary
        )
        return {
            "structured_beta_tau": structured,
            "global_upsilon": self.global_scale.kl_loss(),
        }

    def kl_loss(self) -> Tensor:
        components = self.kl_components()
        return sum(components.values())

    @torch.no_grad()
    def fixed_point_update(self) -> None:
        mean, variance = self.marginal_log_tau2()
        new_rate = _safe_exp(-mean + 0.5 * variance) + (
            1.0 / self.local_scale**2
        )
        self.tau_aux_rate.copy_(new_rate)
        self.global_scale.fixed_point_update()
        self.fixed_point_updates.add_(1)

class StructuredHorseshoeLinear(_StructuredHorseshoeHidden):
    """Hidden Linear layer with one horseshoe group per output unit."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        slab: SharedInverseGammaSlab,
        *,
        bias: bool = True,
        local_scale: float = 1.0,
        global_scale: float = 1e-5,
        unit_norm: bool = True,
    ) -> None:
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        super().__init__(
            coefficient_count=self.in_features + int(bool(bias)),
            group_count=self.out_features,
            slab=slab,
            local_scale=local_scale,
            global_scale=global_scale,
            unit_norm=unit_norm,
            bias=bias,
        )
        nn.init.kaiming_uniform_(
            self.beta_mean[:, : self.in_features], a=math.sqrt(5)
        )
        if bias:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.beta_mean[:, -1], -bound, bound)

    @classmethod
    def from_deterministic(
        cls,
        layer: nn.Linear,
        slab: SharedInverseGammaSlab,
        **kwargs,
    ) -> "StructuredHorseshoeLinear":
        anchor_weight = bool(kwargs.pop("anchor_weight", False))
        result = cls(
            layer.in_features,
            layer.out_features,
            slab,
            bias=layer.bias is not None,
            **kwargs,
        )
        with torch.no_grad():
            if anchor_weight:
                result.register_buffer(
                    "wstar_weight", layer.weight.detach().clone(), persistent=True
                )
                result.beta_mean[:, : layer.in_features].zero_()
            else:
                result.beta_mean[:, : layer.in_features].copy_(layer.weight)
            if layer.bias is not None:
                result.beta_mean[:, -1].copy_(layer.bias)
        return result

    def forward(self, input: Tensor) -> Tensor:
        (
            log_tau2,
            conditional_mean,
            psi_beta,
            h_beta,
            rank_coefficient,
        ) = self._sample_conditional_parameters()
        weight_mean = conditional_mean[:, : self.in_features]
        bias_mean = conditional_mean[:, -1] if self.has_bias else None
        mean = F.linear(input, weight_mean, bias_mean)

        diagonal_quadratic = F.linear(
            input.square(), psi_beta[: self.in_features].unsqueeze(0)
        ).squeeze(-1)
        rank_projection = F.linear(
            input, h_beta[: self.in_features].unsqueeze(0)
        ).squeeze(-1)
        if self.has_bias:
            diagonal_quadratic = diagonal_quadratic + psi_beta[-1]
            rank_projection = rank_projection + h_beta[-1]
        row_quadratic = diagonal_quadratic + (
            rank_coefficient * rank_projection.square()
        )
        _, _, v = self.covariance_factors()
        beta_variance = row_quadratic.unsqueeze(-1) * v
        beta_activation = mean + torch.sqrt(
            beta_variance.clamp_min(_EPS)
        ) * torch.randn_like(mean)

        scale = self._regularized_scale(log_tau2)
        output = beta_activation * scale
        if hasattr(self, "wstar_weight"):
            output = output + F.linear(input, self.wstar_weight, None)
        return output


class StructuredHorseshoeConv2d(_StructuredHorseshoeHidden):
    """Conv2d layer with one horseshoe group per output channel.

    A paired normalization layer can request deferred channel scaling.  In
    that case this module returns the sampled ``beta`` activation and the
    model wrapper applies the same sampled regularized-horseshoe scale after
    normalization.  Keeping the scale outside BatchNorm prevents train-mode
    batch statistics from cancelling a positive channel scale.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        slab: SharedInverseGammaSlab,
        *,
        stride=1,
        padding=0,
        dilation=1,
        groups: int = 1,
        bias: bool = True,
        local_scale: float = 1.0,
        global_scale: float = 1e-5,
        unit_norm: bool = True,
    ) -> None:
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise ValueError("in_channels and out_channels must divide groups")
        kernel_size = nn.modules.utils._pair(kernel_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = kernel_size
        self.stride = nn.modules.utils._pair(stride)
        self.padding = nn.modules.utils._pair(padding)
        self.dilation = nn.modules.utils._pair(dilation)
        self.groups = int(groups)
        self.scale_after_normalization = False
        self._pending_post_norm_scale: Optional[Tensor] = None
        self.weight_shape = (
            self.out_channels,
            self.in_channels // self.groups,
            *self.kernel_size,
        )
        weight_coefficient_count = math.prod(self.weight_shape[1:])
        self.weight_coefficient_count = weight_coefficient_count
        super().__init__(
            coefficient_count=weight_coefficient_count + int(bool(bias)),
            group_count=self.out_channels,
            slab=slab,
            local_scale=local_scale,
            global_scale=global_scale,
            unit_norm=unit_norm,
            bias=bias,
        )
        beta_weight = self.beta_mean[:, :weight_coefficient_count].view(
            self.weight_shape
        )
        nn.init.kaiming_uniform_(beta_weight, a=math.sqrt(5))
        if bias:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(beta_weight)
            bound = 1.0 / math.sqrt(fan_in)
            nn.init.uniform_(self.beta_mean[:, -1], -bound, bound)

    @classmethod
    def from_deterministic(
        cls,
        layer: nn.Conv2d,
        slab: SharedInverseGammaSlab,
        **kwargs,
    ) -> "StructuredHorseshoeConv2d":
        anchor_weight = bool(kwargs.pop("anchor_weight", False))
        result = cls(
            layer.in_channels,
            layer.out_channels,
            layer.kernel_size,
            slab,
            stride=layer.stride,
            padding=layer.padding,
            dilation=layer.dilation,
            groups=layer.groups,
            bias=layer.bias is not None,
            **kwargs,
        )
        with torch.no_grad():
            if anchor_weight:
                result.register_buffer(
                    "wstar_weight", layer.weight.detach().clone(), persistent=True
                )
                result.beta_mean[:, : result.weight_coefficient_count].zero_()
            else:
                result.beta_mean[:, : result.weight_coefficient_count].copy_(
                    layer.weight.reshape(layer.out_channels, -1)
                )
            if layer.bias is not None:
                result.beta_mean[:, -1].copy_(layer.bias)
        return result

    def _shared_kernel(self, coefficient: Tensor) -> Tensor:
        base = coefficient[: self.weight_coefficient_count].view(
            1, self.in_channels // self.groups, *self.kernel_size
        )
        return base.expand(self.out_channels, -1, -1, -1)

    def defer_scale_to_post_norm(self, enabled: bool = True) -> None:
        """Apply sampled scale/mask after a paired normalization module."""

        self.scale_after_normalization = bool(enabled)
        self._pending_post_norm_scale = None

    def apply_deferred_scale(self, output: Tensor) -> Tensor:
        """Consume and apply the scale sampled by the preceding forward."""

        scale = self._pending_post_norm_scale
        self._pending_post_norm_scale = None
        if scale is None:
            raise RuntimeError(
                "Paired normalization ran without a pending horseshoe scale"
            )
        shape = [1, self.out_channels] + [1] * (output.ndim - 2)
        result = output * scale.to(output).view(*shape)
        return result

    def forward(self, input: Tensor) -> Tensor:
        (
            log_tau2,
            conditional_mean,
            psi_beta,
            h_beta,
            rank_coefficient,
        ) = self._sample_conditional_parameters()
        weight_mean = conditional_mean[
            :, : self.weight_coefficient_count
        ].view(self.weight_shape)
        bias_mean = conditional_mean[:, -1] if self.has_bias else None
        mean = F.conv2d(
            input,
            weight_mean,
            bias_mean,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )

        diagonal_quadratic = F.conv2d(
            input.square(),
            self._shared_kernel(psi_beta),
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        rank_projection = F.conv2d(
            input,
            self._shared_kernel(h_beta),
            None,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if self.has_bias:
            diagonal_quadratic = diagonal_quadratic + psi_beta[-1]
            rank_projection = rank_projection + h_beta[-1]
        row_quadratic = diagonal_quadratic + (
            rank_coefficient * rank_projection.square()
        )
        _, _, v = self.covariance_factors()
        beta_variance = row_quadratic * v.view(1, -1, 1, 1)
        beta_activation = mean + torch.sqrt(
            beta_variance.clamp_min(_EPS)
        ) * torch.randn_like(mean)

        scale = self._regularized_scale(log_tau2)
        if self.scale_after_normalization:
            if self._pending_post_norm_scale is not None:
                raise RuntimeError(
                    "Deferred horseshoe scale was not consumed by the paired "
                    "normalization layer"
                )
            self._pending_post_norm_scale = scale
            return beta_activation

        output = beta_activation * scale.view(1, -1, 1, 1)
        if hasattr(self, "wstar_weight"):
            output = output + F.conv2d(
                input,
                self.wstar_weight,
                None,
                self.stride,
                self.padding,
                self.dilation,
                self.groups,
            )
        return output


class HorseshoeOutputLinear(nn.Module):
    """Non-centered output layer w=kappa*beta, without pruning."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        kappa_scale: float = 5.0,
        posterior_std: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.has_bias = bool(bias)
        self.beta_weight_mean = nn.Parameter(
            torch.empty(self.out_features, self.in_features)
        )
        self.beta_weight_rho = nn.Parameter(
            torch.full(
                (self.out_features, self.in_features),
                _inverse_softplus(posterior_std),
            )
        )
        if bias:
            self.beta_bias_mean = nn.Parameter(torch.empty(self.out_features))
            self.beta_bias_rho = nn.Parameter(
                torch.full(
                    (self.out_features,), _inverse_softplus(posterior_std)
                )
            )
        else:
            self.register_parameter("beta_bias_mean", None)
            self.register_parameter("beta_bias_rho", None)
        self.kappa = LogNormalHalfCauchyScale(
            half_cauchy_scale=kappa_scale,
            init_log_squared_scale=0.0,
            init_log_std=0.1,
        )
        nn.init.kaiming_uniform_(self.beta_weight_mean, a=math.sqrt(5))
        if bias:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.beta_bias_mean, -bound, bound)

    @classmethod
    def from_deterministic(
        cls, layer: nn.Linear, **kwargs
    ) -> "HorseshoeOutputLinear":
        anchor_weight = bool(kwargs.pop("anchor_weight", False))
        result = cls(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            **kwargs,
        )
        with torch.no_grad():
            if anchor_weight:
                result.register_buffer(
                    "wstar_weight", layer.weight.detach().clone(), persistent=True
                )
                result.beta_weight_mean.zero_()
            else:
                result.beta_weight_mean.copy_(layer.weight)
            if layer.bias is not None:
                result.beta_bias_mean.copy_(layer.bias)
        return result

    def forward(self, input: Tensor) -> Tensor:
        weight_std = _positive_std(self.beta_weight_rho)
        mean = F.linear(input, self.beta_weight_mean, self.beta_bias_mean)
        variance = F.linear(
            input.square(),
            weight_std.square(),
            None
            if self.beta_bias_rho is None
            else _positive_std(self.beta_bias_rho).square(),
        )
        beta_activation = mean + torch.sqrt(
            variance.clamp_min(_EPS)
        ) * torch.randn_like(mean)
        kappa = torch.sqrt(self.kappa.rsample_squared().clamp_min(_EPS))
        output = kappa * beta_activation
        if hasattr(self, "wstar_weight"):
            output = output + F.linear(input, self.wstar_weight, None)
        return output

    def kl_components(self) -> Dict[str, Tensor]:
        weight_std = _positive_std(self.beta_weight_rho)
        beta_kl = 0.5 * (
            self.beta_weight_mean.square()
            + weight_std.square()
            - 1.0
            - torch.log(weight_std.square())
        ).sum()
        if self.beta_bias_mean is not None:
            bias_std = _positive_std(self.beta_bias_rho)
            beta_kl = beta_kl + 0.5 * (
                self.beta_bias_mean.square()
                + bias_std.square()
                - 1.0
                - torch.log(bias_std.square())
            ).sum()
        return {"output_beta": beta_kl, "output_kappa": self.kappa.kl_loss()}

    def kl_loss(self) -> Tensor:
        return sum(self.kl_components().values())

    @torch.no_grad()
    def fixed_point_update(self) -> None:
        self.kappa.fixed_point_update()


__all__ = [
    "anchored_coefficient",
    "HorseshoeOutputLinear",
    "LogNormalHalfCauchyScale",
    "SharedInverseGammaSlab",
    "StructuredHorseshoeConv2d",
    "StructuredHorseshoeLinear",
    "regularized_horseshoe_variance",
]
