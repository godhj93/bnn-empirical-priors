import torch
import torch.nn as nn
import torch.distributions as distributions
from itertools import repeat
import collections
from torch.nn import functional as F
standard_normal = distributions.Normal(0, 1)    

def get_kernel_size(x, n):
        if isinstance(x, collections.abc.Iterable):
            return tuple(x)
        return tuple(repeat(x, n))

import torch
import torch.nn as nn
from torch.distributions import Normal, HalfCauchy, LogNormal, LowRankMultivariateNormal, kl_divergence
import math
from termcolor import colored

def standard_normal_cdf(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))

class BaseVariationalLayer_(nn.Module):
    def __init__(self, spike_and_slab_pi=0.5, horseshoe_tau=0.1):
        super().__init__()
        self._dnn_to_bnn_flag = False
        
    @property
    def dnn_to_bnn_flag(self):
        return self._dnn_to_bnn_flag

    @dnn_to_bnn_flag.setter
    def dnn_to_bnn_flag(self, value):
        self._dnn_to_bnn_flag = value

    def set_posterior(self, posterior_type='mean_field', posterior_rank=4):
        """Optimizer 생성 전에 posterior covariance = D + L @ L.T를 설정.

        D = diag(softplus(rho)**2): 기존 rho로 학습하는 diagonal covariance.
        L: shape (n, r)의 학습 파라미터. n은 해당 텐서의 원소 수, r은 posterior_rank.
        Weight와 bias는 각각 독립적인 D, L을 사용한다.
        Prior의 sigma buffer는 기존과 같이 표준편차를 저장한다.
        """
        if posterior_type not in ('mean_field', 'correlated_gaussian'):
            raise ValueError(f"Unknown posterior_type: {posterior_type}")
        if (isinstance(posterior_rank, bool)
                or not isinstance(posterior_rank, int) or posterior_rank < 0):
            raise ValueError("posterior_rank must be a non-negative integer")
        if posterior_type == 'correlated_gaussian':
            if self.prior_type != 'normal':
                raise ValueError("correlated_gaussian requires prior_type='normal'")
            if getattr(self, 'quant_prepare', False):
                raise ValueError("correlated_gaussian does not support quantization")

        if (getattr(self, 'posterior_type', None) == posterior_type
                and getattr(self, 'posterior_rank', None) == posterior_rank):
            return

        self.posterior_type = posterior_type
        self.posterior_rank = posterior_rank
        rho_weight = (self.rho_weight if hasattr(self, 'rho_weight')
                      else self.rho_kernel)
        for name, rho in (('L_weight', rho_weight),
                          ('L_bias', self.rho_bias)):
            L = None
            if posterior_type == 'correlated_gaussian' and rho is not None:
                n, r = rho.numel(), posterior_rank
                L = nn.Parameter(rho.new_empty(n, r))
                # sqrt(diag(D)) = softplus(rho).
                # L=0에서는 KL의 L gradient가 0이므로 작은 난수로 시작한다.
                # 각 행의 L 크기는 diagonal 표준편차의 약 1%로 초기화한다.
                with torch.no_grad():
                    sigma_diag = F.softplus(rho.detach()).reshape(n, 1)
                    L.normal_()
                    L.mul_(sigma_diag * (0.01 / math.sqrt(max(r, 1))))
            self.register_parameter(name, L)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # 변수명을 바꾸기 전 checkpoint도 L_weight / L_bias로 읽는다.
        for old_name, new_name in (('cov_factor_weight', 'L_weight'),
                                   ('cov_factor_bias', 'L_bias')):
            old_key, new_key = prefix + old_name, prefix + new_name
            if old_key in state_dict and new_key not in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def sample_low_rank(self, L, shape):
        """z ~ N(0, I_r)를 뽑아 L @ z를 반환. Cov(L @ z) = L @ L.T."""
        with torch.autocast(device_type=L.device.type, enabled=False):
            output_dtype = L.dtype
            dtype = (torch.float32 if L.dtype in
                     (torch.float16, torch.bfloat16) else L.dtype)
            L = L.to(dtype=dtype)
            z = torch.randn(L.shape[1], device=L.device, dtype=dtype)
            return (L @ z).reshape(shape).to(dtype=output_dtype)

    def kl_div_correlated_gaussian(self, mu_q, sigma_q, L_q,
                                   mu_p=0.0, sigma_p=1.0):
        """KL(q || p), q = N(mu_q, D_q + L_q @ L_q.T), p = N(mu_p, D_p)."""
        if L_q.ndim != 2 or L_q.shape[0] != mu_q.numel():
            raise ValueError("L_q must have shape (mu_q.numel(), rank)")

        with torch.autocast(device_type=mu_q.device.type, enabled=False):
            # 1. Tensor conversion (Device / dtype 동기화, AMP에서는 FP32)
            device = mu_q.device
            dtype = (torch.float32 if mu_q.dtype in
                     (torch.float16, torch.bfloat16) else mu_q.dtype)
            mu_q = mu_q.to(dtype=dtype)
            sigma_q = sigma_q.to(device=device, dtype=dtype)
            mu_p = torch.as_tensor(mu_p, device=device, dtype=dtype)
            sigma_p = torch.as_tensor(sigma_p, device=device, dtype=dtype)
            L_q = L_q.to(device=device, dtype=dtype)

            # Conv / Linear 파라미터를 하나의 Gaussian 벡터로 변환
            sigma_q = torch.broadcast_to(sigma_q, mu_q.shape).reshape(-1)
            mu_p = torch.broadcast_to(mu_p, mu_q.shape).reshape(-1)
            sigma_p = torch.broadcast_to(sigma_p, mu_q.shape).reshape(-1)
            mu_q = mu_q.reshape(-1)
            diag_D_q = sigma_q**2  # D_q의 대각 성분 (분산)
            diag_D_p = sigma_p**2  # D_p의 대각 성분 (분산)

            # 2. Posterior q(w), Prior p(w)
            if L_q.shape[1] == 0:
                # r=0: LowRankMultivariateNormal은 rank 0을 지원하지 않음
                q_dist = Normal(mu_q, sigma_q)
                p_dist = Normal(mu_p, sigma_p)
            else:
                # q(w) = N(mu_q, D_q + L_q @ L_q.T)
                # cov_factor / cov_diag는 PyTorch API에서 정한 인자명이다.
                q_dist = LowRankMultivariateNormal(
                    loc=mu_q,
                    cov_factor=L_q,
                    cov_diag=diag_D_q)

                # p(w) = N(mu_p, D_p): L_p=0이므로 prior는 diagonal이다.
                L_p = mu_p.new_zeros(mu_p.numel(), 1)
                p_dist = LowRankMultivariateNormal(
                    loc=mu_p,
                    cov_factor=L_p,
                    cov_diag=diag_D_p)

            # 3. KL Divergence: KL(q || p)
            kl = kl_divergence(q_dist, p_dist)
            return kl.sum()

    # def kl_div(self, mu_q, sigma_q, mu_p, sigma_p, b_p, nu_p, prior_type):
    def kl_div(self, mu_q, sigma_q, mu_p=0.0, sigma_p=1.0, b_p=1.0, nu_p=1.0,
               prior_type='normal', posterior_type='mean_field', L_q=None):
        """
        수정 사항:
        1. 인자 기본값을 torch.Tensor()에서 float로 변경 (GPU 에러 방지)
        2. Student-t 계산 시 (w - mu_p) 반영
        3. Cauchy 구현 추가
        """
        
        if posterior_type == 'correlated_gaussian':
            if prior_type != 'normal':
                raise ValueError("correlated_gaussian requires prior_type='normal'")
            if L_q is None:
                raise ValueError("correlated_gaussian requires L_q")
            return self.kl_div_correlated_gaussian(
                mu_q, sigma_q, L_q, mu_p, sigma_p)
        if posterior_type != 'mean_field':
            raise ValueError(f"Unknown posterior_type: {posterior_type}")

        # 1. Tensor conversion (Device 동기화)
        device = mu_q.device
        if not isinstance(mu_p, torch.Tensor): mu_p = torch.tensor(mu_p, device=device)
        if not isinstance(sigma_p, torch.Tensor): sigma_p = torch.tensor(sigma_p, device=device)
        if not isinstance(b_p, torch.Tensor): b_p = torch.tensor(b_p, device=device)
        if not isinstance(nu_p, torch.Tensor): nu_p = torch.tensor(nu_p, device=device)
        
        # -----------------------------------------------------------
        # Prior 1: Normal
        # -----------------------------------------------------------
        if prior_type == 'normal':
            
            kl = torch.log(sigma_p) - torch.log(sigma_q) + \
                (sigma_q**2 + (mu_q - mu_p)**2) / (2 * (sigma_p**2)) - 0.5
            
            return kl.sum()
            # return kl.mean()

        # -----------------------------------------------------------
        # Prior 2: Laplace
        # -----------------------------------------------------------
        elif prior_type == 'laplace':
            
            mu_q_offset = mu_q - mu_p
            b_p = sigma_p
            
            # self._standard_normal_cdf가 클래스 내부에 정의되어 있다고 가정
            exp_abs_val = sigma_q * torch.sqrt(torch.tensor(2.0 / torch.pi)) * \
                        torch.exp(-mu_q_offset**2 / (2 * sigma_q**2)) + \
                        mu_q_offset * (1 - 2 * standard_normal_cdf(-mu_q_offset / sigma_q))
            
            kl = torch.log(2 * b_p) - 0.5 * torch.log(2 * torch.pi * sigma_q**2) - 0.5 + \
                (1 / b_p) * exp_abs_val
            
            return kl.sum()

        # -----------------------------------------------------------
        # Prior 3: Student-t
        # -----------------------------------------------------------
        elif prior_type == 'student-t':
            # 1. Sampling 설정 (Reparameterization Trick)
            if mu_q.requires_grad:
                L = 10  # Training
            else:
                L = 1   # Inference
            
            nu = torch.Tensor([3.0]).to(mu_q.device)       # Degrees of Freedom (Student-t uses fixed nu=3)
            mu = mu_p       # Prior Mean (Location)
            sigma = sigma_p

            # q(w)에서 샘플링 수행
            # mu_q, sigma_q: [Batch, Out, In] -> expanded: [L, Batch, Out, In]
            mu_q_expanded = mu_q.unsqueeze(0).expand(L, *mu_q.shape)
            sigma_q_expanded = sigma_q.unsqueeze(0).expand(L, *sigma_q.shape)
            
            epsilon = torch.randn_like(mu_q_expanded)
            w_sample = mu_q_expanded + sigma_q_expanded * epsilon
            
            # 2. Log q(w) 계산 (Variational Posterior)
            # q는 Gaussian이므로 Normal log_prob 사용
            log_q = Normal(mu_q_expanded, sigma_q_expanded).log_prob(w_sample)

            # 3. Log p(w) 계산 (Prior: Generalized Student-t)
            # 수식: log p(w) = log_C - log(sigma) - (nu+1)/2 * log(1 + (1/nu)*((w-mu)/sigma)^2)
            
            # (1) Log Normalization Constant (상수항)
            # lgamma: log-gamma function
            log_norm_const = torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - \
                             0.5 * torch.log(nu * torch.pi)
            
            # (2) Main Log Probability Term
            # sigma가 분모에 들어가 스케일링을 수행하고, log(sigma)가 전체 확률 높이를 조절함
            # w_sample과 mu, sigma, nu 사이의 브로드캐스팅은 PyTorch가 자동 처리
            log_p = log_norm_const - torch.log(sigma) - \
                    ((nu + 1) / 2) * torch.log(1 + (1 / nu) * ((w_sample - mu) / sigma)**2)
            
            # 4. KL Divergence Approximation (Monte Carlo)
            # KL = E_q [ log q(w) - log p(w) ]
            kl_samples = log_q - log_p
            
            # L개 샘플에 대해 평균 -> 배치 요소들에 대해 평균 -> 최종 스칼라 반환
            
            return kl_samples.mean()

        # -----------------------------------------------------------
        # Prior 4: Cauchy
        # -----------------------------------------------------------
        elif prior_type == 'cauchy':
            if mu_q.requires_grad: L = 10
            else: L = 1
            
            mu = mu_p
            sigma = sigma_p
            
            # Reparameterization Trick
            mu_q_exp = mu_q.unsqueeze(0).expand(L, *mu_q.shape)
            sigma_q_exp = sigma_q.unsqueeze(0).expand(L, *sigma_q.shape)
            epsilon = torch.randn_like(mu_q_exp)
            w_sample = mu_q_exp + sigma_q_exp * epsilon
            
            # Log q(w)
            log_q = Normal(mu_q_exp, sigma_q_exp).log_prob(w_sample)
            
            # Log p(w) [Location-Scale Cauchy]
            # Cauchy는 nu=1이므로 gamma function 부분들이 상수로 계산됨
            # log(Gamma(1)/Gamma(0.5)/sqrt(pi)) = log(1/pi) = -log(pi)
            
            log_pi = torch.log(torch.tensor(torch.pi, device=mu_q.device))
            
            log_p = -log_pi - torch.log(sigma) - \
                    torch.log(1 + ((w_sample - mu) / sigma)**2)
            
            kl_samples = log_q - log_p
            
            return kl_samples.mean()

        else:
            raise ValueError(f"Unknown prior_type: {prior_type}")
    
    
    def apply_spike_and_slab_gate(self, sample, gate):
        if getattr(self, 'wstar_shrinkage_prior', False):
            return self.prior_weight_mu + gate * (sample - self.prior_weight_mu)
        return gate * sample

    def kl_div_spike_and_slab(self, mu_q, sigma_q, log_alpha, mu_p, sigma_p, pi_p):
        
        eps = 1e-8
        device = mu_q.device
        if not isinstance(mu_p, torch.Tensor):
            mu_p = torch.tensor(mu_p, device=device)
        if not isinstance(sigma_p, torch.Tensor):
            sigma_p = torch.tensor(sigma_p, device=device)
        if not isinstance(pi_p, torch.Tensor):
            pi_p = torch.tensor(pi_p, device=device).clamp(eps, 1.0 - eps)
            
        alpha_q = torch.sigmoid(log_alpha).clamp(eps, 1.0 - eps)
        
        kl_bernoulli = alpha_q * torch.log(alpha_q / pi_p) + (1 - alpha_q) * torch.log((1 - alpha_q) / (1 - pi_p))
        
        kl_gaussian = torch.log(sigma_p / sigma_q) - 0.5 + (sigma_q**2 + (mu_q - mu_p)**2) / (2 * sigma_p**2)
        
        kl = kl_bernoulli + alpha_q * kl_gaussian
        
        return kl.sum()
        
    def kl_div_horseshoe(self, mu_q, sigma_q, l_loc, l_scale, t_loc, t_scale, sigma_p):
        eps = 1e-8
        device = mu_q.device
        L = 5 if mu_q.requires_grad else 1  # MC samples

        # 1) LogNormal 파라미터를 softplus로 안정화
        q_lambda_scale = F.softplus(l_scale) + eps
        q_tau_scale = F.softplus(t_scale) + eps

        w_dist = Normal(mu_q, sigma_q)
        lambda_dist = LogNormal(l_loc, q_lambda_scale)
        tau_dist = LogNormal(t_loc, q_tau_scale)

        # 2) L개 병렬 sampling
        w_samples = w_dist.rsample((L,))                        # [L, out, in, k, k]
        lambda_samples = lambda_dist.rsample((L,)).clamp(min=eps)  # [L, out, in, k, k]
        tau_samples = tau_dist.rsample((L,)).clamp(min=eps)        # [L, 1]

        # tau를 lambda와 같은 차원으로 맞추기
        # [L, 1] → [L, 1, 1, 1, 1] (Conv2d) 또는 [L, 1, 1] (Linear)
        tau_samples = tau_samples.view(L, *([1] * mu_q.dim()))
        
        # 3) log q
        log_q_w = w_dist.log_prob(w_samples)                 # [L, out, in, k, k]
        log_q_lambda = lambda_dist.log_prob(lambda_samples)  # [L, out, in, k, k]
        log_q_tau = tau_dist.log_prob(tau_samples)            # [L, 1]

        # 4) log p
        p_w = Normal(
            torch.zeros_like(w_samples),
            (lambda_samples * tau_samples).clamp(min=eps)
        )
        p_lambda = HalfCauchy(scale=sigma_p)
        p_tau = HalfCauchy(scale=torch.tensor(1.0, device=device))

        log_p_w = p_w.log_prob(w_samples)
        log_p_lambda = p_lambda.log_prob(lambda_samples)
        log_p_tau = p_tau.log_prob(tau_samples)

        # 5) L개 sample 평균 → weight 합
        kl_w = (log_q_w - log_p_w).mean(dim=0).sum()
        kl_lambda = (log_q_lambda - log_p_lambda).mean(dim=0).sum()
        kl_tau = (log_q_tau - log_p_tau).mean(dim=0).sum()

        return kl_w + kl_lambda + kl_tau
