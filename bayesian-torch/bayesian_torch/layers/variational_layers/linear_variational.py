from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Module, Parameter
from ..base_variational_layer import BaseVariationalLayer_
import math
from torch.quantization.observer import HistogramObserver, PerChannelMinMaxObserver, MinMaxObserver
from torch.quantization.qconfig import QConfig


class LinearReparameterization(BaseVariationalLayer_):
    def __init__(self,
                 in_features,
                 out_features,
                 prior_mean=0,
                 prior_variance=1,
                 prior_type=None,
                 posterior_mu_init=0,
                 posterior_rho_init=-3.0,
                 spike_and_slab_pi=0.5, # Spike-and-Slab prior
                 bias=True,
                 spike_and_slab_forward=True,
                 posterior_type='mean_field',
                 posterior_rank=4):
        """
        Implements Linear layer with reparameterization trick.

        Inherits from bayesian_torch.layers.BaseVariationalLayer_

        Parameters:
            in_features: int -> size of each input sample,
            out_features: int -> size of each output sample,
            prior_mean: float -> mean of the prior arbitrary distribution to be used on the complexity cost,
            prior_variance: float -> variance of the prior arbitrary distribution to be used on the complexity cost,
            posterior_mu_init: float -> init trainable mu parameter representing mean of the approximate posterior,
            posterior_rho_init: float -> init trainable rho parameter representing the sigma of the approximate posterior through softplus function,
            bias: bool -> if set to False, the layer will not learn an additive bias. Default: True,
            posterior_type: 'mean_field' or 'correlated_gaussian' (diagonal Gaussian prior),
            posterior_rank: rank r of L in covariance D + L @ L.T,
        """
        super(LinearReparameterization, self).__init__(spike_and_slab_pi=spike_and_slab_pi)
        assert prior_type is not None, "prior_type must be specified for LinearReparameterization layer"
        assert prior_type in ['normal', 'laplace', 'student-t', 'spike-and-slab', 'horseshoe', 'cauchy'], "prior_type must be one of ['normal', 'laplace', 'student-t', 'spike-and-slab', 'horseshoe', 'cauchy']"

        self.in_features = in_features
        self.out_features = out_features
        self.prior_mean = prior_mean
        self.prior_variance = prior_variance
        self.posterior_mu_init = posterior_mu_init,  # mean of weight
        self.prior_type = prior_type # Store prior type
        # variance of weight --> sigma = log (1 + exp(rho))
        self.posterior_rho_init = posterior_rho_init,
        self.bias = bias
        self.spike_and_slab_forward = spike_and_slab_forward

        self.mu_weight = Parameter(torch.Tensor(out_features, in_features))
        self.rho_weight = Parameter(torch.Tensor(out_features, in_features))
        if prior_type == 'spike-and-slab':
            self.spike_and_slab_pi = spike_and_slab_pi
            self.log_alpha_weight = Parameter(torch.Tensor(out_features, in_features)) # Spike-and-Slab prior
        elif prior_type == 'horseshoe':
            self.l_loc_weight = Parameter(torch.Tensor(out_features, in_features))
            self.l_scale_weight = Parameter(torch.Tensor(out_features, in_features))
            self.t_loc_weight = Parameter(torch.Tensor(1))
            self.t_scale_weight = Parameter(torch.Tensor(1))
            
            
        self.register_buffer('eps_weight',
                             torch.Tensor(out_features, in_features),
                             persistent=False)
        self.register_buffer('prior_weight_mu',
                             torch.Tensor(out_features, in_features),
                             persistent=False)
        self.register_buffer('prior_weight_sigma',
                             torch.Tensor(out_features, in_features),
                             persistent=False)
        if bias:
            self.mu_bias = Parameter(torch.Tensor(out_features))
            self.rho_bias = Parameter(torch.Tensor(out_features))
            if prior_type == 'spike-and-slab':
                self.log_alpha_bias = Parameter(torch.Tensor(out_features)) # Spike-and-Slab prior
            elif prior_type == 'horseshoe':
                self.l_loc_bias = Parameter(torch.Tensor(out_features))
                self.l_scale_bias = Parameter(torch.Tensor(out_features))
                self.t_loc_bias = Parameter(torch.Tensor(1))
                self.t_scale_bias = Parameter(torch.Tensor(1))
                
            self.register_buffer(
                'eps_bias',
                torch.Tensor(out_features),
                persistent=False)
            self.register_buffer(
                'prior_bias_mu',
                torch.Tensor(out_features),
                persistent=False)
            self.register_buffer('prior_bias_sigma',
                                 torch.Tensor(out_features),
                                 persistent=False)
        else:
            if prior_type == 'spike-and-slab':
                self.register_parameter('log_alpha_bias', None) # Spike-and-Slab prior
            elif prior_type == 'horseshoe':
                self.register_parameter('l_loc_bias', None)
                self.register_parameter('l_scale_bias', None)
                self.register_parameter('t_loc_bias', None)
                self.register_parameter('t_scale_bias', None)
                
            self.register_buffer('prior_bias_mu', None, persistent=False)
            self.register_buffer('prior_bias_sigma', None, persistent=False)
            self.register_parameter('mu_bias', None)
            self.register_parameter('rho_bias', None)
            self.register_buffer('eps_bias', None, persistent=False)

        self.init_parameters()
        self.quant_prepare=False
        self.set_posterior(posterior_type, posterior_rank)
    
    def prepare(self):
        if self.posterior_type == 'correlated_gaussian':
            raise ValueError("correlated_gaussian does not support quantization")
        self.qint_quant = nn.ModuleList([torch.quantization.QuantStub(
                                         QConfig(weight=MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_tensor_symmetric), activation=MinMaxObserver.with_args(dtype=torch.qint8,qscheme=torch.per_tensor_symmetric))) for _ in range(5)])
        self.quint_quant = nn.ModuleList([torch.quantization.QuantStub(
                                         QConfig(weight=MinMaxObserver.with_args(dtype=torch.quint8), activation=MinMaxObserver.with_args(dtype=torch.quint8))) for _ in range(2)])
        self.dequant = torch.quantization.DeQuantStub()
        self.quant_prepare=True

    def init_parameters(self):
        self.prior_weight_mu.fill_(self.prior_mean)
        self.prior_weight_sigma.fill_(self.prior_variance)
        if self.prior_type == 'spike-and-slab':
            # sigmoid(2.5)≈0.924: 초기에 대부분 가중치를 active로 설정 후 최적화하면서 점진적으로 sparsify
            self.log_alpha_weight.data.normal_(mean=2.5, std=0.01)
        elif self.prior_type == 'horseshoe':
            # 성능 보존을 위해 τ는 1.0 근처에서 시작해 전역 shrinkage를 약하게 주고,
            # λ는 1.43 근처에서 시작해 weight importance ranking을 만든다.
            # 초기 median(λ·τ)=exp(l_loc+t_loc)≈1.43으로 normal prior보다 느슨하게 열어둔다.
            # λ posterior는 softplus(-0.43)≈0.50으로 적당히 넓혀 Half-Cauchy와의
            # 불필요한 KL을 줄이고, τ posterior는 softplus(-1.0)≈0.31로 넓게 둬
            # layer-wise 전역 scale이 학습 초기에 더 자유롭게 탐색되게 한다.
            self.l_loc_weight.data.normal_(mean=0.35, std=0.1)
            self.l_scale_weight.data.normal_(mean=-0.43, std=0.1)
            #! 변경전: t_loc raw=-0.35, median(tau)≈0.70
            #! 변경후: t_loc raw=0.0, median(tau)=1.00
            self.t_loc_weight.data.normal_(mean=0.0, std=0.1)
            #! 변경전: t_scale raw=-0.5, softplus≈0.47
            #! 변경후: t_scale raw=-1.0, softplus≈0.31
            self.t_scale_weight.data.normal_(mean=-1.0, std=0.1)

        self.mu_weight.data.normal_(mean=self.posterior_mu_init[0], std=0.1)
        self.rho_weight.data.normal_(mean=self.posterior_rho_init[0], std=0.1)
        if self.mu_bias is not None:
            if self.prior_type == 'spike-and-slab':
                # 동일 이유: 초기 active 비율 ~92%에서 시작
                self.log_alpha_bias.data.normal_(mean=2.5, std=0.01)
            elif self.prior_type == 'horseshoe':
                # bias도 같은 weak-horseshoe 초기화를 사용해 weight 경로와 KL 스케일을 맞춘다.
                self.l_loc_bias.data.normal_(mean=0.35, std=0.1)
                self.l_scale_bias.data.normal_(mean=-0.43, std=0.1)
                #! 변경전: t_loc raw=-0.35, median(tau)≈0.70
                #! 변경후: t_loc raw=0.0, median(tau)=1.00
                self.t_loc_bias.data.normal_(mean=0.0, std=0.1)
                #! 변경전: t_scale raw=-0.5, softplus≈0.47
                #! 변경후: t_scale raw=-1.0, softplus≈0.31
                self.t_scale_bias.data.normal_(mean=-1.0, std=0.1)
                
            self.prior_bias_mu.fill_(self.prior_mean)
            self.prior_bias_sigma.fill_(self.prior_variance)
            self.mu_bias.data.normal_(mean=self.posterior_mu_init[0], std=0.1)
            self.rho_bias.data.normal_(mean=self.posterior_rho_init[0],
                                       std=0.1)

    def kl_loss(self):
        sigma_weight = F.softplus(self.rho_weight)
        
        if self.prior_type == 'horseshoe':
            # 1) weights: horseshoe KL
            kl = self.kl_div_horseshoe(
                mu_q = self.mu_weight,
                sigma_q = sigma_weight,
                l_loc = self.l_loc_weight,
                l_scale = self.l_scale_weight,
                t_loc = self.t_loc_weight,
                t_scale = self.t_scale_weight,
                sigma_p = self.prior_weight_sigma
            )

            # 2) bias: **항상 Gaussian prior** (horseshoe 말고) (26.05.15: 왜 이렇게했을까? 학습 안정성 때문인가?)
            if self.mu_bias is not None:
                sigma_bias = F.softplus(self.rho_bias)
                '''kl += self.kl_div(
                    self.mu_bias,
                    sigma_bias,
                    self.prior_bias_mu,
                    self.prior_bias_sigma,
                    prior_type='normal'   # 여기 포인트
                )'''
                kl += self.kl_div_horseshoe(
                    mu_q=self.mu_bias,
                    sigma_q=sigma_bias,
                    l_loc=self.l_loc_bias,
                    l_scale=self.l_scale_bias,
                    t_loc=self.t_loc_bias,
                    t_scale=self.t_scale_bias,
                    sigma_p=self.prior_bias_sigma
                )
        elif self.prior_type == 'spike-and-slab':
            kl = self.kl_div_spike_and_slab(
                mu_q = self.mu_weight,
                sigma_q = sigma_weight,
                log_alpha = self.log_alpha_weight,
                mu_p = self.prior_weight_mu,
                sigma_p = self.prior_weight_sigma,
                pi_p = self.spike_and_slab_pi
            )
            if self.mu_bias is not None:
                sigma_bias = F.softplus(self.rho_bias)
                kl += self.kl_div_spike_and_slab(
                    mu_q = self.mu_bias,
                    sigma_q = sigma_bias,
                    log_alpha = self.log_alpha_bias,
                    mu_p = self.prior_bias_mu,
                    sigma_p = self.prior_bias_sigma,
                    pi_p = self.spike_and_slab_pi
                )
        else:
            kl = self.kl_div(
                self.mu_weight,
                sigma_weight,
                self.prior_weight_mu,
                self.prior_weight_sigma,
                prior_type=self.prior_type,
                posterior_type=self.posterior_type,
                L_q=self.L_weight)
            if self.mu_bias is not None:
                sigma_bias = F.softplus(self.rho_bias)
                kl += self.kl_div(self.mu_bias, sigma_bias,
                                self.prior_bias_mu, self.prior_bias_sigma,
                                prior_type=self.prior_type,
                                posterior_type=self.posterior_type,
                                L_q=self.L_bias)
        return kl

    def forward(self, input, return_kl=True):
        if self.dnn_to_bnn_flag:
            return_kl = False

        # 1. w = mu + D^(1/2) @ epsilon + L @ z
        sigma_weight = F.softplus(self.rho_weight)  # sqrt(diag(D))
        eps_weight = torch.randn_like(self.rho_weight)
        weight = self.mu_weight + sigma_weight * eps_weight  # q(w) 샘플
        if self.posterior_type == 'correlated_gaussian':
            weight = weight + self.sample_low_rank(self.L_weight, weight.shape)  # L @ z

        # spike-and-slab일 때만 mask z를 곱함
        if self.spike_and_slab_forward and self.prior_type == 'spike-and-slab':
            alpha = torch.sigmoid(self.log_alpha_weight)  # q(z=1)의 확률

            if self.training:
                # Binary Concrete (Louizos et al. 2017)
                u = torch.rand_like(alpha)
                eps_g = 1e-8
                # τ=0.5: middle ground between hard Bernoulli-like gates and
                # the train/eval scale mismatch observed with τ=1.0.
                tau = 0.5
                l = torch.log(u + eps_g) - torch.log(1 - u + eps_g)  # Logistic(0,1)
                z_tilde = torch.sigmoid((self.log_alpha_weight + l) / tau)

                weight = self.apply_spike_and_slab_gate(weight, z_tilde)
            else:
                # 평가 시에는 hard mask로 사용 (선택 사항)
                z_hard = (alpha > 0.5).float()
                weight = self.apply_spike_and_slab_gate(weight, z_hard)

        # 2. KL(weight)
        if return_kl:
            if self.prior_type == 'horseshoe':
                kl_weight = self.kl_div_horseshoe(
                    mu_q=self.mu_weight,
                    sigma_q=sigma_weight,
                    l_loc=self.l_loc_weight,
                    l_scale=self.l_scale_weight,
                    t_loc=self.t_loc_weight,
                    t_scale=self.t_scale_weight,
                    sigma_p = self.prior_weight_sigma
                )
            elif self.prior_type == 'spike-and-slab':
                kl_weight = self.kl_div_spike_and_slab(
                    mu_q=self.mu_weight,
                    sigma_q=sigma_weight,
                    log_alpha=self.log_alpha_weight,
                    mu_p=self.prior_weight_mu,
                    sigma_p=self.prior_weight_sigma,
                    pi_p=self.spike_and_slab_pi
                )
            else:
                kl_weight = self.kl_div(
                    self.mu_weight,
                    sigma_weight,
                    self.prior_weight_mu,
                    self.prior_weight_sigma,
                    prior_type=self.prior_type,
                    posterior_type=self.posterior_type,
                    L_q=self.L_weight,
                )

        # 3. Bias 샘플링 + (spike-and-slab이면) 마스킹
        bias = None
        if self.mu_bias is not None:
            sigma_bias = F.softplus(self.rho_bias)
            eps_bias = torch.randn_like(self.rho_bias)
            bias = self.mu_bias + sigma_bias * eps_bias
            if self.posterior_type == 'correlated_gaussian':
                bias = bias + self.sample_low_rank(self.L_bias, bias.shape)  # L_bias @ z_bias

            # forward에서는 그대로 사용 (spike-and-slab일 때만 마스크)
            if self.prior_type == 'spike-and-slab':
                alpha_b = torch.sigmoid(self.log_alpha_bias)

                if self.training:
                    eps_g = 1e-8
                    tau = 0.5  # weight와 동일한 temperature
                    u_b = torch.rand_like(alpha_b)
                    l_b = torch.log(u_b + eps_g) - torch.log(1 - u_b + eps_g)  # Logistic
                    z_tilde_b = torch.sigmoid((self.log_alpha_bias + l_b) / tau)

                    bias = z_tilde_b * bias
                else:
                    z_hard_b = (alpha_b > 0.5).float()
                    bias = z_hard_b * bias

            if return_kl:
                if self.prior_type == 'horseshoe':
                    # ❗여기서 더 이상 horseshoe KL 쓰지 말고, 항상 Gaussian KL만 사용 (26.05.15: 왜 이렇게했을까? 학습 안정성 때문인가?)
                    '''kl_bias = self.kl_div(
                        self.mu_bias,
                        sigma_bias,
                        self.prior_bias_mu,
                        self.prior_bias_sigma,
                        prior_type='normal'
                    )'''
                    
                    kl_bias = self.kl_div_horseshoe(
                        mu_q=self.mu_bias,
                        sigma_q=sigma_bias,
                        l_loc=self.l_loc_bias,
                        l_scale=self.l_scale_bias,
                        t_loc=self.t_loc_bias,
                        t_scale=self.t_scale_bias,
                        sigma_p=self.prior_bias_sigma
                    )
                elif self.prior_type == 'spike-and-slab':
                    kl_bias = self.kl_div_spike_and_slab(
                        mu_q=self.mu_bias,
                        sigma_q=sigma_bias,
                        log_alpha=self.log_alpha_bias,
                        mu_p=self.prior_bias_mu,
                        sigma_p=self.prior_bias_sigma,
                        pi_p=self.spike_and_slab_pi
                    )
                else:
                    kl_bias = self.kl_div(
                        self.mu_bias, sigma_bias,
                        self.prior_bias_mu, self.prior_bias_sigma,
                        prior_type=self.prior_type,
                        posterior_type=self.posterior_type,
                        L_q=self.L_bias,
                    )

        # 4. Linear 연산
        out = F.linear(input, weight, bias)

        # 5. Quantization 경로 유지
        if self.quant_prepare:
            input = self.quint_quant[0](input)  # input
            out = self.quint_quant[1](out)      # output

            sigma_weight = self.qint_quant[0](sigma_weight)  # weight
            mu_weight = self.qint_quant[1](self.mu_weight)   # weight
            eps_weight = self.qint_quant[2](eps_weight)      # random variable
            tmp_result = self.qint_quant[3](tmp_result)      # multiply activation
            weight = self.qint_quant[4](weight)              # add activation

        # 6. KL 반환
        if return_kl:
            if self.mu_bias is not None:
                kl = kl_weight + kl_bias
            else:
                kl = kl_weight
            return out, kl

        return out
