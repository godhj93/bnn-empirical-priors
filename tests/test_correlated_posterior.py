import io
import unittest

import torch
import torch.nn.functional as F
from torch.distributions import MultivariateNormal, kl_divergence

from bayesian_torch.layers import (
    BaseVariationalLayer_,
    Conv2dReparameterization,
    LinearReparameterization,
)
from bayesian_torch.models.dnn_to_bnn import (
    configure_model_posterior,
    dnn_to_bnn,
    get_kl_loss,
)


def _dense_kl(mu, sigma, L, prior_mu, prior_sigma):
    prior_mu = torch.broadcast_to(torch.as_tensor(prior_mu).to(mu), mu.shape)
    prior_sigma = torch.broadcast_to(torch.as_tensor(prior_sigma).to(mu), mu.shape)
    D = torch.diag(sigma.flatten()**2)
    q = MultivariateNormal(mu.flatten(), D + L @ L.T)
    p = MultivariateNormal(prior_mu.flatten(), torch.diag(prior_sigma.flatten().square()))
    return kl_divergence(q, p)


class CorrelatedPosteriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(7)

    def test_kl_and_gradients_match_dense_gaussian_with_diagonal_prior(self):
        mu = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        sigma = (0.2 + torch.rand_like(mu)).requires_grad_()
        L = (0.3 * torch.randn(6, 2, dtype=mu.dtype)).requires_grad_()
        prior_mu = torch.tensor([[0.3], [-0.4]], dtype=mu.dtype)
        prior_sigma = torch.tensor([[0.4, 0.8, 1.2]], dtype=mu.dtype)
        actual = BaseVariationalLayer_().kl_div(
            mu, sigma, prior_mu, prior_sigma,
            posterior_type='correlated_gaussian', L_q=L)
        expected = _dense_kl(mu, sigma, L, prior_mu, prior_sigma)
        torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)
        actual_grads = torch.autograd.grad(actual, (mu, sigma, L), retain_graph=True)
        expected_grads = torch.autograd.grad(expected, (mu, sigma, L))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-10, atol=1e-10)

    def test_scalar_prior_and_zero_L_limit(self):
        base = BaseVariationalLayer_()
        mu = torch.randn(6, dtype=torch.float64)
        sigma = 0.2 + torch.rand_like(mu)
        # Use double prior tensors in both paths to avoid the legacy scalar
        # conversion rounding its constants to FP32.
        prior_mu, prior_sigma = mu.new_tensor(0.2), mu.new_tensor(0.7)
        expected = base.kl_div(mu, sigma, prior_mu, prior_sigma)
        for rank in (0, 3):
            L = mu.new_zeros(6, rank)
            actual = base.kl_div_correlated_gaussian(mu, sigma, L, 0.2, 0.7)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)

    def test_linear_and_grouped_conv_forward_kl_and_optimizer_step(self):
        cases = [
            (LinearReparameterization, (4, 3), {}, torch.randn(2, 4), (2, 3)),
            (Conv2dReparameterization, (4, 6, (2, 3)),
             dict(groups=2, padding=1, stride=2, dilation=(1, 2)),
             torch.randn(2, 4, 8, 9), (2, 6, 5, 4)),
        ]
        for layer_class, dims, kwargs, inputs, shape in cases:
            for bias in (False, True):
                with self.subTest(layer=layer_class.__name__, bias=bias):
                    layer = layer_class(
                        *dims, **kwargs, bias=bias, prior_type='normal',
                        posterior_type='correlated_gaussian', posterior_rank=2)
                    mu = layer.mu_weight if hasattr(layer, 'mu_weight') else layer.mu_kernel
                    rho = layer.rho_weight if hasattr(layer, 'rho_weight') else layer.rho_kernel
                    with torch.no_grad():
                        layer.prior_weight_mu.copy_(torch.randn_like(mu) * 0.2)
                        layer.prior_weight_sigma.copy_(0.3 + torch.rand_like(mu))
                    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)
                    output, kl = layer(inputs)
                    self.assertEqual(tuple(output.shape), shape)
                    expected = _dense_kl(mu, F.softplus(rho), layer.L_weight,
                                         layer.prior_weight_mu, layer.prior_weight_sigma)
                    if bias:
                        expected = expected + _dense_kl(
                            layer.mu_bias, F.softplus(layer.rho_bias), layer.L_bias,
                            layer.prior_bias_mu, layer.prior_bias_sigma)
                    else:
                        self.assertIsNone(layer.L_bias)
                    torch.testing.assert_close(kl, expected)
                    torch.testing.assert_close(kl, layer.kl_loss())
                    before = layer.L_weight.detach().clone()
                    (output.square().mean() + kl * 0.01).backward()
                    for name, parameter in layer.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        if name.startswith('L_'):
                            self.assertGreater(parameter.grad.abs().sum().item(), 0)
                    optimizer.step()
                    self.assertFalse(torch.equal(before, layer.L_weight))
                    layer.dnn_to_bnn_flag = True
                    self.assertIsInstance(layer(inputs), torch.Tensor)

    def test_forward_samples_have_the_requested_off_diagonal_covariance(self):
        for layer, inputs in [
            (LinearReparameterization(1, 2, prior_type='normal', bias=False),
             torch.ones(1, 1)),
            (Conv2dReparameterization(1, 2, 1, prior_type='normal', bias=False),
             torch.ones(1, 1, 1, 1)),
        ]:
            with self.subTest(layer=type(layer).__name__), torch.no_grad():
                layer.set_posterior('correlated_gaussian', 1)
                mu = layer.mu_weight if hasattr(layer, 'mu_weight') else layer.mu_kernel
                rho = layer.rho_weight if hasattr(layer, 'rho_weight') else layer.rho_kernel
                mu.zero_()
                rho.fill_(torch.log(torch.expm1(torch.tensor(0.2))).item())
                layer.L_weight.copy_(torch.tensor([[0.4], [0.7]]))
                layer.eval()
                samples = torch.stack([
                    layer(inputs, return_kl=False).flatten() for _ in range(6000)])
                expected = torch.tensor([[0.20, 0.28], [0.28, 0.53]])
                torch.testing.assert_close(torch.cov(samples.T), expected, rtol=0, atol=0.025)
                torch.testing.assert_close(samples.mean(0), torch.zeros(2), rtol=0, atol=0.03)

    def test_rank_zero_matches_mean_field_samples_and_kl(self):
        for layer_class, dims, inputs in [
            (LinearReparameterization, (4, 3), torch.randn(2, 4)),
            (Conv2dReparameterization, (2, 3, 1), torch.randn(2, 2, 4, 4)),
        ]:
            with self.subTest(layer=layer_class.__name__):
                diagonal = layer_class(*dims, prior_type='normal')
                correlated = layer_class(*dims, prior_type='normal',
                                         posterior_type='correlated_gaussian', posterior_rank=0)
                correlated.load_state_dict(diagonal.state_dict(), strict=False)
                torch.manual_seed(42)
                expected, expected_kl = diagonal(inputs)
                torch.manual_seed(42)
                actual, actual_kl = correlated(inputs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual_kl, expected_kl)
                self.assertFalse(any(key.startswith('L_') for key in diagonal.state_dict()))

    def test_conversion_and_checkpoint_round_trip_preserve_L(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1), torch.nn.Flatten(),
                                    torch.nn.Linear(8, 3))
        params = dict(prior_mu=0, prior_sigma=1, prior_type='normal',
                      posterior_mu_init=0, posterior_rho_init=-3,
                      type='Reparameterization', moped_enable=True, moped_delta=0.1,
                      posterior_type='correlated_gaussian', posterior_rank=3)
        original_weight = model[2].weight.detach().clone()
        dnn_to_bnn(model, params)
        torch.testing.assert_close(model[2].mu_weight, original_weight)
        self.assertEqual(tuple(model[0].L_weight.shape), (2, 3))
        self.assertEqual(tuple(model[2].L_weight.shape), (24, 3))
        configure_model_posterior(model, 'correlated_gaussian', 3)
        L = model[2].L_weight
        configure_model_posterior(model, 'correlated_gaussian', 3)
        self.assertIs(model[2].L_weight, L)
        saved = io.BytesIO()
        torch.save(model.state_dict(), saved)
        saved.seek(0)
        loaded = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1), torch.nn.Flatten(),
                                     torch.nn.Linear(8, 3))
        dnn_to_bnn(loaded, params)
        loaded.load_state_dict(torch.load(saved, weights_only=True), strict=True)
        inputs = torch.randn(2, 1, 2, 2)
        torch.manual_seed(23)
        expected = model(inputs)
        torch.manual_seed(23)
        torch.testing.assert_close(loaded(inputs), expected, rtol=0, atol=0)
        torch.testing.assert_close(get_kl_loss(loaded), get_kl_loss(model))

    def test_old_checkpoint_names_load_into_L_weight_and_L_bias(self):
        model = torch.nn.Sequential(
            Conv2dReparameterization(1, 2, 1, prior_type='normal',
                                    posterior_type='correlated_gaussian', posterior_rank=2),
            torch.nn.Flatten(),
            LinearReparameterization(8, 3, prior_type='normal',
                                     posterior_type='correlated_gaussian', posterior_rank=2),
        )
        expected = {name: value.clone() for name, value in model.state_dict().items()}
        old_state_dict = {
            name.replace('L_weight', 'cov_factor_weight').replace('L_bias', 'cov_factor_bias'): value
            for name, value in expected.items()
        }
        with torch.no_grad():
            model[0].L_weight.zero_()
            model[0].L_bias.zero_()
            model[2].L_weight.zero_()
            model[2].L_bias.zero_()
        model.load_state_dict(old_state_dict, strict=True)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

    def test_invalid_options_are_rejected(self):
        for rank in (-1, 1.5, True):
            with self.assertRaisesRegex(ValueError, 'posterior_rank'):
                LinearReparameterization(2, 2, prior_type='normal',
                                         posterior_type='correlated_gaussian', posterior_rank=rank)
        for prior in ('laplace', 'student-t', 'spike-and-slab', 'horseshoe'):
            with self.assertRaisesRegex(ValueError, "requires prior_type='normal'"):
                LinearReparameterization(2, 2, prior_type=prior,
                                         posterior_type='correlated_gaussian')

    def test_kl_is_fp32_under_cpu_and_cuda_autocast(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available()
                            and torch.cuda.is_bf16_supported() else [])
        for device in devices:
            for layer, inputs in [
                (LinearReparameterization(4, 3, prior_type='normal',
                                          posterior_type='correlated_gaussian'),
                 torch.randn(2, 4, device=device)),
                (Conv2dReparameterization(2, 3, 1, prior_type='normal',
                                          posterior_type='correlated_gaussian'),
                 torch.randn(2, 2, 4, 4, device=device)),
            ]:
                with self.subTest(device=device, layer=type(layer).__name__):
                    layer.to(device)
                    expected_kl = layer.kl_loss()
                    with torch.autocast(device_type=device, dtype=torch.bfloat16):
                        output, kl = layer(inputs)
                    self.assertEqual(output.dtype, torch.bfloat16)
                    self.assertEqual(kl.dtype, torch.float32)
                    torch.testing.assert_close(kl, expected_kl)
                    (output.float().square().mean() + kl * 0.01).backward()
                    self.assertTrue(torch.isfinite(layer.L_weight.grad).all())

if __name__ == '__main__':
    unittest.main()
