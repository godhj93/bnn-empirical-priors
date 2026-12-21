import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from bayesian_torch.layers import Conv2dReparameterization, LinearReparameterization

from model import build_prior_model, get_conv_layers, get_linear_layers, get_model, initialize_bnn_prior
from utils import load_config, save_config
from prior import (
    _derive_mc_ggn_score,
    compute_eb_prior,
    empirical_bayes_precision,
    compute_weight_sensitivities,
    compute_sensitivity_prior,
    normalize_score_cache,
)


class PaperPriorTest(unittest.TestCase):
    def test_second_order_score_takes_absolute_value_after_summing(self):
        weight = torch.tensor([2., -2., 2.])
        gradient = torch.tensor([3., 3., 1.])
        diagonal = torch.tensor([1., 1., 1.])
        combined = _derive_mc_ggn_score('MC_GGN_abs', weight, gradient, diagonal)
        first = _derive_mc_ggn_score('MC_GGN_abs_1st', weight, gradient)
        torch.testing.assert_close(combined, torch.tensor([4., 8., 0.]))
        torch.testing.assert_close(first, torch.tensor([6., 6., 2.]))

    def test_magnitude_uses_only_dense_weights(self):
        model = nn.Sequential(nn.Conv2d(1, 2, 1), nn.Linear(2, 1))
        scores, _, index, info = compute_weight_sensitivities(model, None, 'cpu', 'ABS_W')
        expected = torch.cat([layer.weight.flatten() for layer in model]).abs()
        torch.testing.assert_close(scores, expected)
        self.assertEqual([(i['start'], i['end']) for i in index], [(0, 2), (2, 4)])
        self.assertEqual(info['num_samples'], 0)

    def test_prior_initialization_preserves_posterior(self):
        dnn = nn.Sequential(nn.Conv2d(1, 2, 1), nn.Linear(2, 1))
        bnn = nn.Sequential(Conv2dReparameterization(1, 2, 1, prior_type='normal'), LinearReparameterization(2, 1, prior_type='normal'))
        with torch.no_grad():
            dnn[1].weight[0, 0] = 0
        scales = {name: torch.full_like(layer.weight, 0.25) for name, layer in dnn.named_children()}
        initial = [param.detach().clone() for param in bnn.parameters()]
        initialize_bnn_prior(dnn, bnn, SimpleNamespace(prior_type='normal'), scales)
        for idx, layer in enumerate(bnn):
            torch.testing.assert_close(layer.prior_weight_mu, dnn[idx].weight)
            torch.testing.assert_close(layer.prior_weight_sigma, scales[str(idx)])
        for before, after in zip(initial, bnn.parameters(), strict=True):
            torch.testing.assert_close(after, before, rtol=0, atol=0)

        for init in ('moped', 'moped-star'):
            args = SimpleNamespace(prior_type='normal', posterior_init=init)
            initialize_bnn_prior(dnn, bnn, args, scales)
            for idx, suffix in enumerate(('kernel', 'weight')):
                layer, weight = bnn[idx], dnn[idx].weight
                torch.testing.assert_close(layer.prior_weight_mu, weight)
                torch.testing.assert_close(layer.prior_weight_sigma, scales[str(idx)])
                torch.testing.assert_close(getattr(layer, 'mu_' + suffix), weight)
                rho = getattr(layer, 'rho_' + suffix)
                if init == 'moped':
                    torch.testing.assert_close(rho, torch.full_like(weight, -3.))
                else:
                    torch.testing.assert_close(nn.functional.softplus(rho), (0.1 * weight.abs()).clamp_min(1e-8),
                                               atol=1e-12, rtol=1e-5)

    def test_correlated_prior_keeps_mean_field_posterior(self):
        args = SimpleNamespace(type='dnn', model='resnet20', data='cifar10', prior_type='correlated', sigma0=1.)
        logger = logging.getLogger()
        dnn = get_model(args, logger)
        args.type = 'uni'
        bnn = build_prior_model(dnn, args, 'cpu', logger)
        initialize_bnn_prior(dnn, bnn, args, None)
        self.assertEqual(args.prior_type, 'correlated')
        for layer in get_conv_layers(bnn) + get_linear_layers(bnn):
            self.assertEqual(layer.posterior_type, 'mean_field')
        for layer in get_conv_layers(bnn):
            self.assertTrue(torch.isfinite(layer._prior_cholesky).all())
            self.assertTrue((layer._prior_cholesky.diagonal() > 0).all())

    def test_prior_settings_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(method='ours', score='second-order', posterior_init='moped-star',
                                   precision_mapping='eq10', prior_N=45000, prior_eta=0.1)
            save_config(args, root)
            self.assertEqual(load_config(Path(root) / 'config.txt'), vars(args))

    def test_mc_ggn_matches_cached_second_order_and_gradient_only(self):
        model = nn.Sequential(nn.Linear(2, 2))
        data = torch.utils.data.TensorDataset(torch.eye(2), torch.tensor([1, 0]))
        loader = torch.utils.data.DataLoader(data, batch_size=2)
        raw, stats, _, _ = compute_weight_sensitivities(model, loader, 'cpu')
        first, _, _, _ = compute_weight_sensitivities(model, loader, 'cpu', 'MC_GGN_abs_1st')
        self.assertTrue(torch.isfinite(raw).all())
        torch.testing.assert_close(raw.abs(), _derive_mc_ggn_score('MC_GGN_abs', **stats))
        torch.testing.assert_close(first, _derive_mc_ggn_score('MC_GGN_abs_1st', **stats))

    def test_raw_cache_keys(self):
        old = {'legacy_scores': torch.ones(2), 'legacy_index': ['layer']}
        normalized = normalize_score_cache(old)
        self.assertIs(normalized['scores'], old['legacy_scores'])
        self.assertEqual(normalized['score_index'], old['legacy_index'])

    def test_prior_scores_with_fresh_and_shared_caches(self):
        model = nn.Sequential(nn.Linear(2, 2))
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.eye(2), torch.arange(2)), batch_size=2)
        with tempfile.TemporaryDirectory() as root:
            weight = Path(root) / 'dnn.pth'
            torch.save(model.state_dict(), weight)

            def prior(score, cache=None, batches=loader):
                args = SimpleNamespace(weight=weight, score=score, score_cache_path=cache, prior_eta=.1, prior_N=2,
                                       ggn_mc_samples=3, ggn_seed=0, order='proposed')
                std = compute_sensitivity_prior(args, model, batches, 'cpu', logging.getLogger())
                return args.sensitivity_cache_file, std['0']

            loader.generator = torch.Generator().manual_seed(42)
            generator_state = loader.generator.get_state()
            before = torch.get_rng_state()
            shared, second_order = prior('second-order')
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertTrue(torch.equal(generator_state, loader.generator.get_state()))
            torch.testing.assert_close(prior('second-order', shared, None)[1], second_order)
            first_cache, first = prior('first-order')
            self.assertNotEqual(first_cache, shared)
            torch.testing.assert_close(prior('first-order', shared, None)[1], first)
            torch.testing.assert_close(prior('first-order', batches=None)[1], first)
            _, magnitude = prior('abs-weight')
            torch.testing.assert_close(prior('abs-weight', batches=None)[1], magnitude)

    def test_cache_checks_dataset_size_with_drop_last(self):
        model = nn.Sequential(nn.Linear(2, 2))
        data = torch.utils.data.TensorDataset(torch.randn(3, 2), torch.tensor([0, 1, 0]))
        loader = torch.utils.data.DataLoader(data, batch_size=2, drop_last=True)
        with tempfile.TemporaryDirectory() as root:
            weight = Path(root) / 'dnn.pth'
            torch.save(model.state_dict(), weight)
            args = SimpleNamespace(weight=weight, score='second-order', score_cache_path=None, prior_eta=.1,
                                   prior_N=3, ggn_mc_samples=3, ggn_seed=0, order='proposed')
            fresh = compute_sensitivity_prior(args, model, loader, 'cpu', logging.getLogger())
            cached = compute_sensitivity_prior(args, model, None, 'cpu', logging.getLogger())
            torch.testing.assert_close(fresh, cached, rtol=0, atol=0)
            args.prior_N = 2
            with self.assertRaisesRegex(ValueError, 'dataset size'):
                compute_sensitivity_prior(args, model, None, 'cpu', logging.getLogger())

    def test_scoring_restores_training_mode_on_error(self):
        model = nn.Sequential(nn.Linear(2, 2))
        data = torch.utils.data.TensorDataset(torch.eye(2), torch.tensor([0, 2]))
        with self.assertRaises(IndexError):
            compute_weight_sensitivities(model, torch.utils.data.DataLoader(data), 'cpu')
        self.assertTrue(model.training)

    def test_eb_precision_bounds_and_interior_optimum(self):
        # For g=2 and h=2 the stationary precision is h² / (g² - h) = 2.
        g = torch.tensor([2., 0., 8., 0.])
        h = torch.tensor([2., 2., 2., 0.])
        diagonal = empirical_bayes_precision('eb-diagonal', g, h, 20.)
        torch.testing.assert_close(diagonal, torch.tensor([2., 20., 1., 20.], dtype=torch.double))
        shared = empirical_bayes_precision('eb-global', g[:1], h[:1], 20.)
        self.assertAlmostEqual(shared.item(), 2., places=5)

    def test_eb_uses_shared_ggn_and_resumes_from_saved_scales(self):
        model = nn.Sequential(nn.Linear(2, 2))
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.eye(2), torch.arange(2)), batch_size=2)
        with tempfile.TemporaryDirectory() as root:
            weight = Path(root) / 'dnn.pth'
            torch.save(model.state_dict(), weight)
            args = SimpleNamespace(weight=weight, score='second-order', score_cache_path=None, prior_eta=.1,
                                   prior_N=2, ggn_mc_samples=3, ggn_seed=0, order='proposed', log_path=root)
            compute_sensitivity_prior(args, model, loader, 'cpu', logging.getLogger())
            for method in ('eb-global', 'eb-diagonal'):
                args.method, args.resume = method, None
                args.score_cache_path = args.sensitivity_cache_file
                scales = compute_eb_prior(args, model)
                self.assertEqual(scales['0'].shape, model[0].weight.shape)
                args.resume, args.score_cache_path = 'auto', None
                restored = compute_eb_prior(args, model)
                torch.testing.assert_close(restored, scales, rtol=0, atol=0)
            args.resume, args.score_cache_path, args.ggn_seed = None, args.sensitivity_cache_file, 1
            with self.assertRaisesRegex(ValueError, 'seed mismatch'):
                compute_eb_prior(args, model)

    def test_correlated_prior_matches_dense_kl(self):
        layer = Conv2dReparameterization(2, 2, 2, bias=False, prior_type='normal').double()
        layer.configure_correlated_prior()
        points = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.double)
        cov = torch.block_diag(*[torch.exp(-torch.cdist(points, points)) / 2] * 2)
        gaussian = torch.distributions.MultivariateNormal
        prior = gaussian(layer.prior_weight_mu.flatten(1), covariance_matrix=cov)
        scales = nn.functional.softplus(layer.rho_kernel.flatten(1))
        posterior = gaussian(layer.mu_kernel.flatten(1), scale_tril=torch.diag_embed(scales))
        reference = torch.distributions.kl_divergence(posterior, prior).sum()
        torch.testing.assert_close(layer.kl_loss(), reference)
        _, kl = layer(torch.ones(1, 2, 3, 3, dtype=torch.double))
        torch.testing.assert_close(kl, reference)

    def test_spike_gate_preserves_the_pretrained_weight(self):
        layer = LinearReparameterization(2, 1, bias=False, prior_type='spike-and-slab')
        layer.eval()
        with torch.no_grad():
            layer.log_alpha_weight.fill_(-2.5)
            layer.prior_weight_mu.fill_(3)
        x = torch.ones(1, 2)
        torch.testing.assert_close(layer(x)[0], torch.zeros(1, 1))
        layer.wstar_shrinkage_prior = True
        torch.testing.assert_close(layer(x)[0], torch.full((1, 1), 6.))

    def test_horseshoe_anchors_and_fixed_point_update(self):
        from bayesian_torch.models.structured_horseshoe import (
            StructuredHorseshoeConfig, convert_to_structured_horseshoe,
        )
        model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
        anchor = model[0].weight.detach().clone()
        bnn = convert_to_structured_horseshoe(model, StructuredHorseshoeConfig(anchor_weights=True))
        layer = next(bnn.hidden_layers())
        torch.testing.assert_close(layer.wstar_weight, anchor)
        updates = layer.fixed_point_updates.item()
        output, kl = bnn(torch.randn(2, 3))
        (output.sum() + kl).backward()
        bnn.fixed_point_update()
        self.assertEqual(layer.fixed_point_updates.item(), updates + 1)
        torch.testing.assert_close(layer.wstar_weight, anchor)
