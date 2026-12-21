import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import test as evaluation
from prior import sensitivity_prior_std
from data import get_dataset, get_ood_loaders
from model import PriorPredictor, get_model


class MainPaperTests(unittest.TestCase):
    def test_fpr95_uses_id_threshold_and_strict_acceptance(self):
        clean = torch.arange(20).float()
        shifted = torch.tensor([0., 17., 18., 19., 22.])
        self.assertEqual(evaluation.compute_fpr95(clean, shifted), 2 / 5)
        self.assertEqual(evaluation.compute_auroc(clean, clean + 20), 1.0)

    def test_split_is_independent_of_training_seed_and_validation_uses_test_transform(self):
        class Images:
            def __init__(self, root, train, transform, download):
                self.transform = transform

            def __len__(self):
                return 20

        args = SimpleNamespace(data='cifar10', model='vit-small', seed=0, bs=4, num_workers=0)
        with patch('data.datasets.CIFAR10', Images):
            train, val, test = get_dataset(args, logging.getLogger())
            args.seed = 1
            other, _, _ = get_dataset(args, logging.getLogger())
        self.assertEqual(train.dataset.indices, other.dataset.indices)
        self.assertEqual(len(val.dataset), 2)
        self.assertEqual(sorted(train.dataset.indices + val.dataset.indices), list(range(20)))
        self.assertIs(val.dataset.dataset.transform, test.dataset.transform)
        self.assertIsNot(train.dataset.dataset.transform, test.dataset.transform)

    def test_model_rejects_incompatible_resolution(self):
        for name, dataset in [('deit-tiny', 'cifar10'), ('vit-small', 'imagenet100')]:
            args = SimpleNamespace(type='dnn', model=name, data=dataset)
            with self.assertRaisesRegex(ValueError, 'inputs'):
                get_model(args, logging.getLogger())

    def test_ood_transform_depends_on_id_and_supports_nested_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'Textures/images/stripes'
            root.mkdir(parents=True)
            Image.new('RGB', (50, 80), (255, 0, 0)).save(root / 'sample.gif')
            for data, size, mean, std in [('cifar10', 32, 0.4914, 0.2023), ('imagenet1k', 224, 0.485, 0.229)]:
                args = SimpleNamespace(data=data, ood=['textures'], ood_root=tmp, num_workers=0, bs=1)
                loader = get_ood_loaders(args, logging.getLogger())['textures']
                images, _ = next(iter(loader))
                self.assertEqual(images.shape, (1, 3, size, size))
                self.assertAlmostEqual(images[0, 0, 0, 0].item(), (1 - mean) / std, places=5)

    def test_ood_loaders_share_transform_and_preserve_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(data='cifar10', ood=None, ood_root=tmp, num_workers=0, bs=1)
            self.assertEqual(get_ood_loaders(args, logging.getLogger()), {})
            for folder in ('Places/images', 'Textures/images'):
                root = Path(tmp) / folder
                root.mkdir(parents=True)
                Image.new('RGB', (32, 32)).save(root / 'sample.png')
            args.ood = ['places', 'textures']
            before = vars(args).copy()
            loaders = get_ood_loaders(args, logging.getLogger())
            self.assertEqual(vars(args), before)
            self.assertEqual(list(loaders), ['places', 'textures'])
            self.assertIs(loaders['places'].dataset.transform, loaders['textures'].dataset.transform)

    def test_decomposition_reuses_draws_and_weights_examples(self):
        class OppositeDraws(nn.Module):
            calls = 0

            def forward(self, x):
                self.calls += 1
                return x if self.calls % 2 else -x

        x = torch.tensor([[2., 0.], [0., 3.], [1., 0.]])
        y = torch.tensor([0, 1, 0])
        posterior = OppositeDraws()
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        result = evaluation.evaluate_loader(posterior, loader, device=torch.device('cpu'),
                                            mc_runs=2, description='Table 3', collect_classification=True,
                                            mean_model=nn.Identity())
        self.assertEqual(posterior.calls, 4)
        ce = nn.functional.cross_entropy
        values = result.decomposition
        self.assertAlmostEqual(values['l_mu'], ce(x, y).item(), places=6)
        self.assertAlmostEqual(values['l_samples'], ((ce(x, y) + ce(-x, y)) / 2).item(), places=6)
        self.assertAlmostEqual(values['l_bma'], torch.log(torch.tensor(2.)).item(), places=6)
        self.assertAlmostEqual(values['delta_bma'], values['l_mu'] - values['l_bma'])

    def test_prior_sampling_and_calibration_preserve_parameters_and_rng(self):
        dnn = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        params = [p.detach().clone() for p in dnn.parameters()]
        model = PriorPredictor(dnn, {'0': torch.ones(2, 2)}).eval()
        x = torch.ones(4, 2)
        self.assertFalse(torch.equal(model(x), model(x)))
        torch.testing.assert_close(model(x * 0), model(x * 0))
        loader = DataLoader(TensorDataset(x, torch.zeros(4)), batch_size=2, generator=torch.Generator())
        state = torch.get_rng_state()
        gen_state = loader.generator.get_state()
        args = SimpleNamespace(seed=42, data='cifar10', amp_dtype='off', bn_calibration_batches=2)
        info = evaluation.calibrate_batchnorm(args, model, loader, torch.device('cpu'))
        self.assertEqual(info['num_samples'], 4)
        self.assertEqual(dnn[1].num_batches_tracked.item(), 2)
        self.assertFalse(dnn[1].training)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(torch.equal(loader.generator.get_state(), gen_state))
        for old, new in zip(params, dnn.parameters(), strict=True):
            torch.testing.assert_close(old, new)

    def test_prior_only_skips_calibration_without_batchnorm(self):
        model = PriorPredictor(nn.Sequential(nn.Linear(2, 2)), {'0': torch.ones(2, 2)})
        args = SimpleNamespace(seed=42, data='cifar10', bn_calibration_batches=100)
        info = evaluation.calibrate_batchnorm(args, model, None, torch.device('cpu'))
        self.assertEqual(info['status'], 'skipped_no_batchnorm')
        self.assertEqual(info['num_samples'], 0)

    def test_default_precision_matches_eq10_with_ties(self):
        scores = torch.tensor([0., 0., 1., 2.])
        layers = [dict(module_name='a', start=0, end=4, shape=(4,))]
        std, u, z = sensitivity_prior_std(scores, layers, .1, 4)
        torch.testing.assert_close(std['a'], (u + (1 - u) * 40).rsqrt().float())
        self.assertEqual(std['a'][0], std['a'][1])
        opposite, _, _ = sensitivity_prior_std(scores, layers, .1, 4, ordering_mode='opposite')
        torch.testing.assert_close(opposite['a'], ((1 - u) + u * 40).rsqrt().float())
        torch.testing.assert_close(z, 1 - u)
        self.assertEqual(std['a'][-1].item(), 1.)

    def test_evaluation_requires_paper_orders_and_eq10(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / 'config.txt'

            def load(order, mapping):
                config.write_text(f'type: uni\nmethod: ours\nscore: second-order\norder: {order}\nweight: {config}\n{mapping}\n')
                return evaluation.load_evaluation_config(root)

            for order in ('proposed', 'shuffle'):
                self.assertEqual(load(order, 'precision_mapping: eq10').order, order)
                with self.assertRaisesRegex(ValueError, 'Eq. 10'):
                    load(order, '')
            self.assertEqual(load('opposite', '').order, 'opposite')
            with self.assertRaisesRegex(ValueError, 'order'):
                load('global_reverse', '')
