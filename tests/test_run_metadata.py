import argparse
import json
import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

import test as evaluation
from utils import load_config, save_config, training_rng_state


class TinyBNN(torch.nn.Module):
    def forward(self, x):
        return x, x.new_tensor(4.0)


class RunMetadataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.args = argparse.Namespace(
            type='uni', model='resnet20', data='cifar10', ood=['tinyimagenet'],
            seed=42, bs=2, weight=str(self.root / 'source.pth'), log_path=str(self.root),
            prior_N=4, prior_eta=0.1, mc_runs=1, optimizer='sgd', scheduler=object(),
            dnn_acc=0.5, dnn_loss=1.0, prior_std_mean=0.5, fisher_num_samples=4,
        )
        save_config(self.args, self.root)

    def test_new_options_round_trip_without_runtime_state(self):
        args = argparse.Namespace(new_option=['a', 'b'], flag=False, resume='auto', run_dir='temp',
                                  scheduler=object(), log_path='temp', eval_mc_runs=30)
        save_config(args, self.root)
        self.assertEqual(load_config(self.root / 'config.txt'), {'new_option': ['a', 'b'], 'flag': False})

    def test_evaluation_keeps_training_metadata(self):
        config = (self.root / 'config.txt').read_text()
        for key in ('scheduler', 'dnn_acc', 'dnn_loss', 'prior_std_mean', 'fisher_num_samples', 'eval_mc_runs'):
            self.assertNotIn(key, config)
        self.assertIn('prior_N: 4', config)
        self.assertIn('prior_eta: 0.1', config)
        args = evaluation.load_evaluation_config(self.root / 'other.pth')
        args.eval_mc_runs, args.bs = 2, 4
        loader = DataLoader(TensorDataset(torch.eye(2), torch.arange(2)), batch_size=2)
        model = TinyBNN()
        with patch.object(model, 'forward', wraps=model.forward) as forward:
            evaluation.evaluate(model, loader, {'tinyimagenet': loader}, torch.device('cpu'), args,
                                logging.getLogger(__name__), dnn_metrics=(0.5, 1.0))
        self.assertEqual(forward.call_count, 2 * args.eval_mc_runs)
        result = json.loads((self.root / 'result.json').read_text())
        self.assertEqual(set(result), {'info', 'id_performance', 'ood_performance'})
        info = result['info']
        self.assertEqual(info['weight'], self.args.weight)
        self.assertEqual(info['best_model_path'], str(self.root / 'other.pth'))
        self.assertEqual((info['mc_runs'], info['eval_mc_runs']), (1, 2))
        self.assertEqual((info['bs'], info['eval_bs']), (2, 4))
        self.assertEqual(info['dnn_acc'], 0.5)
        self.assertEqual(set(result['id_performance']), {'accuracy', 'nll', 'ece'})
        detection = result['ood_performance']['tinyimagenet']
        self.assertEqual(set(detection), {'auroc_entropy', 'fpr95_entropy'})
        self.assertEqual(info['ood_average'], detection)
        self.assertEqual(args.data, 'cifar10')
        self.assertEqual((self.root / 'config.txt').read_text(), config)

    def test_checkpoint_selection_ignores_existing_result(self):
        (self.root / 'result.json').write_text('invalid')
        for kind in ('dnn', 'uni'):
            self.args.type = kind
            save_config(self.args, self.root)
            args = evaluation.load_evaluation_config(self.root)
            self.assertEqual(Path(args.best_model_path), self.root / 'best_nll_model.pth')
            self.assertEqual(args.eval_mc_runs, 1 if kind == 'dnn' else 30)
            self.assertEqual(args.mc_runs, 1)
            self.assertFalse(hasattr(args, 'dnn_acc'))

    def test_evaluate_latest_or_explicit_checkpoint_without_training(self):
        latest = self.root / 'checkpoint_latest.pt'
        weights = self.root / 'last_model.pth'
        torch.save({'model_state_dict': {'weight': torch.ones(2)}, 'rng_state': training_rng_state(None)}, latest)
        torch.save({'weight': torch.zeros(2)}, weights)
        for path, value in [(latest, 1), (weights, 0)]:
            args = evaluation.load_evaluation_config(path)
            self.assertEqual(args.ood, ['tinyimagenet'])
            self.assertEqual(args.eval_mc_runs, 30)
            self.assertEqual(args.pretrained_weight, self.args.weight)
            state = evaluation.load_model_weights(args.best_model_path)
            torch.testing.assert_close(state['weight'], torch.full((2,), float(value)))

    def test_posterior_evaluation_does_not_require_training_artifacts(self):
        self.args.prior_type = 'normal'
        self.args.method, self.args.order = 'ours', 'proposed'
        self.args.score, self.args.precision_mapping = 'second-order', 'eq10'
        self.args.sensitivity_cache_file = str(self.root / 'missing.pt')
        save_config(self.args, self.root)
        torch.save({}, self.root / 'best_nll_model.pth')
        args = evaluation.load_evaluation_config(self.root / 'config.txt')
        self.assertTrue(args.decompose)
        model = evaluation.build_evaluation_model(args, torch.device('cpu'), logging.getLogger())
        self.assertIsInstance(model, torch.nn.Module)
