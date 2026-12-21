import tempfile
import unittest
from types import SimpleNamespace

import torch

from prior import apply_prior_ordering
from utils import save_config


class PriorOrderingTest(unittest.TestCase):
    def test_paper_order_complements_ecdf_including_ties(self):
        direct = torch.tensor([0.75, 0.5, 1.0, 0.5])
        self.assertTrue(torch.equal(apply_prior_ordering(direct), 1 - direct))
        self.assertTrue(torch.equal(apply_prior_ordering(direct, 'opposite'), direct))

    def test_shuffle_permutes_proposed_within_each_layer(self):
        direct = torch.arange(12, dtype=torch.float32) / 12
        layers = [
            dict(module_name='a', start=0, end=5, shape=(5,)),
            dict(module_name='b', start=5, end=12, shape=(7,)),
        ]
        generator = torch.Generator().manual_seed(0)
        perm = torch.cat([torch.randperm(5, generator=generator),
                          torch.randperm(7, generator=generator) + 5])
        state = torch.get_rng_state()
        result = apply_prior_ordering(direct, 'shuffle', score_index=layers)
        self.assertTrue(torch.equal(result, (1 - direct)[perm]))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with self.assertRaises(ValueError):
            apply_prior_ordering(direct, 'shuffle', score_index=layers[:1])
        with self.assertRaises(ValueError):
            apply_prior_ordering(direct, 'shuffle')

    def test_resume_uses_paper_order_without_translation(self):
        for order in ('proposed', 'opposite', 'shuffle'):
            args = SimpleNamespace(method='ours', score='second-order', order=order)
            with tempfile.TemporaryDirectory() as root:
                self.assertEqual(save_config(args, root)['order'], order)
        for order in ('global_reverse', 'reverse_within_layer_shuffle'):
            with self.assertRaisesRegex(ValueError, 'order'):
                apply_prior_ordering(torch.tensor([0.5, 1.0]), order)
