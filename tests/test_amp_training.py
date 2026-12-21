import unittest

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from bayesian_torch.layers import LinearReparameterization

import utils


class _TinyBayesianModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 4)

    def forward(self, inputs):
        logits = self.linear(inputs)
        kl = sum(parameter.square().sum() for parameter in self.parameters())
        return logits, kl


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    'CUDA BF16 is required',
)
class Bf16AmpTrainingTests(unittest.TestCase):
    def test_cuda_prefetch_preserves_all_batches(self):
        device = torch.device('cuda')
        inputs = torch.arange(80, dtype=torch.float32).reshape(10, 8)
        targets = torch.arange(10)
        loader = DataLoader(
            TensorDataset(inputs, targets),
            batch_size=3,
            pin_memory=True,
        )

        batches = list(utils._iter_device_batches(loader, device))
        actual_inputs = torch.cat([batch[0].cpu() for batch in batches])
        actual_targets = torch.cat([batch[1].cpu() for batch in batches])

        self.assertTrue(torch.equal(actual_inputs, inputs))
        self.assertTrue(torch.equal(actual_targets, targets))
        self.assertTrue(all(batch[0].device.type == 'cuda' for batch in batches))

    def test_bf16_forward_with_fp32_elbo_backward(self):
        device = torch.device('cuda')
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        model = _TinyBayesianModel().to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        inputs = torch.randn(16, 8, device=device)
        targets = torch.randint(0, 4, (16,), device=device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits, kl = model(inputs)

        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertEqual(kl.dtype, torch.float32)
        loss = F.cross_entropy(logits.float(), targets) + kl.float() * 1e-6
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        optimizer.step()

    def test_bayesian_linear_kl_stays_fp32_under_autocast(self):
        device = torch.device('cuda')
        layer = LinearReparameterization(
            in_features=8,
            out_features=4,
            prior_type='normal',
        ).to(device)
        inputs = torch.randn(16, 8, device=device)
        targets = torch.randint(0, 4, (16,), device=device)

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            logits, kl = layer(inputs)

        self.assertEqual(logits.dtype, torch.bfloat16)
        self.assertEqual(kl.dtype, torch.float32)
        nll = F.cross_entropy(logits.float(), targets)
        elbo_loss = nll + kl.float() / 16
        self.assertEqual(nll.dtype, torch.float32)
        self.assertEqual(elbo_loss.dtype, torch.float32)
        self.assertTrue(torch.isfinite(elbo_loss))

if __name__ == '__main__':
    unittest.main()
