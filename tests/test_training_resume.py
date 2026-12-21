import argparse
import logging
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

import utils


class _Writer:
    def __init__(self, log_dir):
        self.log_dir = str(log_dir)
        self.scalars = []

    def add_scalar(self, name, value, step):
        self.scalars.append((name, float(value), step))

    def flush(self):
        return None


class _TinyBayesianModel(torch.nn.Module):
    def __init__(self, fail_after=None):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.fail_after = fail_after
        self.forward_calls = 0
        self.seen_batches = []

    def forward(self, inputs):
        if self.fail_after is not None and self.forward_calls >= self.fail_after:
            raise RuntimeError("simulated interruption")
        self.forward_calls += 1
        self.seen_batches.append(tuple(float(value) for value in inputs[:, 0]))
        logits = self.linear(inputs) + 0.01 * torch.randn(inputs.shape[0], 2)
        kl = sum(parameter.square().sum() for parameter in self.parameters()) * 1e-3
        return logits, kl


def _make_training(root, *, seed, loader_seed, fail_after=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    inputs = torch.arange(16, dtype=torch.float32).reshape(8, 2) / 10.0
    targets = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
    generator = torch.Generator().manual_seed(loader_seed)
    loader = DataLoader(
        TensorDataset(inputs, targets),
        batch_size=2,
        shuffle=True,
        generator=generator,
    )
    model = _TinyBayesianModel(fail_after=fail_after)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=4,
        eta_min=0.01,
    )
    args = argparse.Namespace(
        accumulation_steps=1,
        mc_runs=1,
        prior_N=len(loader.dataset),
        scheduler=scheduler,
        t=1.0,
        weight=None,
    )
    if not (root / 'config.txt').exists():
        utils.save_config(args, root)
    return model, optimizer, loader, args, _Writer(root)


def _fake_test_bnn(model, **_kwargs):
    parameter_total = sum(
        parameter.detach().square().sum().item()
        for parameter in model.parameters()
    )
    nll = parameter_total + 0.01 * torch.rand(()).item()
    return 1.0 / (1.0 + nll), nll, 0.0


class TrainingResumeTests(unittest.TestCase):
    def test_device_batch_iterator_preserves_cpu_batches(self):
        inputs = torch.arange(18, dtype=torch.float32).reshape(9, 2)
        targets = torch.arange(9)
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)

        batches = list(utils._iter_device_batches(loader, torch.device('cpu')))

        self.assertEqual(len(batches), 3)
        self.assertTrue(torch.equal(torch.cat([batch[0] for batch in batches]), inputs))
        self.assertTrue(torch.equal(torch.cat([batch[1] for batch in batches]), targets))

    def test_run_directory_requires_explicit_resume(self):
        from train_with_good_prior import (
            prepare_run_directory,
            resolve_run_and_checkpoint_paths,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dir = root / 'run'
            run_dir.mkdir()
            (run_dir / 'existing.txt').write_text('existing')

            with self.assertRaisesRegex(FileExistsError, 'Refusing to overwrite'):
                prepare_run_directory(str(run_dir), resuming=False)

            checkpoint = run_dir / 'checkpoint_latest.pt'
            checkpoint.write_bytes(b'present')
            args = argparse.Namespace(run_dir=str(run_dir), resume='auto')
            log_path, checkpoint_path, resume_path = resolve_run_and_checkpoint_paths(
                args,
                str(root / 'default'),
            )
            self.assertEqual(log_path, str(run_dir.resolve()))
            self.assertEqual(checkpoint_path, str(checkpoint.resolve()))
            self.assertEqual(resume_path, str(checkpoint.resolve()))
            prepare_run_directory(log_path, resuming=True)

            with self.assertRaisesRegex(ValueError, 'requires an explicit'):
                resolve_run_and_checkpoint_paths(
                    argparse.Namespace(run_dir=None, resume='auto'),
                    str(root / 'default'),
                )

    def test_interrupted_training_resumes_exactly_at_next_epoch(self):
        logger = logging.getLogger('training-resume-test')

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            full_root = root / 'full'
            resumed_root = root / 'resumed'

            with (
                mock.patch.object(utils, 'test_BNN', _fake_test_bnn),
                mock.patch.object(utils.torch.cuda, 'is_available', return_value=False),
            ):
                full_model, full_optimizer, full_loader, full_args, full_writer = _make_training(
                    full_root,
                    seed=7,
                    loader_seed=11,
                )
                utils.train_BNN(
                    epoch=4,
                    model=full_model,
                    train_loader=full_loader,
                    test_loader=full_loader,
                    optimizer=full_optimizer,
                    writer=full_writer,
                    args=full_args,
                    device=torch.device('cpu'),
                    logger=logger,
                    checkpoint_path=full_root / 'checkpoint_latest.pt',
                )

                interrupted = _make_training(
                    resumed_root,
                    seed=7,
                    loader_seed=11,
                    fail_after=8,
                )
                interrupted_model, interrupted_optimizer, interrupted_loader, interrupted_args, interrupted_writer = interrupted
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    utils.train_BNN(
                        epoch=4,
                        model=interrupted_model,
                        train_loader=interrupted_loader,
                        test_loader=interrupted_loader,
                        optimizer=interrupted_optimizer,
                        writer=interrupted_writer,
                        args=interrupted_args,
                        device=torch.device('cpu'),
                        logger=logger,
                        checkpoint_path=resumed_root / 'checkpoint_latest.pt',
                    )

                checkpoint = utils.load_training_checkpoint(
                    resumed_root / 'checkpoint_latest.pt'
                )
                self.assertNotIn('run_signature', checkpoint)
                self.assertEqual(checkpoint['next_epoch'], 2)
                self.assertFalse(checkpoint['training_complete'])

                resumed_model, resumed_optimizer, resumed_loader, resumed_args, resumed_writer = _make_training(
                    resumed_root,
                    seed=999,
                    loader_seed=999,
                )
                utils.train_BNN(
                    epoch=4,
                    model=resumed_model,
                    train_loader=resumed_loader,
                    test_loader=resumed_loader,
                    optimizer=resumed_optimizer,
                    writer=resumed_writer,
                    args=resumed_args,
                    device=torch.device('cpu'),
                    logger=logger,
                    checkpoint_path=resumed_root / 'checkpoint_latest.pt',
                    resume_checkpoint=checkpoint,
                )

                for name, expected in full_model.state_dict().items():
                    self.assertTrue(
                        torch.equal(resumed_model.state_dict()[name], expected),
                        name,
                    )
                self.assertEqual(
                    resumed_args.scheduler.state_dict(),
                    full_args.scheduler.state_dict(),
                )
                self.assertEqual(
                    resumed_optimizer.param_groups[0]['lr'],
                    full_optimizer.param_groups[0]['lr'],
                )
                self.assertEqual(
                    resumed_model.seen_batches,
                    full_model.seen_batches[8:],
                )

                final_checkpoint = utils.load_training_checkpoint(
                    resumed_root / 'checkpoint_latest.pt'
                )
                self.assertEqual(final_checkpoint['next_epoch'], 4)
                self.assertTrue(final_checkpoint['training_complete'])

                completed_model, completed_optimizer, completed_loader, completed_args, completed_writer = _make_training(
                    resumed_root,
                    seed=1234,
                    loader_seed=1234,
                )
                best_model = utils.train_BNN(
                    epoch=4,
                    model=completed_model,
                    train_loader=completed_loader,
                    test_loader=completed_loader,
                    optimizer=completed_optimizer,
                    writer=completed_writer,
                    args=completed_args,
                    device=torch.device('cpu'),
                    logger=logger,
                    checkpoint_path=resumed_root / 'checkpoint_latest.pt',
                    resume_checkpoint=final_checkpoint,
                )
                self.assertIsNotNone(best_model)
                self.assertEqual(completed_model.forward_calls, 0)
                for name, expected in resumed_model.state_dict().items():
                    self.assertTrue(
                        torch.equal(completed_model.state_dict()[name], expected),
                        name,
                    )

    def test_atomic_save_preserves_previous_checkpoint_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / 'checkpoint.pt'
            utils.atomic_torch_save({'value': 'previous'}, path)

            def fail_after_partial_write(_payload, file_object):
                file_object.write(b'partial')
                file_object.flush()
                raise RuntimeError('disk write interrupted')

            with mock.patch.object(utils.torch, 'save', fail_after_partial_write):
                with self.assertRaisesRegex(RuntimeError, 'disk write interrupted'):
                    utils.atomic_torch_save({'value': 'new'}, path)

            self.assertEqual(
                torch.load(path, weights_only=False),
                {'value': 'previous'},
            )
            self.assertFalse(list(root.glob('.*.tmp')))

    def test_resume_from_directory_restores_config_and_rejects_conflicts(self):
        from train_with_good_prior import restore_run_config

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = argparse.Namespace(
                type='uni', model='resnet20', data='cifar10', weight=str(root / 'weights.pth'),
                prior_type='normal', method='ours', order='shuffle', score='second-order',
                precision_mapping='eq10', sensitivity_cache_file=str(root / 'scores.pt'),
                seed=13, prior_N=45_000, prior_eta=0.1, optimizer='sgd', lr=0.1,
                bs=64, num_workers=0, accumulation_steps=2, amp_dtype='off', mc_runs=1,
                min_lr=0.001, warmup_epochs=0, epochs=90, ood=['tinyimagenet', 'textures'],
            )
            utils.save_config(cfg, root)
            checkpoint = root / 'checkpoint_latest.pt'
            checkpoint.touch()
            for resume, run_dir in [(root, None), (checkpoint, None), ('auto', root)]:
                args = argparse.Namespace(resume=str(resume), run_dir=run_dir, seed=42)
                restore_run_config(args, ['--resume', str(resume)])
                self.assertEqual(args.resume, str(checkpoint))
                self.assertEqual(args.run_dir, str(root))
                self.assertEqual(args.training_settings, vars(cfg))
            args = argparse.Namespace(resume=str(root), run_dir=None, seed=42)
            with self.assertRaisesRegex(ValueError, 'seed'):
                restore_run_config(args, ['--resume', str(root), '--seed=42'])

    def test_resume_rejects_modified_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weight, cache = root / 'weight.pt', root / 'cache.pt'
            for path in (weight, cache):
                path.write_bytes(b'original')
            utils.save_config(argparse.Namespace(weight=str(weight), sensitivity_cache_file=str(cache)), root)
            config = root / 'config.txt'
            checkpoint = root / 'checkpoint_latest.pt'
            state = dict.fromkeys(('model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict',
                                   'next_epoch', 'best_nll', 'best_acc',
                                   'rng_state', 'training_complete'))
            state['rng_state'] = utils.training_rng_state(None)
            state['file_hashes'] = utils.training_file_hashes(config)
            utils.atomic_torch_save(state, checkpoint)
            utils.load_training_checkpoint(checkpoint)
            for path, key in [(config, 'config.txt'), (weight, 'weight'), (cache, 'sensitivity_cache_file')]:
                original = path.read_bytes()
                path.write_bytes(original + b'changed')
                with self.assertRaisesRegex(ValueError, key):
                    utils.load_training_checkpoint(checkpoint)
                path.write_bytes(original)

    def test_bf16_saved_in_config_and_requires_cuda(self):
        with tempfile.TemporaryDirectory() as root:
            utils.save_config(argparse.Namespace(amp_dtype='bf16'), root)
            self.assertEqual(utils.load_config(Path(root) / 'config.txt')['amp_dtype'], 'bf16')
        with self.assertRaisesRegex(ValueError, 'CUDA'):
            utils.amp_context(
                argparse.Namespace(amp_dtype='bf16'),
                torch.device('cpu'),
            )

    def test_checkpoint_loader_rejects_missing_and_unsupported_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaisesRegex(FileNotFoundError, 'not found'):
                utils.load_training_checkpoint(root / 'missing.pt')

            unsupported = root / 'unsupported.pt'
            torch.save(torch.zeros(1), unsupported)
            with self.assertRaisesRegex(ValueError, 'dictionary'):
                utils.load_training_checkpoint(unsupported)

            incomplete = root / 'incomplete.pt'
            torch.save({}, incomplete)
            with self.assertRaisesRegex(ValueError, 'missing required keys'):
                utils.load_training_checkpoint(incomplete)


if __name__ == '__main__':
    unittest.main()
