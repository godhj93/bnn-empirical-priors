# Empirical Priors for Bayesian Neural Networks via Weight Pruning Sensitivity (ICLR 2027)

**Heejung Shin\*, Jiwoo Kim\*, Seulki Lee†, Hyondong Oh†**<br>
Korea Advanced Institute of Science and Technology (KAIST)<br>
\* Equal contribution · † Corresponding authors

## Installation

Run these commands from the repository root. The requirements include the
modified version of Bayesian-Torch in this repository.

```bash
conda create -n bnn python=3.10 -y
conda activate bnn
python -m pip install -r requirements.txt
```

## Code structure

| Path | Purpose |
| --- | --- |
| `train.py` | Train a DNN or a BNN with a conventional prior from scratch. |
| `train_with_good_prior.py` | Train a BNN with a prior centered at pretrained DNN weights, or sample from the prior. |
| `test.py` | Evaluate a saved model using its run configuration. |
| `data.py` | Load datasets, split training and validation data, and preprocess OOD images. |
| `model.py` | Build models and initialize priors and variational posteriors. |
| `prior.py` | Compute sensitivity scores, assign prior precision, and fit empirical Bayes baselines. |
| `utils.py` | Manage training, validation, random seeds, and checkpoints. |
| `bayesian-torch/` | Adapted Bayesian-Torch layers and models with a correction to the Gaussian KL term in the ELBO. |
| `tests/` | Tests for training, priors, evaluation, and checkpoint recovery. |

The original Bayesian-Torch implementation averaged the Gaussian KL contributions
within each parameter tensor. To match Eq. 2, we changed this reduction from
`kl.mean()` to `kl.sum()`.

## Data

CIFAR-10 downloads automatically to `./data/`. For ImageNet, pass
`--data-root` pointing to a directory with `train/` and `val/` class folders.

| Dataset (`--data`) | Models used in the paper (`--model`) | OOD datasets (`--ood`) |
| --- | --- | --- |
| `cifar10` | `resnet20`, `vit-small` | `tinyimagenet places textures` |
| `imagenet100` | `resnet18`, `deit-tiny` | `ninco` |
| `imagenet1k` | `resnet50-v2`, `deit-tiny` | `ninco inaturalist textures` |

The training examples below use CIFAR-10 only. To include out-of-distribution
(OOD) evaluation, add `--ood tinyimagenet --ood-root ./data`.
Place each requested dataset under its corresponding path relative to `--ood-root`.

| OOD dataset | Image directory |
| --- | --- |
| `tinyimagenet` | `tiny-imagenet-200/val/` |
| `places` | `Places/images/` |
| `textures` | `Textures/images/` |
| `ninco` | `NINCO/NINCO_OOD_classes/` |
| `inaturalist` | `iNaturalist/images/` |

## Training from scratch with `train.py`

### DNN

Train a ResNet-20 on CIFAR-10. This checkpoint is the starting point for the
empirical prior experiments.

```bash
python train.py --type dnn --model resnet20 --data cifar10 --seed 0
```

The run directory is under `runs/cifar10/resnet20/dnn/`. Use
`best_nll_model.pth`, selected by validation NLL, for the next stage.

### BNN with a conventional prior

Use `--type uni` for a BNN trained from scratch. This baseline does not require
a DNN checkpoint.

```bash
python train.py --type uni --model resnet20 --data cifar10 --prior_type normal --seed 0
```

For the Table 6 baselines, choose `normal`, `laplace`, `spike-and-slab`, or
`horseshoe` with `--prior_type`. BNN training uses zero weight decay.

## Training with a pretrained DNN using `train_with_good_prior.py`

Replace `RUN_NAME` with the DNN run directory name from the first step.
Use the same architecture and dataset as the DNN.

```bash
DNN=runs/cifar10/resnet20/dnn/RUN_NAME/best_nll_model.pth

python train_with_good_prior.py --model resnet20 --data cifar10 \
    --weight "$DNN" --method ours --score second-order --order proposed \
    --seed 0 --run-dir runs/seed0/ours
```

The default method estimates second-order sensitivity with three Monte Carlo
GGN samples and assigns precision using Eq. 10. The script caches the scores
beside the DNN checkpoint. Use a separate `--run-dir` for each experiment.
On hardware without CUDA BF16 support, add `--amp-dtype off`.

### Experiment options

Keep `--model`, `--data`, and `--weight` fixed. Replace the method, score, and
order flags in the example with the options for the desired experiment.

| Experiment | Arguments |
| --- | --- |
| Proposed method | `--method ours` |
| Opposite assignment | `--method ours --order opposite` |
| Within-layer shuffle | `--method ours --order shuffle` |
| First-order sensitivity | `--method ours --score first-order` |
| Weight magnitude | `--method ours --score abs-weight` |
| Uniform precision | `--method weak` or `--method strong` |
| Empirical Bayes | `--method eb-global` or `--method eb-diagonal`, plus `--score-cache-path` pointing to the second-order cache |
| Correlated Gaussian prior | `--prior_type correlated` for ResNet |
| Centered shrinkage priors | `--prior_type spike-and-slab` or `--prior_type horseshoe` on CIFAR-10 |
| Prior sampling without training (Table 5) | `--method ours --prior-only --ood tinyimagenet` on CIFAR-10 |

For Table A2, add `--posterior_init random` (default), `--posterior_init moped`,
or `--posterior_init moped-star` to the Gaussian BNN training command.
Specifying `--prior_type normal` alone selects the weak baseline. Omitting both
`--prior_type` and `--method` selects the proposed method.

## Resume and evaluation

To resume a run started with `train_with_good_prior.py`, keep the original DNN
checkpoint, score cache, and any fitted prior artifacts at their recorded paths.

```bash
python train_with_good_prior.py --resume runs/seed0/ours
```

To evaluate a model from either training script, pass the run directory to
`test.py`. It reads `config.txt` and loads `best_nll_model.pth` by default.
An explicit checkpoint selects that model. The optional output directory keeps
the original `result.json` intact.

```bash
python test.py runs/seed0/ours results/best
python test.py runs/seed0/ours/checkpoint_latest.pt results/latest
```

Evaluation reports accuracy, NLL, and ECE, plus AUROC and FPR95 for each
configured OOD dataset. BNN evaluation uses 30 posterior samples.

## License

The original code in this repository is distributed under the [BSD 3-Clause License](LICENSE).
The bundled [Bayesian-Torch](https://github.com/IntelLabs/bayesian-torch) code retains
[Intel Labs’ BSD 3-Clause license](bayesian-torch/LICENSE).

## BibTeX

```bibtex
@inproceedings{shin2027empirical,
  title     = {Empirical Priors for {Bayesian} Neural Networks via Weight Pruning Sensitivity},
  author    = {Shin, Heejung and Kim, Jiwoo and Lee, Seulki and Oh, Hyondong},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
