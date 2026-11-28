# CIFAR-10 UAP pilot: 5,000 examples

Completed on a RunPod RTX 4090. Each data-dependent attack used the same deterministic 5,000-example subset of CIFAR-10 train (seed 42). ResNet-18 was the surrogate for the optimized methods. Each perturbation was evaluated on the official 10,000-image CIFAR-10 test split using both ResNet-18 and DenseNet-121.

Clean test accuracy was 93.07% for ResNet-18 and 94.06% for DenseNet-121.

| Method | Constraint used | Fooling rate, ResNet-18 | Fooling rate, DenseNet-121 | Adv. accuracy, ResNet-18 | Adv. accuracy, DenseNet-121 |
|---|---:|---:|---:|---:|---:|
| DeepFool UAP | L2 = 1.0 | 5.16% | 6.22% | 89.55% | 89.30% |
| Random sign δ | L∞ = 8/255 | 5.52% | 5.41% | 89.35% | 90.23% |
| FFF | L∞ = 8/255 | 12.36% | 8.64% | 83.24% | 87.19% |
| SGA | L∞ = 8/255 | 31.49% | 30.30% | 65.02% | 66.57% |
| SPGD | L∞ = 8/255 | 30.50% | 28.62% | 65.98% | 68.14% |
| Targeted SPGD (target class 0) | L∞ = 8/255 | 18.67% ASR | 11.27% ASR | 72.00% | 76.50% |

Fooling rate is the share of initially correct examples whose prediction changed to an incorrect class. Targeted ASR is the share of eligible, initially correct, non-target examples classified as the requested target class. Adversarial accuracy is measured over the full test set.

The random-sign control is one fixed tensor with independent ±8/255 values shared by all test images. It reaches only 5.52% / 5.41% fooling rate, versus 31.49% / 30.30% for SGA and 30.50% / 28.62% for SPGD. This supports that optimization, rather than the perturbation magnitude alone, produces most of their effect. The random control has L2 norm 1.739, slightly above SGA/SPGD (1.618/1.610), while keeping the same L∞ bound.

This is a screening pilot, not a final apples-to-apples benchmark: DeepFool used an L2 budget while the other methods used an L∞ budget. FFF and the random control are data-free, so their `training_examples` metric is 0 by design. Run configs, metrics, and perturbation tensors are stored in `runs/`.
