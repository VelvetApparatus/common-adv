import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.adversaries.sga import SGA
from src.adversaries.spgd import SPGD
from src.adversaries.evaluation import prediction_metrics
from src.dataset.uap_ablation import prepare_indices


class UAPAblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.model = nn.Sequential(nn.Flatten(), nn.Linear(4, 3)).eval().requires_grad_(False)
        self.images = torch.rand(7, 1, 2, 2)

    def test_fr_is_not_asr(self):
        metrics, rows = prediction_metrics([0, 1, 1, 0], [1, 0, 1, 1], [0, 0, 1, 1])
        self.assertAlmostEqual(metrics["fooling_rate"], .75)
        self.assertAlmostEqual(metrics["attack_success_rate"], .5)
        self.assertEqual(sum(metrics["perturbed_prediction_counts"]), 4)
        self.assertEqual(rows[0]["eligible"], 1)

    def test_legacy_sga_step_is_preserved(self):
        attack = SGA(inner_epochs=2, microbatch_size=3, seed=7)
        initial = torch.zeros_like(self.images[:1])
        generator = torch.Generator().manual_seed(7)
        inner = initial
        pseudo = self.model(self.images).argmax(1)
        gradients, sizes = [], []
        for _ in range(2):
            for idx in torch.randperm(7, generator=generator).split(3):
                variable = inner.detach().requires_grad_(True)
                loss = F.cross_entropy(self.model((self.images[idx] + variable).clamp(0, 1)), pseudo[idx], reduction="none").clamp(max=9).mean()
                gradient = torch.autograd.grad(loss, variable)[0]
                gradients.append(gradient)
                sizes.append(len(idx))
                inner = (inner + attack.step_size * gradient.sign()).clamp(-attack.epsilon, attack.epsilon).detach()
        stack = torch.stack(gradients)
        weights = stack.new_tensor(sizes)
        aggregate = (stack * weights[:, None, None, None, None]).sum(0) / weights.sum()
        expected = (initial + attack.step_size * aggregate.sign()).clamp(-attack.epsilon, attack.epsilon)
        actual, stats = attack.step(self.model, self.images, initial, generator=torch.Generator().manual_seed(7))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(stats["backward_passes"], 6)
        self.assertEqual(stats["gradient_images"], 14)

    def test_official_sampling_count_and_resume_rng(self):
        attack = SGA(inner_epochs=2, microbatch_size=3, sampling="independent")
        generator = torch.Generator().manual_seed(5)
        initial = torch.zeros_like(self.images[:1])
        first, stats = attack.step(self.model, self.images, initial, generator=generator)
        self.assertEqual(stats["inner_updates"], 4)  # floor(2*7/3), not 2*ceil(7/3).
        self.assertEqual(stats["gradient_images"], 12)
        saved = generator.get_state()
        expected, _ = attack.step(self.model, self.images, first, generator=generator)
        restored = torch.Generator().set_state(saved)
        actual, _ = attack.step(self.model, self.images, first.clone(), generator=restored)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertGreater(stats["gradient_l2"], 0)
        self.assertLessEqual(float(actual.abs().max()), attack.epsilon + 1e-7)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_stratified_nested_splits_and_saved_ids(self):
        labels = np.repeat(np.arange(10), 5000)
        with tempfile.TemporaryDirectory() as directory:
            first = prepare_indices(labels, directory)
            second = prepare_indices(labels, directory)
            for key in first:
                np.testing.assert_array_equal(first[key], second[key])
            for small, big in ((5000, 10000), (10000, 25000), (25000, 50000)):
                self.assertTrue(np.isin(first[f"train_{small}"], first[f"train_{big}"]).all())
                np.testing.assert_array_equal(np.bincount(labels[first[f"train_{small}"]]), np.full(10, small // 10))
            self.assertEqual(len(np.intersect1d(first["validation"], first["train_25000"])), 0)
            self.assertEqual(len(np.intersect1d(first["validation"], first["train_50000"])), 5000)

    def test_spgd_update_has_matching_counters(self):
        initial = torch.zeros_like(self.images[:1])
        actual, stats = SPGD().step(self.model, self.images, initial)
        self.assertEqual(stats["backward_passes"], 1)
        self.assertEqual(stats["gradient_images"], 7)
        self.assertGreater(float(actual.abs().max()), 0)


if __name__ == "__main__":
    unittest.main()
