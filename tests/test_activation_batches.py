"""Small CPU-only checks for streaming activation collection."""

import unittest
import weakref

import numpy as np
import torch
from torch import nn

from src.experimental.activation_collector import (
    LAYER_NAMES,
    iter_activation_batches,
    state_dict_sha256,
)


class TinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        for name in LAYER_NAMES[1:-1]:
            setattr(self, name, nn.Identity())
        self.fc = nn.Linear(4, 3)
        self.register_buffer("counter", torch.zeros((), dtype=torch.long))
        self.forward_modes = []

    def forward(self, images):
        self.forward_modes.append((self.training, torch.is_grad_enabled()))
        for name in LAYER_NAMES[1:-1]:
            images = getattr(self, name)(images)
        return self.fc(images.flatten(1))


class NormalizedTinyResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = TinyResNet()

    def forward(self, images):
        return self.classifier((images - 0.5) * 2.0)


class MutatingResNet(TinyResNet):
    def forward(self, images):
        result = super().forward(images)
        self.counter.add_(1)
        return result


class FailingResNet(TinyResNet):
    def forward(self, images):
        result = super().forward(images)
        if len(self.forward_modes) == 2:
            raise RuntimeError("perturbed forward failed")
        return result


class NonFiniteOutput(nn.Module):
    def forward(self, images):
        return images * float("nan")


class ActivationBatchesTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyResNet()
        self.images = torch.linspace(0.0, 1.0, 20).reshape(5, 1, 2, 2)
        self.labels = torch.tensor([2, 0, 1, 2, 1], dtype=torch.int32)
        self.delta = torch.tensor([[[[-0.3, 0.3], [0.3, -0.3]]]])
        self.loader = [
            (self.images[:2], self.labels[:2]),
            (self.images[2:4], self.labels[2:4]),
            (self.images[4:], self.labels[4:]),
        ]

    def batches(self, *, model=None, loader=None, delta=None, expected=None):
        return iter_activation_batches(
            self.model if model is None else model,
            self.loader if loader is None else loader,
            self.delta if delta is None else delta,
            expected_labels=self.labels.numpy() if expected is None else expected,
        )

    def assert_no_hooks(self, model=None):
        for module in (self.model if model is None else model).modules():
            self.assertFalse(module._forward_hooks)

    def test_yields_ordered_cpu_activations_and_leaves_state_unchanged(self):
        before = state_dict_sha256(self.model)
        self.images.requires_grad_(True)
        self.delta.requires_grad_(True)
        results = list(self.batches())
        self.assertEqual([result[0] for result in results], [0, 2, 4])
        for offset, labels, clean, perturbed in results:
            end = offset + len(labels)
            self.assertEqual(labels.dtype, torch.long)
            self.assertEqual(labels.device.type, "cpu")
            self.assertTrue(torch.equal(labels, self.labels[offset:end]))
            self.assertEqual(tuple(clean), LAYER_NAMES)
            self.assertEqual(tuple(perturbed), LAYER_NAMES)
            raw = self.images[offset:end].detach()
            changed = (raw + self.delta.detach()).clamp(0, 1)
            for activations, inputs in ((clean, raw), (perturbed, changed)):
                for name, value in activations.items():
                    self.assertEqual(value.dtype, torch.float32)
                    self.assertEqual(value.device.type, "cpu")
                    self.assertFalse(value.requires_grad)
                    self.assertIsNone(value.grad_fn)
                    self.assertEqual(
                        tuple(value.shape),
                        (len(labels), 3) if name == "fc" else (len(labels), 1, 2, 2),
                    )
                    if name != "fc":
                        torch.testing.assert_close(value, inputs)
                with torch.no_grad():
                    expected_fc = self.model.fc(inputs.flatten(1))
                torch.testing.assert_close(activations["fc"], expected_fc)
        self.assertEqual(self.model.forward_modes, [(False, False)] * 6)
        self.assertFalse(self.model.training)
        self.assertEqual(state_dict_sha256(self.model), before)
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))
        self.assert_no_hooks()

    def test_wrapper_keeps_raw_input_before_normalization(self):
        model = NormalizedTinyResNet()
        offset, _, clean, perturbed = list(self.batches(model=model))[0]
        torch.testing.assert_close(clean["input"], self.images[:2])
        torch.testing.assert_close(clean["conv1"], (self.images[:2] - 0.5) * 2)
        changed = (self.images[:2] + self.delta).clamp(0, 1)
        torch.testing.assert_close(perturbed["conv1"], (changed - 0.5) * 2)
        self.assertEqual(offset, 0)
        self.assert_no_hooks(model)

    def test_streams_lazily_and_releases_previous_batch(self):
        seen = []

        def loader():
            for index, batch in enumerate(self.loader):
                seen.append(index)
                yield batch

        batches = self.batches(loader=loader())
        self.assertEqual(seen, [])
        first = next(batches)
        self.assertEqual(seen, [0])
        old_clean = weakref.ref(first[2]["fc"])
        old_perturbed = weakref.ref(first[3]["fc"])
        del first
        second = next(batches)
        self.assertEqual(seen, [0, 1])
        self.assertEqual(second[0], 2)
        self.assertIsNone(old_clean())
        self.assertIsNone(old_perturbed())
        batches.close()
        self.assert_no_hooks()

    def test_label_mismatch_rejected_at_exact_offset(self):
        expected = self.labels.numpy().copy()
        expected[2:4] = expected[2:4][::-1]
        batches = self.batches(expected=expected)
        self.assertEqual(next(batches)[0], 0)
        with self.assertRaisesRegex(ValueError, "Label mismatch.*2:4"):
            next(batches)
        self.assertEqual(len(self.model.forward_modes), 2)
        self.assert_no_hooks()

    def test_rejects_loader_overrun_before_forward(self):
        batches = self.batches(expected=self.labels[:3])
        next(batches)
        with self.assertRaisesRegex(ValueError, "more examples"):
            next(batches)
        self.assertEqual(len(self.model.forward_modes), 2)
        self.assert_no_hooks()

    def test_requires_exact_final_length_on_exhaustion(self):
        batches = self.batches(loader=self.loader[:1])
        next(batches)
        with self.assertRaisesRegex(ValueError, "Expected 5 examples, received 2"):
            next(batches)
        self.assert_no_hooks()

    def test_empty_loader_matches_only_empty_expected_labels(self):
        self.assertEqual(list(self.batches(loader=[], expected=np.array([], dtype=int))), [])
        with self.assertRaisesRegex(ValueError, "Expected 5 examples, received 0"):
            list(self.batches(loader=[]))
        self.assert_no_hooks()

    def test_perturbation_shape_and_finiteness(self):
        for delta, error in (
            (torch.zeros(1, 2, 2), ValueError),
            (torch.zeros(2, 1, 2, 2), ValueError),
            (torch.zeros(1, 1, 1, 1), ValueError),
            (torch.full_like(self.delta, float("nan")), FloatingPointError),
            (torch.full_like(self.delta, float("inf")), FloatingPointError),
        ):
            with self.subTest(shape=delta.shape, error=error):
                with self.assertRaises(error):
                    list(self.batches(delta=delta))
                self.assert_no_hooks()
        self.assertEqual(self.model.forward_modes, [])

    def test_rejects_nonfinite_or_nonraw_images(self):
        for value, error in (
            (float("nan"), FloatingPointError),
            (float("inf"), FloatingPointError),
            (-0.1, ValueError),
            (1.1, ValueError),
        ):
            with self.subTest(value=value):
                images = self.images[:2].clone()
                images[0, 0, 0, 0] = value
                with self.assertRaises(error):
                    list(self.batches(loader=[(images, self.labels[:2])]))
                self.assert_no_hooks()
        self.assertEqual(self.model.forward_modes, [])

    def test_rejects_incompatible_image_and_label_shapes(self):
        for images, labels in (
            (self.images[:2].flatten(1), self.labels[:2]),
            (self.images[:2], self.labels[:1]),
            (self.images[:2], self.labels[:2, None]),
        ):
            with self.subTest(images=images.shape, labels=labels.shape):
                with self.assertRaises(ValueError):
                    list(self.batches(loader=[(images, labels)]))
                self.assert_no_hooks()
        with self.assertRaisesRegex(ValueError, "expected_labels must have shape"):
            list(self.batches(expected=self.labels[:, None]))

    def test_forward_and_activation_errors_remove_hooks(self):
        failing = FailingResNet()
        nonfinite = TinyResNet()
        nonfinite.layer2 = NonFiniteOutput()
        for model, error in ((failing, RuntimeError), (nonfinite, FloatingPointError)):
            with self.subTest(error=error):
                before = state_dict_sha256(model)
                with self.assertRaises(error):
                    list(self.batches(model=model))
                self.assert_no_hooks(model)
                self.assertEqual(state_dict_sha256(model), before)

    def test_loader_error_removes_hooks(self):
        def loader():
            yield self.loader[0]
            raise RuntimeError("loader failed")

        batches = self.batches(loader=loader())
        next(batches)
        with self.assertRaisesRegex(RuntimeError, "loader failed"):
            next(batches)
        self.assert_no_hooks()

    def test_detects_model_state_mutation_after_full_consumption(self):
        model = MutatingResNet()
        batches = self.batches(model=model)
        for offset in (0, 2, 4):
            self.assertEqual(next(batches)[0], offset)
        with self.assertRaisesRegex(RuntimeError, "Model state changed"):
            next(batches)
        self.assert_no_hooks(model)


if __name__ == "__main__":
    unittest.main()
