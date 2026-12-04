import unittest

import torch

from test_activation_batches import TinyResNet
from src.experimental.activation_collector import state_dict_sha256
from src.experimental.residual_collection import iter_residual_activations


class ResidualCollectionTests(unittest.TestCase):
    def test_one_clean_forward_per_batch_and_clipping(self):
        model = TinyResNet()
        before = state_dict_sha256(model)
        images = torch.linspace(0, 1, 20).reshape(5, 1, 2, 2)
        labels = torch.tensor([0, 1, 2, 0, 1])
        loader = [(images[:3], labels[:3]), (images[3:], labels[3:])]
        masks = {"positive": torch.full((1, 1, 2, 2), .2), "negative": torch.full((1, 1, 2, 2), -.3)}
        result = list(iter_residual_activations(
            model, loader, masks, layers=("layer2", "layer4", "fc"), expected_labels=labels.numpy(),
        ))
        self.assertEqual(len(result), 4)
        self.assertEqual(len(model.forward_modes), 6)  # 2 batches * (1 clean + 2 masks).
        for offset, actual_labels, condition, clean, perturbed in result:
            end = offset + len(actual_labels)
            self.assertTrue(torch.equal(actual_labels, labels[offset:end]))
            self.assertTrue(torch.equal(clean["layer2"], images[offset:end]))
            self.assertTrue(torch.equal(perturbed["layer2"], (images[offset:end] + masks[condition]).clamp(0, 1)))
        self.assertEqual(state_dict_sha256(model), before)
        self.assertTrue(all(not module._forward_hooks for module in model.modules()))

    def test_hooks_removed_on_early_close(self):
        model = TinyResNet()
        iterator = iter_residual_activations(
            model, [(torch.zeros(2, 1, 2, 2), torch.tensor([0, 1]))],
            {"noise": torch.zeros(1, 1, 2, 2)}, layers=("fc",), expected_labels=[0, 1],
        )
        next(iterator)
        iterator.close()
        self.assertTrue(all(not module._forward_hooks for module in model.modules()))


if __name__ == "__main__":
    unittest.main()
