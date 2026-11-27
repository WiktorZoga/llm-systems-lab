import unittest

import torch

from llm_systems_lab.config import ModelConfig
from llm_systems_lab.models.gpt import GPT


def expected_parameters(vocab_size, d_model, context_length, num_layers):
    """Tied embedding/LM head, so the vocabulary matrix is counted once."""
    return (
        vocab_size * d_model
        + context_length * d_model
        + num_layers * (12 * d_model * d_model + 13 * d_model)
        + 2 * d_model
    )


def tiny_config(**overrides):
    values = dict(
        vocab_size=32,
        context_length=16,
        d_model=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        attention_backend="naive",
    )
    values.update(overrides)
    return ModelConfig(**values)


class ParameterCountTest(unittest.TestCase):
    def test_benchmark_and_shakespeare_widths(self):
        cases = [
            (50257, 128, 256, 2, 6_862_464),
            (50257, 128, 128, 2, 6_846_080),
            (50257, 768, 1024, 12, 124_439_808),
        ]
        for vocab, width, context, layers, count in cases:
            config = ModelConfig(
                vocab_size=vocab,
                context_length=context,
                d_model=width,
                num_layers=layers,
                num_heads=4 if width == 128 else 12,
                dropout=0.0,
            )
            model = GPT(config)
            counted = sum(parameter.numel() for parameter in model.parameters())
            self.assertEqual(counted, count)
            self.assertEqual(expected_parameters(vocab, width, context, layers), count)

    def test_nonzero_dropout_is_rejected(self):
        with self.assertRaises(ValueError):
            tiny_config(dropout=0.1)


class CachedForwardTest(unittest.TestCase):
    def test_cache_matches_full_forward(self):
        torch.manual_seed(0)
        for backend in ("naive", "sdpa"):
            model = GPT(tiny_config(attention_backend=backend))
            model.eval()
            prompt = torch.randint(0, 32, (2, 5))
            with torch.no_grad():
                full, _ = model(prompt)
                cached, cache = model.forward_cached(prompt)
                self.assertTrue(torch.allclose(full, cached, rtol=1e-5, atol=1e-5))
                next_token = cached.argmax(dim=-1)
                extended, _ = model(torch.cat((prompt, next_token), dim=1))
                decoded, _ = model.forward_cached(next_token, cache)
            self.assertTrue(torch.allclose(extended, decoded, rtol=1e-5, atol=1e-5))


class CheckpointTest(unittest.TestCase):
    def test_checkpointing_matches_ordinary_gradients(self):
        torch.manual_seed(0)
        config = tiny_config()
        ordinary = GPT(config)
        checkpointed = GPT(config)
        checkpointed.load_state_dict(ordinary.state_dict())
        inputs = torch.randint(0, 32, (2, 8))
        targets = torch.randint(0, 32, (2, 8))

        ordinary.train()
        checkpointed.train()
        _, ordinary_loss = ordinary(inputs, targets, checkpoint_blocks=False)
        _, checkpoint_loss = checkpointed(inputs, targets, checkpoint_blocks=True)
        ordinary_loss.backward()
        checkpoint_loss.backward()

        self.assertTrue(torch.allclose(ordinary_loss, checkpoint_loss, rtol=1e-5, atol=1e-5))
        for left, right in zip(ordinary.parameters(), checkpointed.parameters()):
            self.assertTrue(torch.allclose(left.grad, right.grad, rtol=1e-5, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
