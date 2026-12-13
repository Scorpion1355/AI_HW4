import importlib.util
import unittest
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location('grpo_pilot', Path(__file__).with_name('pilot.py'))
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.randn(7, 7))

    def forward(self, input_ids, attention_mask, use_cache=False):
        class Output: pass
        o = Output(); o.logits = self.table[input_ids]
        return o


class PilotTests(unittest.TestCase):
    def test_stratified_selection_is_deterministic(self):
        rows = {str(i): {'skill': str(i % 29)} for i in range(1102)}
        fit = list(rows)
        a, counts = p.choose_parents(rows, fit)
        b, _ = p.choose_parents(rows, list(reversed(fit)))
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 128)
        self.assertEqual(len(counts), 29)
        self.assertTrue(all(n >= 1 for n in counts.values()))

    def test_group_advantages(self):
        self.assertEqual(p.advantages([0, 0, 0, 0]), [0] * 4)
        self.assertEqual(p.advantages([1, 1, 1, 1]), [0] * 4)
        a = p.advantages([1, 0, 0, 0])
        self.assertAlmostEqual(sum(a), 0)
        self.assertGreater(a[0], 0)
        self.assertTrue(all(x < 0 for x in a[1:]))

    def test_loss_is_completion_only_and_mixed_update_changes_weights(self):
        torch.manual_seed(421)
        model = TinyModel(); seq = torch.tensor([0, 1, 2, 3, 4])
        old = p.completion_logps(model, seq, 3).detach()
        self.assertEqual(len(old), 2)
        # The earliest prompt token never contributes a predicted-token loss.
        loss = p.completion_logps(model, seq, 3).sum(); loss.backward()
        self.assertEqual(torch.count_nonzero(model.table.grad[0]).item(), 0)
        self.assertEqual(torch.count_nonzero(model.table.grad[1]).item(), 0)
        model.zero_grad(set_to_none=True)
        group = [(seq, 3, old, r) for r in (1, 0, 0, 0)]
        # Different completions are necessary for a nonzero policy gradient.
        seq2 = torch.tensor([0, 1, 2, 5, 6])
        group[1:] = [(seq2, 3, p.completion_logps(model, seq2, 3).detach(), 0) for _ in range(3)]
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)
        result = p.update(model, opt, [group])
        self.assertTrue(result['changed'])
        self.assertGreater(result['gradient_norm'], 0)
        self.assertTrue(torch.isfinite(torch.tensor(result['loss'])))


if __name__ == '__main__': unittest.main()
