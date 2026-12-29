import math
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from data_run7 import MODES, WIDTH, load_case, save, question_features
from method import Model, gains, rank_loss, observation_loss, centered
from run import DEFAULTS, selection_key


class MethodTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.net = Model(dict(DEFAULTS, threshold=0.0))
        self.b = dict(
            preview=torch.randn(3, 10, 20),
            retrieval=torch.randn(3, 10),
            question=torch.randn(3, 3, WIDTH + 3),
            pool=torch.tensor([[True] * 3, [True, False, False], [False] * 3]),
            vote=torch.tensor([[1, 2, 3], [0, 1, 1], [0, 0, 0]]),
            c0=torch.tensor([1, 3, 0]),
            obs=torch.randint(3, (3, 3, 10)),
            measured=torch.ones(3, 3, 10, dtype=torch.bool),
            measure=torch.rand(3, 3, 10),
            gold=torch.tensor([1, 0, -1]),
        )

    def test_gain_matches_nine_outcome_enumeration(self):
        p = torch.randn(3, 3, 10, 2, 3, dtype=torch.double).softmax(-1)
        z = self.b["retrieval"].double()
        actual = gains(p.log(), z)
        for row in range(3):
            i = int(z[row].argmax())
            others = [j for j in range(10) if i != j]
            for q in range(3):
                M, N = p[row, q].unbind(1)
                value = 0.0
                for w, j in zip(z[row, others].softmax(0), others):
                    value += w * (
                        sum(
                            max(M[i, u] * N[j, v], N[i, u] * M[j, v]) * 0.5
                            for u in range(3)
                            for v in range(3)
                        )
                        - 0.5
                    )
                self.assertAlmostEqual(float(value), float(actual[row, q]), places=10)

    def test_rank_average_and_direction(self):
        x = torch.tensor(
            [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4], [0.1, 0.3, 0.4]], requires_grad=True
        )
        pool = torch.tensor([[True] * 3, [True, True, False], [True] * 3])
        votes = torch.tensor([[1, 2, 2], [1, 2, 1], [1, 1, 1]])
        rank = rank_loss(x, pool, votes, torch.tensor([1, 2, 1]), 0.1)
        a, b, c = F.softplus(torch.tensor([1.0, 2.0, -1.0]))
        torch.testing.assert_close(rank, ((a + b) / 2 + c) / 2)
        rank.backward()
        self.assertLess(x.grad[0, 0], 0)
        self.assertGreater(x.grad[0, 1], 0)
        self.assertEqual(x.grad[2].abs().sum(), 0.0)

    def test_observation_weighting_and_invalid(self):
        logp = torch.randn(1, 1, 10, 2, 3).log_softmax(-1)
        labels = torch.tensor([[[0, 2] + [-1] * 8]])
        loss = observation_loss(
            logp, labels, torch.tensor([0]), torch.tensor([[True]]), 5.0
        )
        torch.testing.assert_close(
            loss, -(5 * logp[0, 0, 0, 0, 0] + logp[0, 0, 1, 1, 2]) / 6
        )

    def test_no_leakage_or_unselected_effect(self):
        b = {k: v for k, v in self.b.items() if k != "gold"}
        preds, idx, ask, val = self.net.predict(b)
        self.assertEqual(ask.tolist(), [True, True, False])
        other = torch.ones_like(b["pool"])
        other[torch.arange(3), idx] = ~ask
        b["vote"][other] = -20
        b["obs"][other] = 100
        b["measure"][other] = float("nan")
        after, idx2, ask2, val2 = self.net.predict(b)
        for k in preds:
            torch.testing.assert_close(preds[k], after[k])
        for a, b2 in ((idx, idx2), (ask, ask2), (val, val2)):
            torch.testing.assert_close(a, b2)
        self.assertEqual(preds["full"][2], preds["initial"][2])

    def test_score_vote_and_measurement(self):
        b = self.b
        _, z = self.net.initial(b)
        v, d, r = self.net.update(
            z,
            b["c0"],
            b["vote"],
            torch.full_like(b["obs"], -1),
            b["measure"],
            b["measured"],
        )
        self.assertEqual(r[:, 0][0].abs().sum(), 0.0)
        self.assertEqual(d.abs().sum(), 0.0)
        self.assertEqual(v[0, 1, 1], -0.5)
        self.assertEqual(v[0, 1, 2], 0.5)
        torch.testing.assert_close(
            centered(
                torch.tensor([[2.0, 100.0, 4.0]]), torch.tensor([[True, False, True]])
            ),
            torch.tensor([[-1.0, 0.0, 1.0]]),
        )

    def test_train_gradients_and_outside_top10(self):
        self.net.base.requires_grad_(False)
        costs = self.net.objective(self.b)
        costs["total"].backward()
        self.assertTrue(all(p.grad is None for p in self.net.base.parameters()))
        for module in (self.net.residual, self.net.adjuster):
            self.assertGreater(
                sum(p.grad.abs().sum() for p in module.parameters()), 0.0
            )
        self.b["gold"].fill_(-1)
        costs = self.net.objective(self.b)
        for k in ("rank", "align"):
            self.assertEqual(costs[k], 0.0)
        self.assertGreater(costs["obs"], 0.0)

    def test_checkpoint_order(self):
        def order(h, r, k):
            return selection_key(dict(hits1=h, avg_rounds=r, hits10=k))

        self.assertGreater(order(0.91, 1, 0.92), order(0.9, 0, 0.99))
        self.assertGreater(order(0.9, 0.4, 0.92), order(0.9, 0.5, 0.99))
        self.assertGreater(order(0.9, 0.4, 0.93), order(0.9, 0.4, 0.92))

    def test_question_text_matters(self):
        a, b = [
            question_features(q, {}, "attribute") for q in ("birth year", "birth place")
        ]
        self.assertNotEqual(a, b)

    def test_multi_question_replay_training_and_selection(self):
        task = dict(cohort='example', key='0001', dataset='ds')
        args = SimpleNamespace(root=Path('run'), replay=Path('replay'), questions_per_modality=3)
        branches = [dict(question_id=f'q{i}', modality=MODES[i % 3], round_id=1,
                         question=f'Compare {i}', query={'focus': str(i)}) for i in range(9)]
        decision = dict(task=task, rounds=[], labels_loaded=False, questions_per_modality=3,
                        policy_calls=[dict(role='planner_choice')])
        uris = list('ABCDEFGHIJ')
        inp = dict(source='src', candidates=[dict(uri=u) for u in uris],
                   baseline=dict(rank=uris, scores=dict.fromkeys(uris, 0.1), similarity=[0.1]*10))
        rows = []
        for count in (0, 7, 9):
            decision['branch_receipts'] = branches[:count]
            with patch.object(Path, 'exists', lambda p: p.name != 'failed.json'), \
                 patch.object(Path, 'is_file', return_value=True), \
                 patch('data_run7.read', side_effect=[decision, inp, {'ENTITY_EVIDENCE': ''}]), \
                 patch('data_run7.preview_features', return_value=[[0.0]*20]*10), \
                 patch('data_run7.choice', side_effect=[2] + [i % 2 for i in range(count)]):
                status, (row, meta) = load_case(task, args, Path('source'), {'ds': {'src': 'A'}}, Counter())
            self.assertEqual(status, 'ready')
            self.assertEqual(len(meta['questions']), count)
            self.assertEqual(row['pool'], [True]*count + [False]*(9-count))
            rows.append(row)
        batch = {k: torch.tensor([r[k] for r in rows]) for k in rows[0]}
        loss = self.net.objective(batch)['total']
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        _, idx, ask, values = self.net.predict(batch)
        self.assertEqual(values.shape, (3, 9))
        self.assertFalse(ask[0])
        self.assertLess(idx[1], 7)

    def test_missing_replay_is_not_a_negative(self):
        task = {"cohort": "example", "key": "0001"}
        with TemporaryDirectory() as temp:
            root = Path(temp) / "collection"
            folder = root / "runs" / task["cohort"] / task["key"]
            folder.mkdir(parents=True)
            save(folder / "decision.json", dict(task=task, rounds=[], labels_loaded=False,
                 branch_receipts=[dict(question_id="q1", modality="attribute")]))
            status, missing = load_case(
                task,
                SimpleNamespace(root=root, replay=Path(temp) / "replay"),
                None,
                None,
                Counter(),
            )
            self.assertEqual(status, "pending")
            self.assertIn("initial.json", missing)
            self.assertEqual(len(missing), 2)


if __name__ == "__main__":
    unittest.main()
