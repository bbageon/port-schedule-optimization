"""Reference gradients and the dependency barrier for the paired group-policy experiment."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

scripts = Path(__file__).resolve().parents[1] / "scripts/v7"
sys.path.insert(0, str(scripts))
import after_ship_margin as campaign
sys.path.insert(0, str(campaign.FROZEN / "src"))
import group_dispatch_objective as obj


class GroupDispatchChecks(unittest.TestCase):
    def test_streamed_updates_match_full_trajectory_autograd(self):
        # Both signs, unequal lengths, clipping inside chunks, and sequence means spanning chunks.
        offsets = [[0.06, -0.04, 0.01], [-0.09, 0.06], [0.08, 0.09]]
        episodes = [(i, len(v), a) for i, (v, a) in enumerate(zip(offsets, [1., -0.75, 0.5]))]
        def ratios(net, idx):
            for part in torch.tensor(offsets[idx], dtype=torch.float64).split(1):
                yield part + net.weight.flatten()
        for method in ("grpo", "gspo"):
            net = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
            net.weight.data.zero_()
            expected = torch.zeros((), dtype=torch.float64, requires_grad=True)
            gains = []
            for idx, _, adv in episodes:
                lr = torch.tensor(offsets[idx], dtype=torch.float64) + expected
                ratio = (lr.mean() if method == "gspo" else lr).exp()
                gains.append(torch.minimum(ratio*adv, ratio.clamp(.98, 1.02)*adv).mean())
            gradient, = torch.autograd.grad(torch.stack(gains).mean(), expected)
            with patch.object(obj, "log_ratios", side_effect=ratios):
                opt = torch.optim.SGD(net.parameters(), lr=0.1)
                record = obj.fit_epoch(net, opt, episodes, method, 0.02, check_behavior=False)
            self.assertAlmostEqual(net.weight.item(), 0.1*gradient.item(), places=12)
            self.assertAlmostEqual(record["gain"], torch.stack(gains).mean().item(), places=12)

    def test_cheaper_gets_positive_advantage_and_ties_have_no_signal(self):
        self.assertEqual(obj.advantages([20., 10.]), [-1., 1.])
        self.assertEqual(obj.advantages([10., 10.]), [0., 0.])

    def test_ct_dependency_waits_for_summary_and_required_reserved_results(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(campaign, "CT", Path(tmp)):
            base = Path(tmp)
            self.assertFalse(campaign.predecessor())
            (base / "check.json").write_text(json.dumps(dict(passed=False, complete=True)))
            with self.assertRaises(RuntimeError):
                campaign.predecessor()
            (base / "check.json").write_text(json.dumps(dict(passed=True, complete=True)))
            (base / "development-gate.json").write_text(json.dumps(dict(both_shorter=True)))
            (base / "summary.json").write_text(json.dumps(dict(development_month={})))
            self.assertFalse(campaign.predecessor())

    def test_only_matching_completed_es_releases_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = root / "registration.json"
            write = campaign.save
            write(reg, dict(development_sha256="month"))
            write(root / "check.json", dict(passed=True, complete=True))
            write(root / "development-gate.json", dict(both_shorter=False))
            write(root / "summary.json", dict(development_month={}))
            write(root / "evaluation/es.json", dict(complete=True))
            model = root / "models/theta-16.pt"
            model.parent.mkdir()
            model.write_bytes(b"model")
            digest = campaign.sha(model)
            write(root / "generations/g15.json", dict(checkpoint_sha256=digest))
            config = root / "test/es/configuration.json"
            with patch.object(campaign, "CT", root), patch.object(campaign, "BASE", root), patch.object(campaign, "REG", reg):
                write(config, dict(checkpoint_sha256=digest, manifest_sha256="another month"))
                with self.assertRaises(ValueError):
                    campaign.predecessor()
                write(config, dict(checkpoint_sha256=digest, manifest_sha256="month"))
                self.assertTrue(campaign.predecessor())
