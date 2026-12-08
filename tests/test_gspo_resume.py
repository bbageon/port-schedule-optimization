from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v7"))
import train_gspo16 as launcher


class ResumeTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        self.c = SimpleNamespace(ROOT=root / "cache/long", CACHE=root / "cache", OUT=root / "long", REPO=root,
                                 REG=root / "long/registration.json")
        scripts = root / "scripts"
        scripts.mkdir()
        (scripts / "group_dispatch_week.py").write_bytes(b"pilot implementation")
        net = torch.nn.Linear(1, 1)
        adam = torch.optim.Adam(net.parameters(), lr=0.0003)
        net(torch.ones(1)).sum().backward()
        adam.step()

        def restore(path, *, device):
            data = torch.load(path, map_location=device, weights_only=True)
            net.load_state_dict(data["state_dict"])
            return net, None, data

        self.engine = SimpleNamespace(campaign=self.c, gt=SimpleNamespace(torch=torch), SCRIPTS=scripts,
            ct=SimpleNamespace(est=SimpleNamespace(restore=restore, policy_params=lambda net: net.parameters())))
        self.cfg = dict(training=[[10, 11], [20, 21]], generations=2, start_sha256="start", frozen="commit",
            score="cost", seed=2, group_size=2, centers_per_generation=2, lr=.0003, epochs=2, clip=.02,
            reference_kl=0, manifests={"10": "a", "11": "b"}, methods=["gspo"],
            code={"ship_margin_es.py": launcher.VERDICT_CHANGE[1], "gspo16.py": "runner", "training.py": "fit"})
        launcher.save(self.c.REG, self.cfg)
        self.reports = root / "outputs/reports/yr332_group_dispatch"
        old = deepcopy(self.cfg)
        old["code"].pop("gspo16.py")
        old["code"].update({"ship_margin_es.py": launcher.VERDICT_CHANGE[0], "group_dispatch_reserved.py": "eval"})
        old["methods"].append("grpo")
        self.base = self.reports / "registration.json"
        launcher.save(self.base, old)
        self.week = self.reports / "week-pilot"
        plan = dict(training=[10, 11], generation=1, group_size=2, shared_samples=True, model_sha256="start",
            arms=["gspo", "grpo"], original_registration=launcher.sha(self.base),
            sources={"group_dispatch_week.py": launcher.sha(scripts / "group_dispatch_week.py")})
        launcher.save(self.week / "registration.json", plan)
        self.pilot = self.c.CACHE / "group-dispatch/week-pilot/gspo.pt"
        self.pilot.parent.mkdir(parents=True)
        self.data = dict(arm="gspo", group_optimizer=adam.state_dict(), state_dict=net.state_dict(),
                         parent_sha256="start", group_stats=[{}, {}], registration=launcher.sha(self.base))
        torch.save(self.data, self.pilot)
        plan_id = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.fit = self.week / "fit-gspo.json"
        launcher.save(self.fit, dict(sha256=launcher.sha(self.pilot), registration=plan_id,
                                     epochs=[{}, {}], runs=4, decisions=30, unfinished=0))
        self.model = self.c.ROOT / "gspo/theta-01.pt"
        self.receipt = self.c.OUT / "gspo/g00.json"

    def resume(self, *, inspect=False):
        return launcher.resume(self.engine, self.cfg, 1, inspect=inspect)

    def test_import_preserves_optimizer_and_local_chain_wins_on_restart(self):
        self.assertEqual(self.resume(inspect=True), 1)
        self.assertFalse(self.model.exists())
        with patch.object(launcher, "controls", side_effect=RuntimeError("interrupted")):
            with self.assertRaises(RuntimeError):
                self.resume()
        self.assertFalse(self.receipt.exists())
        with patch.object(launcher, "controls") as controls:
            self.assertEqual(self.resume(), 1)
            self.assertEqual(launcher.sha(self.model), launcher.sha(self.pilot))
            self.assertEqual(launcher.read(self.receipt)["source_registration"], launcher.sha(self.base))
            self.pilot.unlink()
            self.assertEqual(self.resume(), 1)
            controls.assert_called_once_with(self.engine, self.cfg, 0, 1)

    def test_reject_different_update_but_allow_different_future_schedules(self):
        for key, value in (("lr", .002), ("seed", 5), ("start_sha256", "other"), ("methods", ["grpo"]),
                           ("training", [[11, 10], [20, 21]]), ("manifests", {"10": "other", "11": "b"}),
                           ("code", dict(self.cfg["code"], **{"ship_margin_es.py": "untested"}))):
            with self.subTest(key=key), patch.dict(self.cfg, {key: value}):
                self.assertEqual(self.resume(inspect=True), 0)
        self.cfg["training"][1] = [77, 99]
        self.assertEqual(self.resume(inspect=True), 1)

    def test_interrupted_after_copy_reuses_the_published_model(self):
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(self.pilot.read_bytes())
        with patch.object(launcher, "controls"), patch.object(launcher.shutil, "copyfile") as copy:
            self.assertEqual(self.resume(), 1)
            copy.assert_not_called()
        self.assertTrue(self.receipt.exists())

    def test_native_checkpoint_with_missing_receipt_is_recovered(self):
        self.model.parent.mkdir(parents=True)
        torch.save(dict(self.data, registration=launcher.sha(self.c.REG)), self.model)
        with patch.object(launcher, "controls"), patch.object(launcher, "pilot") as lookup:
            self.assertEqual(self.resume(), 1)
            lookup.assert_not_called()
        self.assertEqual(launcher.read(self.receipt)["recovered_checkpoint"], self.model.name)
        self.assertEqual(self.resume(inspect=True), 1)

    def test_resume_after_two_updates_keeps_the_newest_native_model(self):
        with patch.object(launcher, "controls"):
            self.resume()
        second = self.model.with_name("theta-02.pt")
        torch.save(dict(self.data, registration=launcher.sha(self.c.REG), parent_sha256=launcher.sha(self.model)), second)
        with patch.object(launcher, "controls") as controls, patch.object(launcher, "pilot") as lookup:
            self.assertEqual(self.resume(), 2)
            self.assertEqual(self.resume(), 2)
            controls.assert_called_once_with(self.engine, self.cfg, 1, 1)
            lookup.assert_not_called()
        self.model.write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Invalid saved generation"):
            self.resume()

    def test_invalid_evidence_never_publishes_a_receipt(self):
        torch.save(dict(self.data, group_optimizer={}), self.pilot)
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            self.resume()
        launcher.save(self.fit, dict(launcher.read(self.fit), sha256=launcher.sha(self.pilot)))
        with self.assertRaisesRegex(ValueError, "training state"):
            self.resume()
        self.assertFalse(self.receipt.exists())

    def test_gap_in_local_chain_stops_before_training(self):
        self.model.parent.mkdir(parents=True)
        self.model.with_name("theta-02.pt").write_bytes(b"later model")
        with self.assertRaisesRegex(ValueError, "Missing generation 1"):
            self.resume()


if __name__ == "__main__":
    unittest.main()
