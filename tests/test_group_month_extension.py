import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v7"))
import group_month_extension as ext


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name)
        for key, value in dict(REPO=repo, ROOT=repo / "cache/extension", OUT=repo / "reports/extension").items():
            self.enterContext(patch.object(ext, key, value))
        self.cfg = dict(generations=16, group_size=32, lr=.0003, epochs=2, clip=.02,
                        reference_kl=0, score="truck + 67 * ship", seed=50, development_sha256="test", frozen="sha")
        for arm in ext.ARMS:
            reports, models = ext.source_files(arm)
            reg = reports / "registration.json"
            ext.save(reg, self.cfg)
            models.mkdir(parents=True)
            for g in (15, 16):
                (models / f"theta-{g}.pt").write_bytes(f"{arm}-{g}".encode())
            train = dict(parent_sha256=ext.sha(models / "theta-15.pt"), model_sha256=ext.sha(models / "theta-16.pt"),
                         registration=ext.sha(reg))
            ext.save(reports / arm / "g15.json", train)
            dev = dict(development=dict(model=train["model_sha256"], manifest="test", registration=train["registration"],
                                        sampling_seed=None, trucks=10, ships=2, complete=True))
            reserved = dict(stage="not opened")
            ext.save(reports / arm / "development.json", dev)
            ext.save(reports / arm / "reserved.json", reserved)
            ext.save(reports / "summary.json", dict(development=dev, reserved=reserved))
        months = []
        for seed in (100, 200):
            path = ext.ROOT / "inputs" / str(seed) / "input.json"
            ext.save(path, dict(sha256=str(seed)))
            months.append(dict(seed=seed, sha256=str(seed), info_sha256=ext.sha(path)))
        ext.save(ext.OUT / "months.json", dict(months=months))
        ext.save(ext.OUT / "plan.json", ext.protocol())

    def engine(self, arm):
        reports, _ = ext.source_files(arm)
        ct = SimpleNamespace(START=Path("old"))
        campaign = SimpleNamespace(REG=reports / "registration.json", verified=lambda: self.cfg)
        gt = SimpleNamespace(ct=ct, torch=Mock(), model_at=lambda d, i: d / f"theta-{i:02}.pt" if i else ct.START)
        return SimpleNamespace(campaign=campaign, gt=gt, ct=ct)

    def configure(self, arm):
        engine = self.engine(arm)
        with patch.object(ext.importlib, "import_module", return_value=engine), patch.object(ext, "training_state") as check:
            _, cfg = ext.configure(arm, register=True)
            check.assert_called_once()
        return engine, cfg

    def test_each_arm_uses_its_own_evaluated_model_and_same_new_months(self):
        for arm in ext.ARMS:
            engine, cfg = self.configure(arm)
            _, models = ext.source_files(arm)
            self.assertEqual(engine.gt.model_at(ext.ROOT / arm, 0), models / "theta-16.pt")
            self.assertEqual(engine.gt.model_at(ext.ROOT / arm, 1), ext.ROOT / arm / "theta-01.pt")
            self.assertEqual(cfg["training"], [[100], [200]])
            self.assertEqual(cfg["group_size"], 32)
            self.assertEqual(cfg["development_sha256"], "test")
            self.assertEqual(engine.campaign.REG, ext.OUT / arm / "registration.json")

    def test_cannot_launch_from_unfinished_evaluation_or_replaced_parent(self):
        arm = "grpo"
        reports, models = ext.source_files(arm)
        summary = reports / "summary.json"
        result = ext.read(summary)
        summary.unlink()
        with self.assertRaisesRegex(RuntimeError, "waiting"):
            self.configure(arm)
        ext.save(summary, result)
        (models / "theta-16.pt").write_bytes(b"unrelated policy")
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.configure(arm)

    def test_changed_training_input_rejected(self):
        ext.save(ext.ROOT / "inputs/100/input.json", dict(sha256="unregistered"))
        with self.assertRaisesRegex(ValueError, "Training month changed"):
            self.configure("gspo")

    def test_each_month_updates_then_evaluates_and_skips_saved_updates(self):
        engine, cfg = self.configure("grpo")
        done, calls = {0}, []
        def child(python, cmd, arm, i, *slot):
            calls.append((cmd, i, slot))
            if cmd == "fit":
                done.add(i)
        with (patch.object(ext, "configure", return_value=(engine, cfg)),
              patch.object(ext, "completed", side_effect=lambda e, c, a, i: i in done),
              patch.object(ext, "run_child", side_effect=child), patch.object(ext, "evaluate") as evaluate):
            ext.run_arm("grpo", 1, "gpu")
            self.assertEqual([i.args[-1] for i in evaluate.call_args_list], [0, 1])
            self.assertEqual(calls, [("sample", 1, (s,)) for s in range(32)] + [("fit", 1, ())])

    def test_recovers_checkpoint_written_before_generation_receipt(self):
        arm = "gspo"
        engine, cfg = self.configure(arm)
        directory = ext.ROOT / arm
        directory.mkdir(parents=True)
        model = directory / "theta-01.pt"
        model.write_bytes(b"updated")
        with patch.object(ext, "training_state", return_value=[{}, {}]):
            self.assertTrue(ext.completed(engine, cfg, arm, 0))
            self.assertTrue(ext.read(ext.OUT / arm / "g00.json")["recovered_after_update"])
            self.assertTrue(ext.completed(engine, cfg, arm, 0))
            model.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Invalid continuation receipt"):
                ext.completed(engine, cfg, arm, 0)

    def test_queue_waits_for_both_final_results(self):
        with (patch.object(ext, "source_ready", side_effect=[True, False, True, True]),
              patch.object(ext.time, "sleep") as sleep, patch.object(ext.subprocess, "run") as run):
            ext.queue(4, "gpu")
            sleep.assert_called_once()
            self.assertEqual([c.args[0][4:6] for c in run.call_args_list],
                             [["prepare"], ["train", "grpo"], ["train", "gspo"]])
            self.assertEqual(ext.read(ext.ROOT / "queue.json")["stage"], "complete")
