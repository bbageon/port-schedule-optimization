"""The short pilot uses one shared four-worker lane before the ES16 checkpoint is available."""
from contextlib import chdir
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v7"))
import after_ship_margin as campaign

if campaign.FROZEN.exists():
    with chdir(Path.cwd()):
        import group_dispatch_week_parallel as parallel


@unittest.skipUnless(campaign.FROZEN.exists(), "requires the frozen ES replay checkout")
class ParallelWeekTest(unittest.TestCase):
    def test_early_jobs_finish_before_es16_is_released(self):
        wk = parallel.week
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(training=[11, 12, 13], group_size=32)
            calls = []
            def launch(cmd, log):
                calls.append(cmd[4:])
            def ready():
                self.assertIn(["early comparison"], calls)
                self.assertNotIn(["evaluate", "es16"], calls)
                return True
            with (patch.object(wk, "ROOT", root / "week"), patch.object(campaign, "ROOT", root),
                  patch.object(wk, "register", return_value=plan), patch.object(wk, "model"),
                  patch.object(wk, "read", return_value=dict(passed=True, complete=True)),
                  patch.object(wk, "launch", side_effect=launch),
                  patch.object(parallel, "early_report", side_effect=lambda p: calls.append(["early comparison"])),
                  patch.object(parallel, "final_es_ready", side_effect=ready),
                  patch.object(wk, "summarize") as final):
                parallel.run("cuda-python")
            samples = [tuple(cmd) for cmd in calls if cmd[0] == "job"]
            self.assertEqual(len(samples), 96)
            self.assertEqual(len(set(samples)), 96)
            self.assertEqual([c for c in calls if c[0] == "fit"], [["fit", "grpo"], ["fit", "gspo"]])
            self.assertEqual(sum(c[0] == "evaluate" for c in calls), 6)
            self.assertEqual(calls[-1], ["evaluate", "es16"])
            self.assertEqual(campaign.read(root / "week/queue.json")["workers"], 4)
            final.assert_called_once_with(plan)

    def test_es16_waits_for_matching_completed_development_replay(self):
        wk = parallel.week
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "theta.pt"
            model.write_bytes(b"checkpoint")
            registry = root / "registration.json"
            campaign.save(registry, dict(development_sha256="dev"))
            with (patch.object(campaign, "CT", root), patch.object(campaign, "BASE", root),
                  patch.object(campaign, "REG", registry), patch.object(wk, "model", return_value=model)):
                self.assertFalse(parallel.final_es_ready())
                campaign.save(root / "evaluation/es.json", dict(complete=True))
                config = root / "test/es/configuration.json"
                for month in ("other", "dev"):
                    campaign.save(config, dict(checkpoint_sha256=campaign.sha(model), manifest_sha256=month))
                    if month == "other":
                        with self.assertRaises(ValueError):
                            parallel.final_es_ready()
                    else:
                        self.assertTrue(parallel.final_es_ready())
