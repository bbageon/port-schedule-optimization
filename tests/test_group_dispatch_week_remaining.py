from contextlib import chdir
from pathlib import Path
import sys
import tempfile
from threading import Barrier, Event
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/v7"))
import after_ship_margin as campaign
if campaign.FROZEN.exists():
    with chdir(Path.cwd()):
        import group_dispatch_week_remaining as scheduler


@unittest.skipUnless(campaign.FROZEN.exists(), "requires frozen ES replay")
class CapacityTests(unittest.TestCase):
    def test_release_requires_last_training_wave_and_both_validations(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(campaign, "CT", Path(tmp)):
            root = Path(tmp)
            campaign.save(root / "inputs.json", dict(validation=[1, 2]))
            self.assertFalse(scheduler.es_training_released())
            for path in ("generations/g15.json", "runs/1-final-16.json"):
                campaign.save(root / path, {})
                self.assertFalse(scheduler.es_training_released())
            campaign.save(root / "runs/2-final-16.json", {})
            self.assertTrue(scheduler.es_training_released())

    def test_adopts_fit_and_obeys_stage_dependencies(self):
        wk = scheduler.week
        entrants, released, gspo_fit = Barrier(4, timeout=5), Event(), Event()
        calls = []
        def gpu_finish():
            entrants.wait()
            released.set()
        def launch(cmd, log):
            verb, arm = cmd[-2:]
            calls.append((verb, arm))
            if arm in ("rule", "start", "es1"):
                entrants.wait()
            if verb == "fit":
                self.assertEqual(arm, "gspo")
                gspo_fit.set()
            if (verb, arm) == ("evaluate", "gspo"):
                self.assertTrue(gspo_fit.is_set())
            if arm == "es16":
                self.assertTrue(released.is_set())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            campaign.save(root / "reg.json", dict(original_registration="registered", sources={}))
            with (patch.object(wk, "ROOT", root), patch.object(campaign, "ROOT", root),
                  patch.object(wk, "OUT", root), patch.object(wk, "REG", root / "reg.json"),
                  patch.object(wk, "sha", return_value="registered"), patch.object(wk, "model"),
                  patch.object(scheduler, "es_training_released", side_effect=released.is_set),
                  patch.object(scheduler.parallel, "final_es_ready", return_value=True),
                  patch.object(wk, "launch", side_effect=launch), patch.object(wk, "summarize") as final,
                  patch.object(scheduler.parallel, "early_report") as early):
                scheduler.run("gpu", "grpo", gpu_finish, 123)
            self.assertCountEqual(calls, [("evaluate", arm) for arm in wk.ARMS] + [("fit", "gspo")])
            self.assertEqual(campaign.read(root / "queue.json")["stage"], "complete")
            early.assert_called_once()
            final.assert_called_once()
