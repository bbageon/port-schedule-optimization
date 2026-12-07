"""Check shared rollouts, the handoff to weekly evaluation and incomplete paired results."""
from contextlib import chdir
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

scripts = Path(__file__).resolve().parents[1] / "scripts/v7"
sys.path.insert(0, str(scripts))
import after_ship_margin as campaign

if campaign.FROZEN.exists():
    with chdir(Path.cwd()):
        import group_dispatch_week as week


@unittest.skipUnless(campaign.FROZEN.exists(), "requires the frozen ES replay checkout")
class WeekPilotTests(unittest.TestCase):
    def test_queue_shares_first_generation_then_only_runs_week(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(training=[101, 102, 103], group_size=32)
            with (patch.object(week, "ROOT", root / "pilot"), patch.object(campaign, "ROOT", root),
                  patch.object(week, "register", return_value=plan),
                  patch.object(campaign, "predecessor", side_effect=[False, True]),
                  patch.object(week.time, "sleep") as sleep, patch.object(week, "launch") as launch,
                  patch.object(week, "summarize") as summarize):
                week.queue(2, "cuda-python")
            sleep.assert_called_once_with(60)
            commands = [call.args[0] for call in launch.call_args_list]
            samples = [tuple(c[-4:]) for c in commands if "job" in c]
            self.assertEqual(len(samples), 96)
            self.assertEqual(set(samples), {("grpo", "0", str(s), str(i)) for s in plan["training"] for i in range(32)})
            self.assertEqual([c[-1] for c in commands if "fit" in c], ["grpo", "gspo"])
            self.assertEqual({c[-1] for c in commands if "evaluate" in c}, set(week.ARMS))
            self.assertEqual(len(commands), 104)
            summarize.assert_called_once_with(plan)
            self.assertEqual(campaign.read(root / "pilot/queue.json")["stage"], "complete")

    def test_week_is_paired_and_unfinished_arms_have_no_rank(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(week, "OUT", Path(tmp)):
            plan = dict(test=dict(sha256="week"))
            for arm in week.ARMS:
                campaign.save(week.OUT / f"week-{arm}.json", dict(manifest="week",
                    registration=week.registration_id(plan), trucks=10, ships=1, truck_minutes=200.,
                    ship_minutes=60., weighted=4220. if arm != "grpo" else 4177.8, complete=arm != "gspo"))
            week.summarize(plan)
            differences = campaign.read(week.OUT / "comparison.json")["differences"]
            self.assertAlmostEqual(differences["grpo"]["es1"]["cost_pct"], -1.)
            self.assertIsNone(differences["grpo"]["gspo"])
            self.assertTrue(all(v is None for v in differences["gspo"].values()))
            path = week.OUT / "week-es16.json"
            campaign.save(path, dict(campaign.read(path), manifest="another input"))
            with self.assertRaisesRegex(ValueError, "different registrations"):
                week.summarize(plan)
