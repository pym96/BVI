import csv
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from check_data import inspect
from paper_results import GROUPS, archived, summarize


def cli(script, *args):
    return subprocess.run([sys.executable, str(ROOT / "tools" / script), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT)


class ReleaseTests(unittest.TestCase):
    def test_complete_archived_cohorts_and_headlines(self):
        with (ROOT / "reference/scene_metrics.csv").open() as stream:
            counts = Counter(r["experiment"] for r in csv.DictReader(stream))
        self.assertEqual(len(counts), 21)
        for name, n in counts.items():
            self.assertEqual(n, 13)
            self.assertEqual(len(summarize(archived(name), GROUPS["All scenes"])), 3)
        for name, lpips in [("bvi_main", .260), ("replacement", .267), ("ms_4m_1_2", .329),
                            ("branch_gt", .379), ("shared_image", .261), ("fixed_residual", .265),
                            ("refitted_base", .354), ("original_combined", .264), ("ms_10m_4_4", .307)]:
            self.assertEqual(round(summarize(archived(name), GROUPS["All scenes"])[2], 3), lpips)

    def test_compare_fresh_and_reject_missing_or_nonfinite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "bicycle"
            folder.mkdir()
            args = ("bvi_main", "--scene", "bicycle", "--run-root", tmp)
            self.assertNotEqual(cli("paper_results.py", *args).returncode, 0)
            row = dict(archived("bvi_main")["bicycle"])
            for lpips, ok in [(row["LPIPS"], True), ("nan", False)]:
                (folder / "results.json").write_text(json.dumps({"ours_30000": dict(row, LPIPS=lpips)}))
                r = cli("paper_results.py", *args)
                self.assertEqual(r.returncode == 0, ok, r.stderr)
                if ok:
                    self.assertIn("+0.0000", r.stdout)

    def test_cost_and_size_are_equal_scene_means(self):
        with (ROOT / "reference/model_size.csv").open() as f:
            size = list(csv.DictReader(f))
        for method, expected in [("bvi_main",805.0),("ms_4m_4_4",702.9),("ms_10m_4_4",902.3)]:
            self.assertAlmostEqual(mean(int(r["checkpoint_bytes"])/2**20 for r in size if r["method"]==method), expected, places=1)
        with (ROOT / "reference/image_cost.csv").open() as f:
            cost = list(csv.DictReader(f))
        for method, expected in [("bvi",13.46),("ms",97.19)]:
            rows = [r for r in cost if r["method"]==method]
            self.assertEqual(sum(int(r["views"]) for r in rows),378)
            self.assertEqual(round(mean(float(r["fps"]) for r in rows),2),expected)

    def test_preflight_needs_rgb_and_matched_colmap_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(len(inspect(root)[0]), 3)
            (root / "images").mkdir()
            (root / "images/view.PNG").touch()
            s = root / "sparse/0"
            s.mkdir(parents=True)
            for filename in ["cameras.bin","images.txt","points3D.ply"]:
                (s / filename).touch()
            self.assertTrue(inspect(root)[0])
            (s / "images.bin").touch()
            self.assertFalse(inspect(root)[0])
            self.assertTrue(inspect(root)[1])

    def test_every_recipe_plans_without_gpu(self):
        flags = ["--scene","bicycle","--dataset-root","/datasets","--run-root","/output","--dry-run"]
        manifest = json.loads((ROOT / "configs/paper_experiments.json").read_text())
        for name in manifest["experiments"]:
            extra = ["--source-run-root","/source"] if name == "fixed_mesh_absolute" else []
            result = cli("run_experiment.py", name, *flags, *extra)
            self.assertEqual(result.returncode, 0, result.stderr)
        for control in ("fixed-pair","sh-refit","paths","frozen-ms","image-cost"):
            ms = ["--ms-repo","/mesh"] if control == "frozen-ms" else []
            r = cli("run_control.py", control, *flags, "--source-run-root","/source", *ms)
            self.assertEqual(r.returncode,0,r.stderr)
        r = cli("run_ms.py","--ms-repo","/mesh","--protocol","4_4","--budget","10",*flags)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn("--max_points 10000000",r.stdout)
        self.assertIn("--render_scaling 4",r.stdout)
