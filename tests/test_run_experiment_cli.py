import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "tools" / "run_experiment.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def commands(result: subprocess.CompletedProcess[str]) -> list[list[str]]:
    parsed = []
    for line in result.stdout.splitlines():
        _, command = line.split("] ", 1)
        parsed.append(shlex.split(command))
    return parsed


class RunExperimentCliTest(unittest.TestCase):
    def base_args(self, experiment: str, scene: str) -> tuple[str, ...]:
        return (
            experiment,
            "--dataset-root",
            "/datasets",
            "--run-root",
            "/outputs/run",
            "--scene",
            scene,
            "--dry-run",
        )

    def test_main_plan_separates_scene_train_args_from_render(self) -> None:
        result = run_cli(*self.base_args("bvi_main", "room"))

        self.assertEqual(result.returncode, 0, result.stderr)
        plan = commands(result)
        self.assertEqual([Path(command[1]).name for command in plan], [
            "train.py",
            "render.py",
            "metrics.py",
        ])
        self.assertIn("--indoor", plan[0])
        self.assertNotIn("--indoor", plan[1])
        self.assertEqual(plan[0][plan[0].index("--render_scale") + 1], "1")
        self.assertEqual(plan[1][plan[1].index("--render_scale") + 1], "2")
        self.assertEqual(
            plan[0][plan[0].index("--texture_query_mode") + 1],
            "dense",
        )
        self.assertEqual(plan[0][plan[0].index("--texture_limit") + 1], "1")
        self.assertEqual(
            plan[0][plan[0].index("--texture_candidate_mode") + 1],
            "max_alpha_transmittance",
        )
        self.assertEqual(
            plan[0][plan[0].index("--texture_loss_target") + 1],
            "residual",
        )
        self.assertEqual(
            plan[0][plan[0].index("--image_loss_weight") + 1],
            "1",
        )
        self.assertEqual(
            plan[2][plan[2].index("--method_filter") + 1],
            "ours_30000",
        )

    def test_main_manifest_expands_to_exactly_thirteen_scene_lifecycles(self) -> None:
        result = run_cli(
            "bvi_main",
            "--dataset-root",
            "/datasets",
            "--run-root",
            "/outputs/run",
            "--dry-run",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 13 * 3)
        train_lines = [line for line in lines if ":train]" in line]
        self.assertEqual(
            [line.split(":", 1)[0].removeprefix("[") for line in train_lines],
            [
                "truck",
                "train",
                "drjohnson",
                "playroom",
                "bicycle",
                "flowers",
                "garden",
                "stump",
                "treehill",
                "room",
                "counter",
                "kitchen",
                "bonsai",
            ],
        )

    def test_every_bundled_experiment_builds_a_plan(self) -> None:
        catalog = json.loads(
            (REPO_ROOT / "configs" / "paper_experiments.json").read_text(
                encoding="utf-8"
            )
        )
        for experiment in catalog["experiments"]:
            with self.subTest(experiment=experiment):
                args = list(self.base_args(experiment, "garden"))
                if experiment == "fixed_mesh_absolute":
                    args.extend(("--source-run-root", "/outputs/bvi"))
                result = run_cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotEqual(result.stdout, "")

    def test_sparse_anchor_is_render_only_and_uses_an_exact_method_tag(self) -> None:
        result = run_cli(*self.base_args("ab1_sparse_anchor_render", "garden"))

        self.assertEqual(result.returncode, 0, result.stderr)
        plan = commands(result)
        self.assertEqual([Path(command[1]).name for command in plan], [
            "render.py",
            "metrics.py",
        ])
        self.assertIn("--render_texture_query_mode_override", plan[0])
        self.assertEqual(
            plan[1][plan[1].index("--method_filter") + 1],
            "ours_30000_sparse_anchor_3vc",
        )

    def test_fixed_mesh_plan_uses_per_scene_source_checkpoint(self) -> None:
        result = run_cli(
            *self.base_args("fixed_mesh_absolute", "truck"),
            "--source-run-root",
            "/outputs/bvi",
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        plan = commands(result)
        self.assertEqual([Path(command[1]).name for command in plan], [
            "train_fixed_mesh_absolute.py",
            "render_fixed_mesh_absolute.py",
            "metrics.py",
        ])
        self.assertEqual(
            plan[0][plan[0].index("--source_model_path") + 1],
            "/outputs/bvi/truck",
        )
        self.assertEqual(
            plan[2][plan[2].index("--method_filter") + 1],
            "ours_30000_fixed_mesh_absolute_r2",
        )

    def test_unknown_scene_fails_before_building_commands(self) -> None:
        result = run_cli(*self.base_args("bvi_main", "unknown"))

        self.assertEqual(result.returncode, 2)
        self.assertIn("unknown --scene value", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_stage_override_must_follow_lifecycle_order(self) -> None:
        result = run_cli(
            *self.base_args("bvi_main", "garden"),
            "--stages",
            "metrics",
            "render",
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("lifecycle order", result.stderr)

    def test_catalog_cannot_override_runner_owned_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            catalog = root / "catalog.json"
            scenes = root / "scenes.json"
            catalog.write_text(
                json.dumps(
                    {
                        "experiments": {
                            "bad": {
                                "workflow": "bvi",
                                "render_mode": "combined",
                                "train_args": ["--render_scale", "8"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            scenes.write_text(
                json.dumps(
                    {
                        "scenes": [
                            {
                                "name": "scene",
                                "source": "scene",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            result = run_cli(
                "bad",
                "--catalog",
                str(catalog),
                "--scenes-file",
                str(scenes),
                "--dataset-root",
                str(root),
                "--run-root",
                str(root / "outputs"),
                "--dry-run",
            )

        self.assertEqual(result.returncode, 2)
        self.assertIn("runner-owned option", result.stderr)

    def test_preflight_reports_all_missing_scenes_before_execution(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = run_cli(
                "bvi_main",
                "--dataset-root",
                str(root),
                "--run-root",
                str(root / "outputs"),
                "--scene",
                "truck",
                "--scene",
                "garden",
            )

        self.assertEqual(result.returncode, 2)
        self.assertIn("truck: missing", result.stderr)
        self.assertIn("garden: missing", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
