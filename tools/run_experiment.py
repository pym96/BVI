#!/usr/bin/env python3
"""Run scene-manifest experiments without dataset-specific shell launchers."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG = REPO_ROOT / "configs" / "paper_experiments.json"
DEFAULT_SCENES = REPO_ROOT / "configs" / "paper_scenes.json"
STAGES = ("train", "render", "metrics")
ARG_LIST_FIELDS = ("train_args", "render_args", "metrics_args")

TRAIN_OPTIONS_OWNED_BY_RUNNER = {
    "-s",
    "--source_path",
    "-m",
    "--model_path",
    "--scene_name",
    "--render_mode",
    "--render_scale",
    "--iterations",
    "--source_model_path",
    "--source_iteration",
    "--quiet",
    "--eval",
}
RENDER_OPTIONS_OWNED_BY_RUNNER = {
    "-s",
    "--source_path",
    "-m",
    "--model_path",
    "--iteration",
    "--render_mode",
    "--render_scale",
    "--render_tag",
    "--skip_train",
    "--skip_test",
    "--quiet",
    "--eval",
}
METRICS_OPTIONS_OWNED_BY_RUNNER = {
    "-m",
    "--model_paths",
    "--method_filter",
}


class ConfigError(ValueError):
    """Raised when a manifest or experiment catalog violates the CLI contract."""


@dataclass(frozen=True)
class SceneSpec:
    name: str
    source: str
    train_args: tuple[str, ...] = ()
    render_args: tuple[str, ...] = ()
    metrics_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    workflow: str
    iteration: int
    source_iteration: int
    train_scale: int
    render_scale: int
    render_mode: str | None
    render_tag: str
    stages: tuple[str, ...]
    train_args: tuple[str, ...]
    render_args: tuple[str, ...]
    metrics_args: tuple[str, ...]


@dataclass(frozen=True)
class PlannedCommand:
    scene: str
    stage: str
    argv: tuple[str, ...]


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError as exc:
        raise ConfigError(f"configuration file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"{path} must contain a JSON object")
    return payload


def _string_list(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{field} must be a JSON list of strings")
    return tuple(value)


def _positive_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{field} must be a positive integer")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ConfigError(f"{field} must be a nonnegative integer")
    return value


def _checkpoint_iteration(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value == 0 or value < -1:
        raise ConfigError(f"{field} must be -1 (latest) or a positive integer")
    return value


def _option_name(token: str) -> str:
    return token.split("=", 1)[0]


def _reject_owned_options(
    args: Sequence[str],
    owned_options: set[str],
    field: str,
) -> None:
    conflicts = sorted(
        {
            _option_name(token)
            for token in args
            if token.startswith("-") and _option_name(token) in owned_options
        }
    )
    if conflicts:
        names = ", ".join(conflicts)
        raise ConfigError(
            f"{field} contains runner-owned option(s): {names}. "
            "Use the manifest/catalog fields or top-level CLI options instead."
        )


def _reject_duplicate_options(args: Sequence[str], field: str) -> None:
    option_names = [
        _option_name(token)
        for token in args
        if token.startswith("-") and not token[1:].replace(".", "", 1).isdigit()
    ]
    duplicates = sorted(
        {name for name in option_names if option_names.count(name) > 1}
    )
    if duplicates:
        raise ConfigError(
            f"{field} contains duplicate option(s): {', '.join(duplicates)}"
        )


def load_scenes(path: Path) -> tuple[SceneSpec, ...]:
    payload = _read_json(path)
    raw_scenes = payload.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ConfigError(f"{path}: 'scenes' must be a non-empty JSON list")

    scenes: list[SceneSpec] = []
    seen_names: set[str] = set()
    allowed_fields = {"name", "source", *ARG_LIST_FIELDS}
    for index, raw_scene in enumerate(raw_scenes):
        field = f"{path}: scenes[{index}]"
        if not isinstance(raw_scene, dict):
            raise ConfigError(f"{field} must be a JSON object")
        unknown = sorted(set(raw_scene) - allowed_fields)
        if unknown:
            raise ConfigError(f"{field} has unknown field(s): {', '.join(unknown)}")

        name = raw_scene.get("name")
        source = raw_scene.get("source")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ConfigError(f"{field}.name must be a single safe path component")
        if name in {".", ".."}:
            raise ConfigError(f"{field}.name cannot be '.' or '..'")
        if name in seen_names:
            raise ConfigError(f"{path}: duplicate scene name: {name}")
        if not isinstance(source, str) or not source:
            raise ConfigError(f"{field}.source must be a non-empty string")

        scene = SceneSpec(
            name=name,
            source=source,
            train_args=_string_list(raw_scene.get("train_args"), f"{field}.train_args"),
            render_args=_string_list(raw_scene.get("render_args"), f"{field}.render_args"),
            metrics_args=_string_list(raw_scene.get("metrics_args"), f"{field}.metrics_args"),
        )
        _reject_owned_options(
            scene.train_args,
            TRAIN_OPTIONS_OWNED_BY_RUNNER,
            f"{field}.train_args",
        )
        _reject_owned_options(
            scene.render_args,
            RENDER_OPTIONS_OWNED_BY_RUNNER,
            f"{field}.render_args",
        )
        _reject_owned_options(
            scene.metrics_args,
            METRICS_OPTIONS_OWNED_BY_RUNNER,
            f"{field}.metrics_args",
        )
        _reject_duplicate_options(scene.train_args, f"{field}.train_args")
        _reject_duplicate_options(scene.render_args, f"{field}.render_args")
        _reject_duplicate_options(scene.metrics_args, f"{field}.metrics_args")
        scenes.append(scene)
        seen_names.add(name)
    return tuple(scenes)


def _merge_profile(
    profile: Mapping[str, Any],
    experiment: Mapping[str, Any],
) -> dict[str, Any]:
    merged = dict(profile)
    for key, value in experiment.items():
        if key in ARG_LIST_FIELDS:
            profile_args = profile.get(key, [])
            if not isinstance(profile_args, list) or not isinstance(value, list):
                raise ConfigError(f"{key} must be a JSON list")
            merged[key] = [*profile_args, *value]
        elif key != "profile":
            merged[key] = value
    return merged


def load_experiment(path: Path, name: str) -> ExperimentSpec:
    payload = _read_json(path)
    profiles = payload.get("profiles", {})
    experiments = payload.get("experiments")
    if not isinstance(profiles, dict):
        raise ConfigError(f"{path}: 'profiles' must be a JSON object")
    if not isinstance(experiments, dict) or not experiments:
        raise ConfigError(f"{path}: 'experiments' must be a non-empty JSON object")
    if name not in experiments:
        available = ", ".join(sorted(experiments))
        raise ConfigError(f"unknown experiment '{name}'. Available: {available}")

    raw_experiment = experiments[name]
    if not isinstance(raw_experiment, dict):
        raise ConfigError(f"{path}: experiment '{name}' must be a JSON object")
    profile_name = raw_experiment.get("profile")
    if profile_name is None:
        profile: Mapping[str, Any] = {}
    else:
        if not isinstance(profile_name, str) or profile_name not in profiles:
            raise ConfigError(
                f"{path}: experiment '{name}' references unknown profile "
                f"'{profile_name}'"
            )
        profile = profiles[profile_name]
        if not isinstance(profile, dict):
            raise ConfigError(f"{path}: profile '{profile_name}' must be a JSON object")

    raw = _merge_profile(profile, raw_experiment)
    allowed_fields = {
        "workflow",
        "iteration",
        "source_iteration",
        "train_scale",
        "render_scale",
        "render_mode",
        "render_tag",
        "stages",
        *ARG_LIST_FIELDS,
    }
    unknown = sorted(set(raw) - allowed_fields)
    if unknown:
        raise ConfigError(
            f"{path}: experiment '{name}' has unknown field(s): {', '.join(unknown)}"
        )

    workflow = raw.get("workflow")
    if workflow not in {"bvi", "fixed_mesh_absolute"}:
        raise ConfigError(
            f"{path}: experiment '{name}'.workflow must be "
            "'bvi' or 'fixed_mesh_absolute'"
        )
    iteration = _positive_int(raw.get("iteration", 30_000), f"{name}.iteration")
    source_iteration = _checkpoint_iteration(
        raw.get("source_iteration", iteration),
        f"{name}.source_iteration",
    )
    train_scale = _nonnegative_int(
        raw.get("train_scale", 1),
        f"{name}.train_scale",
    )
    render_scale = _nonnegative_int(
        raw.get("render_scale", 2),
        f"{name}.render_scale",
    )

    render_mode = raw.get("render_mode")
    if workflow == "bvi":
        if render_mode not in {"combined", "base_only"}:
            raise ConfigError(
                f"{path}: experiment '{name}'.render_mode must be "
                "'combined' or 'base_only'"
            )
    elif render_mode is not None:
        raise ConfigError(
            f"{path}: fixed_mesh_absolute experiment '{name}' cannot set render_mode"
        )

    render_tag = raw.get("render_tag", "")
    if not isinstance(render_tag, str):
        raise ConfigError(f"{name}.render_tag must be a string")
    if "/" in render_tag or "\\" in render_tag or any(char.isspace() for char in render_tag):
        raise ConfigError(f"{name}.render_tag must be a path-safe suffix")

    stages = _string_list(raw.get("stages", list(STAGES)), f"{name}.stages")
    if not stages:
        raise ConfigError(f"{name}.stages cannot be empty")
    invalid_stages = sorted(set(stages) - set(STAGES))
    if invalid_stages:
        raise ConfigError(
            f"{name}.stages contains invalid value(s): {', '.join(invalid_stages)}"
        )
    if len(set(stages)) != len(stages):
        raise ConfigError(f"{name}.stages cannot contain duplicates")
    canonical_stages = tuple(stage for stage in STAGES if stage in stages)
    if stages != canonical_stages:
        raise ConfigError(
            f"{name}.stages must follow lifecycle order: train, render, metrics"
        )

    train_args = _string_list(raw.get("train_args"), f"{name}.train_args")
    render_args = _string_list(raw.get("render_args"), f"{name}.render_args")
    metrics_args = _string_list(raw.get("metrics_args"), f"{name}.metrics_args")
    _reject_owned_options(train_args, TRAIN_OPTIONS_OWNED_BY_RUNNER, f"{name}.train_args")
    _reject_owned_options(
        render_args,
        RENDER_OPTIONS_OWNED_BY_RUNNER,
        f"{name}.render_args",
    )
    _reject_owned_options(
        metrics_args,
        METRICS_OPTIONS_OWNED_BY_RUNNER,
        f"{name}.metrics_args",
    )
    _reject_duplicate_options(train_args, f"{name}.train_args")
    _reject_duplicate_options(render_args, f"{name}.render_args")
    _reject_duplicate_options(metrics_args, f"{name}.metrics_args")

    return ExperimentSpec(
        name=name,
        workflow=workflow,
        iteration=iteration,
        source_iteration=source_iteration,
        train_scale=train_scale,
        render_scale=render_scale,
        render_mode=render_mode,
        render_tag=render_tag,
        stages=stages,
        train_args=train_args,
        render_args=render_args,
        metrics_args=metrics_args,
    )


def select_scenes(
    scenes: Sequence[SceneSpec],
    selected_names: Sequence[str] | None,
) -> tuple[SceneSpec, ...]:
    if not selected_names:
        return tuple(scenes)
    duplicates = sorted(
        {name for name in selected_names if selected_names.count(name) > 1}
    )
    if duplicates:
        raise ConfigError(f"--scene contains duplicate(s): {', '.join(duplicates)}")
    by_name = {scene.name: scene for scene in scenes}
    unknown = sorted(set(selected_names) - set(by_name))
    if unknown:
        raise ConfigError(f"unknown --scene value(s): {', '.join(unknown)}")
    return tuple(by_name[name] for name in selected_names)


def _source_path(dataset_root: Path, scene: SceneSpec) -> Path:
    source = Path(scene.source).expanduser()
    return source if source.is_absolute() else dataset_root / source


def _method_name(experiment: ExperimentSpec) -> str:
    suffix = f"_{experiment.render_tag}" if experiment.render_tag else ""
    return f"ours_{experiment.iteration}{suffix}"


def _train_command(
    python_bin: str,
    scene: SceneSpec,
    source_path: Path,
    model_path: Path,
    experiment: ExperimentSpec,
    source_run_root: Path | None,
) -> tuple[str, ...]:
    common = (
        python_bin,
        str(
            REPO_ROOT
            / (
                "train.py"
                if experiment.workflow == "bvi"
                else "train_fixed_mesh_absolute.py"
            )
        ),
        "-s",
        str(source_path),
        "-m",
        str(model_path),
        "--iterations",
        str(experiment.iteration),
        "--scene_name",
        scene.name,
        "--quiet",
        "--eval",
        "--render_scale",
        str(experiment.train_scale),
    )
    workflow_args: tuple[str, ...]
    if experiment.workflow == "bvi":
        workflow_args = ("--render_mode", str(experiment.render_mode))
    else:
        if source_run_root is None:
            raise ConfigError(
                f"experiment '{experiment.name}' requires --source-run-root "
                "for fixed-mesh training"
            )
        workflow_args = (
            "--source_model_path",
            str(source_run_root / scene.name),
            "--source_iteration",
            str(experiment.source_iteration),
        )
    return (
        *common,
        *workflow_args,
        *scene.train_args,
        *experiment.train_args,
    )


def _render_command(
    python_bin: str,
    scene: SceneSpec,
    source_path: Path,
    model_path: Path,
    experiment: ExperimentSpec,
) -> tuple[str, ...]:
    entrypoint = (
        "render.py"
        if experiment.workflow == "bvi"
        else "render_fixed_mesh_absolute.py"
    )
    common = (
        python_bin,
        str(REPO_ROOT / entrypoint),
        "--iteration",
        str(experiment.iteration),
        "-s",
        str(source_path),
        "-m",
        str(model_path),
        "--skip_train",
        "--quiet",
        "--eval",
        "--render_scale",
        str(experiment.render_scale),
    )
    workflow_args: list[str] = []
    if experiment.workflow == "bvi":
        workflow_args.extend(("--render_mode", str(experiment.render_mode)))
    if experiment.render_tag:
        workflow_args.extend(("--render_tag", experiment.render_tag))
    return (
        *common,
        *workflow_args,
        *scene.render_args,
        *experiment.render_args,
    )


def _metrics_command(
    python_bin: str,
    scene: SceneSpec,
    model_path: Path,
    experiment: ExperimentSpec,
) -> tuple[str, ...]:
    return (
        python_bin,
        str(REPO_ROOT / "metrics.py"),
        "-m",
        str(model_path),
        "--method_filter",
        _method_name(experiment),
        *scene.metrics_args,
        *experiment.metrics_args,
    )


def build_plan(
    *,
    python_bin: str,
    scenes: Sequence[SceneSpec],
    dataset_root: Path,
    run_root: Path,
    experiment: ExperimentSpec,
    stages: Sequence[str],
    source_run_root: Path | None,
) -> tuple[PlannedCommand, ...]:
    plan: list[PlannedCommand] = []
    for scene in scenes:
        _reject_duplicate_options(
            (*scene.train_args, *experiment.train_args),
            f"{scene.name} combined train args",
        )
        _reject_duplicate_options(
            (*scene.render_args, *experiment.render_args),
            f"{scene.name} combined render args",
        )
        _reject_duplicate_options(
            (*scene.metrics_args, *experiment.metrics_args),
            f"{scene.name} combined metrics args",
        )
        source_path = _source_path(dataset_root, scene)
        model_path = run_root / scene.name
        for stage in stages:
            if stage == "train":
                argv = _train_command(
                    python_bin,
                    scene,
                    source_path,
                    model_path,
                    experiment,
                    source_run_root,
                )
            elif stage == "render":
                argv = _render_command(
                    python_bin,
                    scene,
                    source_path,
                    model_path,
                    experiment,
                )
            elif stage == "metrics":
                argv = _metrics_command(
                    python_bin,
                    scene,
                    model_path,
                    experiment,
                )
            else:
                raise ConfigError(f"unsupported stage: {stage}")
            plan.append(PlannedCommand(scene=scene.name, stage=stage, argv=argv))
    return tuple(plan)


def preflight_scenes(
    *,
    scenes: Sequence[SceneSpec],
    dataset_root: Path,
    run_root: Path,
    experiment: ExperimentSpec,
    stages: Sequence[str],
    source_run_root: Path | None,
    allow_missing: bool,
) -> tuple[SceneSpec, ...]:
    runnable: list[SceneSpec] = []
    errors: list[str] = []
    needs_dataset = "train" in stages or "render" in stages
    needs_existing_model = "train" not in stages and (
        "render" in stages or "metrics" in stages
    )
    needs_source_model = (
        experiment.workflow == "fixed_mesh_absolute" and "train" in stages
    )
    if needs_source_model and source_run_root is None:
        raise ConfigError(
            f"experiment '{experiment.name}' requires --source-run-root "
            "for fixed-mesh training"
        )

    for scene in scenes:
        missing: list[Path] = []
        if needs_dataset:
            source_path = _source_path(dataset_root, scene)
            if not source_path.is_dir():
                missing.append(source_path)
        if needs_existing_model:
            model_path = run_root / scene.name
            if not model_path.is_dir():
                missing.append(model_path)
        if needs_source_model and source_run_root is not None:
            source_model = source_run_root / scene.name
            if not source_model.is_dir():
                missing.append(source_model)

        if not missing:
            runnable.append(scene)
            continue
        message = f"{scene.name}: missing " + ", ".join(str(path) for path in missing)
        if allow_missing:
            print(f"[skip] {message}", file=sys.stderr)
        else:
            errors.append(message)

    if errors:
        raise ConfigError(
            "preflight failed before running any stage:\n  " + "\n  ".join(errors)
        )
    if not runnable:
        raise ConfigError("no runnable scenes remain after preflight")
    return tuple(runnable)


def run_plan(plan: Iterable[PlannedCommand], dry_run: bool) -> None:
    for command in plan:
        print(
            f"[{command.scene}:{command.stage}] {shlex.join(command.argv)}",
            flush=True,
        )
        if not dry_run:
            subprocess.run(command.argv, cwd=REPO_ROOT, check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run a manifest-selected scene set with a catalog-defined "
            "train/render/metrics protocol."
        )
    )
    parser.add_argument("experiment", help="Experiment name from --catalog.")
    parser.add_argument(
        "--dataset-root",
        required=True,
        type=Path,
        help="Root used to resolve relative scene sources in --scenes-file.",
    )
    parser.add_argument(
        "--run-root",
        required=True,
        type=Path,
        help="Per-scene models are read/written under RUN_ROOT/<scene>.",
    )
    parser.add_argument(
        "--source-run-root",
        type=Path,
        help="Source BVI run root required by fixed_mesh_absolute training.",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help=f"Experiment catalog JSON (default: {DEFAULT_CATALOG}).",
    )
    parser.add_argument(
        "--scenes-file",
        type=Path,
        default=DEFAULT_SCENES,
        help=f"Scene manifest JSON (default: {DEFAULT_SCENES}).",
    )
    parser.add_argument(
        "--scene",
        action="append",
        dest="selected_scenes",
        help="Run one named scene; repeat to select an ordered subset.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        help="Override the experiment's default stages.",
    )
    parser.add_argument(
        "--python-bin",
        default=sys.executable,
        help="Python executable used for downstream entry points.",
    )
    parser.add_argument(
        "--allow-missing-scenes",
        action="store_true",
        help="Skip missing dataset/model paths instead of failing the whole preflight.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact commands without checking paths or executing them.",
    )
    return parser


def check_control_build(name, scenes, python_bin):
    if name not in {"replacement", "affine_on"}:
        return
    variants = {"affine-guarded" if name == "replacement" and s.name in {"stump", "truck"} else "affine" for s in scenes}
    if len(variants) != 1:
        raise ConfigError("Run stump/truck separately from the other replacement scenes; see docs/reproduction.md")
    expected = variants.pop()
    cmd = [python_bin, "-c", "from diff_ntm_rasterization import _C; print(_C.address_variant)"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode or result.stdout.strip().splitlines()[-1:] != [expected]:
        raise ConfigError(f"{name} requires 'bash compile.sh {expected}' in the selected Python environment")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        experiment = load_experiment(args.catalog.expanduser().resolve(), args.experiment)
        scenes = select_scenes(
            load_scenes(args.scenes_file.expanduser().resolve()),
            args.selected_scenes,
        )
        stages = tuple(args.stages or experiment.stages)
        canonical_stages = tuple(stage for stage in STAGES if stage in stages)
        if stages != canonical_stages:
            raise ConfigError(
                "--stages must follow lifecycle order: train, render, metrics"
            )
        dataset_root = args.dataset_root.expanduser().resolve()
        run_root = args.run_root.expanduser().resolve()
        source_run_root = (
            args.source_run_root.expanduser().resolve()
            if args.source_run_root is not None
            else None
        )
        if not args.dry_run:
            scenes = preflight_scenes(
                scenes=scenes,
                dataset_root=dataset_root,
                run_root=run_root,
                experiment=experiment,
                stages=stages,
                source_run_root=source_run_root,
                allow_missing=args.allow_missing_scenes,
            )
        if not args.dry_run and scenes and any(stage != "metrics" for stage in stages):
            check_control_build(args.experiment, scenes, args.python_bin)
        plan = build_plan(
            python_bin=args.python_bin,
            scenes=scenes,
            dataset_root=dataset_root,
            run_root=run_root,
            experiment=experiment,
            stages=stages,
            source_run_root=source_run_root,
        )
        run_plan(plan, dry_run=args.dry_run)
    except ConfigError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
