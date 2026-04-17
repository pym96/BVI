# Repository Guidelines

## Project Structure & Module Organization

This directory is a Neural Mesh Splatting experiment focused on render-flag color logic. Entry points live at the project root: `train.py`, `render.py`, `metrics.py`, and `compile.sh`. CLI configuration is in `arguments/`; scene, camera, and Gaussian model code is in `scene/`; renderer orchestration is in `ntm_renderer/`; shared helpers are in `utils/`. Native dependencies and CUDA/PyTorch extensions are under `submodules/`, including `diff-ntm-rasterization`, `simple-knn`, and `effrdel`. Treat `output/`, `__pycache__/`, checkpoints, and generated experiment artifacts as disposable outputs, not source.

## Build, Test, and Development Commands

Run commands from this directory after activating the project environment.

```bash
pip install -r requirements.txt
bash compile.sh
cd submodules/simple-knn && pip install . --no-build-isolation
cd ../effrdel && pip install -e .
```

Use `bash compile.sh` after changing renderer bindings or CUDA extension code. Install `simple-knn` and `effrdel` when setting up a fresh environment.

```bash
python train.py -s <dataset> -m <output> --eval
python render.py -m <output>
python train.py -s <dataset> -m <output> --render_mode base_only --eval
```

Use the last command pattern when validating render-mode behavior.

## Coding Style & Naming Conventions

Python uses 4-space indentation, `snake_case` functions and variables, and explicit tensor/device handling. Keep CLI flags consistent with existing `arguments/` patterns, for example `--render_mode`. Prefer small, localized changes in `train.py`, `render.py`, `scene/`, and `ntm_renderer/` before touching extension code. Do not reformat vendored submodules or generated files.

## Testing Guidelines

There is no root test runner. Validate changes with the smallest train/render command that exercises the touched path, then run a full render when color behavior changes. For CUDA or binding edits, rebuild with `bash compile.sh` before running Python commands. Name any new tests `test_*.py` and place them near the code they cover if a test structure is introduced.

## Commit & Pull Request Guidelines

This directory has no local Git history. Use concise, imperative commit messages in the parent workflow, scoped to the component, such as `fix(render): skip base color in neural texture mode`. PR descriptions should include the render mode tested, dataset path or scene used, commands run, and before/after images or metrics when visual output changes.

## Agent-Specific Instructions

Follow `TODO.md` for current priorities. Compare behavior against `../mesh-splatting/` when implementing NTM render behavior. Do not modify memory allocation logic in any `.cu` file without explicit user approval. Avoid touching sibling `ntm-splatting-refactor-*` directories unless the task explicitly names them.
