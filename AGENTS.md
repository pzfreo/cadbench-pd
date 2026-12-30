# AGENTS.md — cadbench-pd

Project-specific rules for AI agents maintaining or running this repository.

**`README.md` is the source of truth** for setup, pilot fetching, generation, evaluation, and CADBench submission layout. Keep changes consistent with it.

## Reproducibility & Provenance Rules
- Commit prompt, reference, or generator changes before any reportable pilot or full 18,000-sample run so `run_meta.json` records a clean `git_commit` (`git_dirty: false`).
- Never encode sample-specific hints, `file_id`s, or ground-truth dimensions in `prompts/`.
- Keep generated programs pure Partdown (`partdown 2` or `partdown 3`); never wrap `subprocess.run(["partup", ...])` inside CadQuery Python to game CADBench's CadQuery code-metric counter.

## Tool Isolation
- During generation, models must produce Partdown source compiled and rendered strictly by the pinned `.partup/bin/partup` binary (`partup session`).
- Ground-truth meshes (`gt_stl/`) are strictly for post-hoc evaluation (`cadbench_pd/evaluate.py`) and must NEVER be exposed to Image-to-CAD generation runs. (For Mesh-to-CAD runs, only the official benchmark input modality `mesh/` or `noisy_mesh/` is exposed.)
- `cadbench_pd/code_metrics.py` must count Partdown tokens and operations fairly on the same principles as `anniedoris/CADBench`'s Python/CadQuery counters (stripping comments and layout whitespace, mapping all modeling operations cleanly onto CADBench categories).
