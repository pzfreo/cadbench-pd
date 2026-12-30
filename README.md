# cadbench-pd

A reproducible **[CADBench](https://anniedoris.github.io/CADBench/#Leaderboard)** evaluation and generation harness for **Partdown + [PartUp](https://github.com/pzfreo/partup)** — targeting MIT DeCoDE Lab's 18,000-sample multimodal CAD program generation benchmark (`DeCoDELab/CADBench`) across Image-to-CAD (`singleview`, `multiview`, `pbr`) and Mesh-to-CAD (`mesh`, `noisy_mesh`).

## Why a separate lightweight harness from `cgb-pd`?

[CADGenBench](https://github.com/pzfreo/cgb-pd) has 81 dimensioned engineering drawings and editing tasks, so a deep 30–50 turn CLI agent loop is practical. **CADBench** has **18,000 samples** (6 families × 3,000: `benchB` DeepCAD, `benchF` Fusion 360, `benchE` ABC extrude, `benchA` ABC non-extrude, `benchM` MCB, `benchO` Objaverse) with un-dimensioned renders or meshes, normalized bounding-box scoring, and direct **Token Count** & **Operation Count** metrics.

`cadbench-pd` is built specifically for CADBench's regime:
- **Lightweight 2–3-turn direct-API loop** with a shared, prompt-cached Partdown syntax card (`reference/CHEATSHEET.md`, ~2.5k tokens) instead of heavy CLI agent sessions.
- **Persistent warm `partup session` worker pool** (`cadbench_pd/partup_session.py`) for sub-second compile, syntax/model repair, and multi-view visual self-critique.
- **CADBench-compatible JSONL output & provenance** (`tested_models/<run>/<modality>/r1/<split>.jsonl` + `run_meta.json`).
- **Official scoring**: `cadbench_pd/evaluate.py` compiles Partdown with PartUp and passes the mesh to CADBench's own pinned `perform_evaluation`, so `IoU`, `SIoU`, `CD` and `VSR` are the leaderboard's metrics. `cadbench_pd/code_metrics.py` counts Partdown tokens and operations on the same principles as CADBench's CadQuery counter.

## Prerequisites

- Python 3.11+, `uv`, `cargo`, `git`.
- Install the pinned `partup` binary and Partdown reference docs:

```sh
tools/install_partup.sh --sync-ref
```

Install the pinned official CADBench scorer (and the published `claude4.7` per-sample logs used as a baseline) into `.cadbench/`:

```sh
tools/install_cadbench_eval.sh
```

`install_partup.sh` builds `pzfreo/partup` at the pinned commit into `.partup/bin/partup`, records exact provenance in `.partup/partup_meta.json`, and syncs `reference/`.

## Quick Start (Stratified Pilot)

### 1. Fetch a stratified pilot from Hugging Face (`DeCoDELab/CADBench`)

Samples each split evenly across easy/medium/hard with a fixed seed, reading only the needed columns (no full 78 GB download):

```sh
# 10 samples per family (60 total) + GT STLs
uv run --extra fetch python -m cadbench_pd.fetch_pilot \
  --modalities singleview multiview mesh --per-split 10 --out benchmark_data
```

### 2. Generate Partdown programs (`tested_models/<run>/<modality>/r1/<split>.jsonl`)

```sh
# Mock smoke check (zero API cost)
python3 -m cadbench_pd.generate --modality singleview --run pilot-mock --provider mock

# One draft per sample: no repair, no critique
ANTHROPIC_API_KEY=... python3 -m cadbench_pd.generate --modality singleview \
  --run opus47-oneshot --provider anthropic --model claude-opus-4-7 --max-repair-turns 0 --jobs 8

# Full harness: compile-error repair + visual critique
ANTHROPIC_API_KEY=... python3 -m cadbench_pd.generate --modality singleview \
  --run opus47-harness --provider anthropic --model claude-opus-4-7 \
  --max-repair-turns 1 --visual-critique --jobs 8
```

Samples whose API calls fail are listed in `run_meta.json` and left out of the JSONL; re-run the same command to fill them in.

Supported providers: `codex`, `anthropic`, `openai`, `gemini`, `mock`.

Mesh-to-CAD, using a ChatGPT login through the Codex CLI (no API key; API keys are removed from its environment):

```sh
uv run --python 3.12 --extra eval python -m cadbench_pd.generate --modality mesh \
  --run astra63-mesh --provider codex --model gpt-6.3-astra --effort high --max-rounds 4 --jobs 8
```

The model gets measurements, cross-sections and eight views of the input mesh (`cadbench_pd/mesh_input.py`). Each program is compiled and compared with the input mesh; errors or differences go back to the model for up to `--max-rounds` calls, and the best program is kept. Codex runs without shell, file, web or app access, replies that used a tool are discarded, and programs that use `import` are rejected.

### 3. Evaluate with the official scorer

```sh
uv run --python 3.12 --extra eval python -m cadbench_pd.evaluate \
  --model-dir tested_models/opus47-harness/singleview/r1 \
  --baseline .cadbench/tested_models/claude4.7/singleview/r1
```

`--baseline` prints a published model's results on exactly the same samples. Meshes come from PartUp's own STL export.

## Repository Layout

```text
cadbench-pd/
├── AGENTS.md                   # Reproducibility & pure-Partdown isolation rules
├── pyproject.toml              # Package metadata & dependencies
├── tools/
│   ├── install_partup.sh       # Pinned partup installer + reference doc sync
│   └── install_cadbench_eval.sh # Pinned official CADBench scorer + baseline logs
├── reference/                  # Synced Partdown CHEATSHEET.md & PROVENANCE.json
├── prompts/
│   ├── image_to_partdown.txt   # Initial image(s) -> Partdown prompt
│   ├── visual_critique.txt     # Side-by-side render critique & refinement prompt
│   ├── mesh_to_partdown.txt    # Mesh / noisy_mesh -> Partdown prompt
│   └── mesh_refine.txt         # Measured differences -> improved program
├── cadbench_pd/
│   ├── splits.py               # Official DeCoDELab/CADBench split & modality metadata
│   ├── partup_session.py       # Warm persistent `partup session` client & mesh export
│   ├── code_metrics.py         # Fair Partdown tokenizer & operation counter
│   ├── fetch_pilot.py          # Seeded, label-stratified pilot downloader
│   ├── mesh_input.py           # Mesh measurements, views and comparison
│   ├── generate.py             # Multi-turn Partdown generator (Codex CLI or direct API)
│   └── evaluate.py             # Runs the official CADBench scorer on Partdown output
└── tests/                      # Unit & live partup session tests
```

## Upstream CADBench Leaderboard Submission

CADBench's official evaluator currently executes CadQuery Python code (`anniedoris/CADBench` README notes future support for other CAD languages). `cadbench_pd/code_metrics.py` and `cadbench_pd/partup_session.py` are structured as a drop-in `--language partdown` adapter for a clean PR to `anniedoris/CADBench` once pilot numbers are validated.
