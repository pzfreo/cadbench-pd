# cadbench-pd

A reproducible **[CADBench](https://anniedoris.github.io/CADBench/#Leaderboard)** evaluation and generation harness for **Partdown + [PartUp](https://github.com/pzfreo/partup)** — targeting MIT DeCoDE Lab's 18,000-sample multimodal CAD program generation benchmark (`DeCoDELab/CADBench`) across Image-to-CAD (`singleview`, `multiview`, `pbr`) and Mesh-to-CAD (`mesh`, `noisy_mesh`).

## Why a separate lightweight harness from `cgb-pd`?

[CADGenBench](https://github.com/pzfreo/cgb-pd) has 81 dimensioned engineering drawings and editing tasks, so a deep 30–50 turn CLI agent loop is practical. **CADBench** has **18,000 samples** (6 families × 3,000: `benchB` DeepCAD, `benchF` Fusion 360, `benchE` ABC extrude, `benchA` ABC non-extrude, `benchM` MCB, `benchO` Objaverse) with un-dimensioned renders or meshes, normalized bounding-box scoring, and direct **Token Count** & **Operation Count** metrics.

`cadbench-pd` is built specifically for CADBench's regime:
- **Lightweight 2–3-turn direct-API loop** with a shared, prompt-cached Partdown syntax card (`reference/CHEATSHEET.md`, ~2.5k tokens) instead of heavy CLI agent sessions.
- **Persistent warm `partup session` worker pool** (`cadbench_pd/partup_session.py`) for sub-second compile, syntax/model repair, and multi-view visual self-critique.
- **CADBench-compatible JSONL output & provenance** (`tested_models/<run>/<modality>/r1/<split>.jsonl` + `run_meta.json`).
- **Fair Partdown evaluation adapter (`cadbench_pd/code_metrics.py` & `cadbench_pd/evaluate.py`)** mirroring `anniedoris/CADBench`'s exact `IoU`, `SIoU`, `CD`, `VSR`, `token_count`, and `total_operations` contract, ready to upstream as `--language partdown`.

## Prerequisites

- Python 3.11+, `uv`, `cargo`, `git`.
- Install the pinned `partup` binary and Partdown reference docs:

```sh
tools/install_partup.sh --sync-ref
```

This builds `pzfreo/partup` at the pinned commit into `.partup/bin/partup`, records exact provenance in `.partup/partup_meta.json`, and syncs `reference/`.

## Quick Start (Stratified Pilot)

### 1. Fetch a stratified pilot from Hugging Face (`DeCoDELab/CADBench`)

Streams only the requested sample count per split (no full 18,000-sample download required for piloting):

```sh
# 10 samples per family (60 total) for single-view & multi-view image-to-CAD + GT STLs
uv run --with datasets --with pillow python -m cadbench_pd.fetch_pilot \
  --modalities singleview multiview \
  --per-split 10 \
  --out benchmark_data
```

### 2. Generate Partdown programs (`tested_models/<run>/<modality>/r1/<split>.jsonl`)

```sh
# Dry-run / mock smoke check (zero API cost, exercises partup session + JSONL writer)
python3 -m cadbench_pd.generate \
  --data-dir benchmark_data \
  --modality singleview \
  --splits benchB benchF \
  --run pilot-mock \
  --provider mock \
  --jobs 4

# Live run with Anthropic / OpenAI / Gemini (2-turn compile + visual critique loop)
ANTHROPIC_API_KEY=... python3 -m cadbench_pd.generate \
  --data-dir benchmark_data \
  --modality singleview \
  --splits benchB benchF benchE benchA benchM benchO \
  --run partup-0.2.24-claude-sonnet-2turn \
  --provider anthropic \
  --model claude-sonnet-4-6 \
  --max-repair-turns 1 \
  --visual-critique \
  --jobs 16
```

Supported providers: `anthropic`, `openai`, `gemini`, `mock`.

### 3. Evaluate locally (IoU, SIoU, CD, VSR, Token Count, Op Count)

```sh
# Code metrics + PartUp execution VSR (zero extra CAD deps)
python3 -m cadbench_pd.evaluate \
  --model-dir tested_models/pilot-mock/singleview/r1 \
  --gt-dir benchmark_data/gt_stl \
  --jobs 4

# Full geometric scoring (requires trimesh + scipy + cadquery or partup native STL export)
uv run --python 3.12 --with trimesh --with scipy python -m cadbench_pd.evaluate \
  --model-dir tested_models/pilot-mock/singleview/r1 \
  --gt-dir benchmark_data/gt_stl \
  --jobs 8
```

*(Note: Once [pzfreo/partup#298](https://github.com/pzfreo/partup/issues/298) lands direct binary STL export in `partup build` / `partup session`, `cadbench_pd/partup_session.py` automatically uses native STL export with zero OCCT/CadQuery dependency.)*

## Repository Layout

```text
cadbench-pd/
├── AGENTS.md                   # Reproducibility & pure-Partdown isolation rules
├── pyproject.toml              # Package metadata & dependencies
├── tools/
│   └── install_partup.sh       # Pinned partup installer + reference doc sync
├── reference/                  # Synced Partdown CHEATSHEET.md & PROVENANCE.json
├── prompts/
│   ├── image_to_partdown.txt   # Initial image(s) -> Partdown prompt
│   ├── visual_critique.txt     # Side-by-side render critique & refinement prompt
│   └── mesh_to_partdown.txt    # Mesh / noisy_mesh -> Partdown prompt
├── cadbench_pd/
│   ├── splits.py               # Official DeCoDELab/CADBench split & modality metadata
│   ├── partup_session.py       # Warm persistent `partup session` client & mesh export
│   ├── code_metrics.py         # Fair Partdown tokenizer & operation counter
│   ├── fetch_pilot.py          # Streaming stratified pilot downloader
│   ├── generate.py             # Lightweight multi-turn direct-API Partdown generator
│   └── evaluate.py             # Local CADBench-compatible Partdown evaluator
└── tests/                      # Unit & live partup session tests
```

## Upstream CADBench Leaderboard Submission

CADBench's official evaluator currently executes CadQuery Python code (`anniedoris/CADBench` README notes future support for other CAD languages). `cadbench_pd/code_metrics.py` and `cadbench_pd/partup_session.py` are structured as a drop-in `--language partdown` adapter for a clean PR to `anniedoris/CADBench` once pilot numbers are validated.
