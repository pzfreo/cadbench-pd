"""Score Partdown JSONL submissions with the pinned official CADBench scorer.

Each program is compiled to a mesh by PartUp, then handed to CADBench's own
`perform_evaluation` (.cadbench/, see tools/install_cadbench_eval.sh), so
IoU / SIoU / CD are the leaderboard's metrics. Token and operation counts come
from `code_metrics.py`. Aggregation follows CADBench's `collect_metrics.py`:
median per (family, difficulty label), mean over labels, mean over families.

Writes `<split>_results/<split>_logs.json` (official per-sample schema) next to
each JSONL, and `results_summary.json`. With `--baseline <dir>`, also reports a
published model's per-sample logs restricted to exactly the same samples.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from .code_metrics import compute_code_metrics
from .partup_session import REPO_ROOT, PartupSession, find_partup

OFFICIAL_EVAL_DIR = REPO_ROOT / ".cadbench" / "CADBenchEval"

# metric key in per-sample logs -> (short name, failures count as zero)
METRICS = {
    "Aligned IoU": ("iou", True),
    "Aligned Surface IoU": ("siou", True),
    "Aligned Chamfer Distance": ("cd", False),
    "token_count": ("tokens", False),
    "total_operations": ("ops", False),
}

_session: PartupSession | None = None
_perform_evaluation: Any = None


def _init_worker(partup_bin: str) -> None:
    """Load the heavy scorer imports up front so they don't eat a sample's timeout."""
    global _session, _perform_evaluation
    if not OFFICIAL_EVAL_DIR.is_dir():
        raise RuntimeError("Official scorer missing. Run tools/install_cadbench_eval.sh")
    sys.path.insert(0, str(OFFICIAL_EVAL_DIR))
    from CADBench.Eval._main import perform_evaluation  # type: ignore

    _perform_evaluation = perform_evaluation
    _session = PartupSession(partup_bin)


def _failed(status: int, details: str) -> dict[str, Any]:
    return {
        "Aligned IoU": 0.0,
        "Aligned Chamfer Distance": math.nan,
        "Aligned Surface IoU": 0.0,
        "Naive IoU": 0.0,
        "Naive Chamfer Distance": math.nan,
        "Naive Surface IoU": 0.0,
        "status": status,
        "details": details,
    }


def _score(code: str, gt_path: str) -> dict[str, Any]:
    import trimesh

    assert _session is not None
    if not code.strip():
        return _failed(0, "empty generated program")
    mesh, res = _session.compile_to_trimesh(code)
    if mesh is None:
        return _failed(0, f"compile failed: {res.get('errors')}")
    gt = trimesh.load(gt_path, file_type="stl", force="mesh")
    return _perform_evaluation("", gt, generated_mesh=mesh)


def score_run(
    model_dir: Path, gt_dir: Path, partup_bin: Path, jobs: int, timeout: int
) -> dict[str, list[dict[str, Any]]]:
    """Return {split: per-sample rows in the official log schema}."""
    import multiprocessing
    from concurrent.futures import TimeoutError as FutTimeout

    from pebble import ProcessPool  # type: ignore

    manifest = json.loads((gt_dir.parent / "pilot_manifest.json").read_text())
    labels = {
        (s, r["file_id"]): r["label"] for s, m in manifest["splits"].items() for r in m["samples"]
    }
    items = []
    for jp in sorted(model_dir.glob("bench?.jsonl")):
        for ln in jp.read_text().splitlines():
            if ln.strip():
                row = json.loads(ln)
                items.append((jp.stem, str(row["file_id"]), str(row.get("generated") or "")))
    if not items:
        raise SystemExit(f"No bench*.jsonl rows found in {model_dir}")

    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPool(jobs, initializer=_init_worker, initargs=(str(partup_bin),), context=ctx) as pool:
        futs = [
            pool.schedule(_score, args=(code, str(gt_dir / split / f"{fid}.stl")), timeout=timeout)
            for split, fid, code in items
        ]
        for (split, fid, code), fut in zip(items, futs):
            try:
                res = fut.result()
            except FutTimeout:
                res = _failed(2, "Code Execution Timeout")
            except Exception as exc:
                res = _failed(0, f"Worker error: {exc}")
            cm = compute_code_metrics(code)
            for k in ("token_count", "line_count", "total_operations"):
                res[k] = cm[k]
            out[split].append({"file_id": fid, **res, "label": labels.get((split, fid), "")})
    return dict(out)


def summarize(logs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate per-sample logs the way CADBench's collect_metrics.py does."""
    families: dict[str, dict[str, Any]] = {}
    for split, rows in sorted(logs.items()):
        cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            cells[r.get("label") or ""].append(r)
        fam: dict[str, Any] = {"n": len(rows)}
        fam["vsr"] = statistics.fmean(
            sum(r["status"] == 1 for r in c) / len(c) for c in cells.values()
        )
        for key, (name, zero_fail) in METRICS.items():
            meds = []
            for c in cells.values():
                vals = [
                    (r[key] if r["status"] == 1 else 0.0)
                    for r in c
                    if r["status"] == 1 or zero_fail
                ]
                if vals:
                    meds.append(statistics.median(vals))
            fam[name] = statistics.fmean(meds) if meds else None
        families[split] = fam
    overall: dict[str, Any] = {"n": sum(f["n"] for f in families.values())}
    for name in ("vsr", *(n for n, _ in METRICS.values())):
        vals = [f[name] for f in families.values() if f[name] is not None]
        overall[name] = statistics.fmean(vals) if vals else None
    return {"families": families, "overall": overall}


def load_baseline(base_dir: Path, logs: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """Published per-sample logs restricted to the samples present in `logs`."""
    out = {}
    for split, rows in logs.items():
        ref = {
            str(r["file_id"]): r
            for r in json.loads((base_dir / f"{split}_results" / f"{split}_logs.json").read_text())
        }
        missing = [r["file_id"] for r in rows if r["file_id"] not in ref]
        if missing:
            raise SystemExit(f"Baseline {base_dir} lacks {split} samples: {missing}")
        out[split] = [{**ref[r["file_id"]], "label": r["label"]} for r in rows]
    return out


def print_table(title: str, summary: dict[str, Any]) -> None:
    print(f"\n{title}")
    print(f"{'family':8} {'n':>4} {'IoU':>6} {'SIoU':>6} {'CD':>6} {'VSR':>6} {'tokens':>7} {'ops':>6}")
    for name, f in [*summary["families"].items(), ("OVERALL", summary["overall"])]:
        def num(k: str, w: int, d: int) -> str:
            return f"{'-':>{w}}" if f[k] is None else f"{f[k]:>{w}.{d}f}"
        print(
            f"{name:8} {f['n']:>4} {num('iou', 6, 3)} {num('siou', 6, 3)} {num('cd', 6, 3)} "
            f"{num('vsr', 6, 3)} {num('tokens', 7, 0)} {num('ops', 6, 1)}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True, help="e.g. tested_models/<run>/singleview/r1")
    ap.add_argument("--gt-dir", type=Path, default=Path("benchmark_data/gt_stl"))
    ap.add_argument("--baseline", type=Path, default=None,
                    help="Published run dir, e.g. .cadbench/tested_models/claude4.7/singleview/r1")
    ap.add_argument("--partup", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=30, help="Seconds per sample (official: 30)")
    args = ap.parse_args()

    logs = score_run(args.model_dir, args.gt_dir, find_partup(args.partup), args.jobs, args.timeout)
    for split, rows in logs.items():
        d = args.model_dir / f"{split}_results"
        d.mkdir(exist_ok=True)
        (d / f"{split}_logs.json").write_text(json.dumps(rows, indent=2) + "\n")
        for r in rows:
            if r["status"] != 1:
                print(f"[{split}/{r['file_id']}] status={r['status']} {str(r['details'])[:200]}")

    report = {"run": summarize(logs)}
    print_table(f"Partdown: {args.model_dir}", report["run"])
    if args.baseline:
        report["baseline"] = summarize(load_baseline(args.baseline, logs))
        print_table(f"Baseline, same samples: {args.baseline}", report["baseline"])
    out = args.model_dir.parent / "results_summary.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
