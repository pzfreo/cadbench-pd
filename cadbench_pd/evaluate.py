"""Local CADBench-compatible evaluator for Partdown JSONL submissions.

Computes:
- Valid Shape Rate (VSR): fraction of Partdown programs compiling cleanly via PartUp
- Code compactness: median `token_count`, `line_count`, and `total_operations`
- Geometric fidelity (when `gt_stl` + `trimesh`/`scipy` and STL export are available):
  unit-bbox-normalized surface Chamfer Distance, Surface IoU (@2% diag), and voxel IoU.

Writes per-split `<split>_metrics.json` and a `results_summary.txt` matching
CADBench's leaderboard parser keys.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

from .code_metrics import compute_code_metrics
from .partup_session import PartupSession, find_partup


def _normalize_unit_bbox(mesh: Any) -> Any:
    """Center mesh at origin and scale longest bounding-box extent to 1.0."""
    m = mesh.copy()
    bounds = m.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    extents = bounds[1] - bounds[0]
    scale = float(max(extents))
    if scale <= 1e-12:
        return m
    m.apply_translation(-center)
    m.apply_scale(1.0 / scale)
    return m


def _compute_geometry_metrics(pred_mesh: Any, gt_mesh: Any, n_points: int = 8192) -> dict[str, float]:
    """Compute normalized Chamfer Distance, Surface IoU (@2% unit box), and voxel IoU."""
    import numpy as np
    from scipy.spatial import cKDTree  # type: ignore

    p_norm = _normalize_unit_bbox(pred_mesh)
    g_norm = _normalize_unit_bbox(gt_mesh)

    p_pts, _ = p_norm.sample(n_points, return_index=True)
    g_pts, _ = g_norm.sample(n_points, return_index=True)

    d_pg, _ = cKDTree(g_pts).query(p_pts)
    d_gp, _ = cKDTree(p_pts).query(g_pts)
    cd = float(0.5 * (np.mean(d_pg) + np.mean(d_gp)))

    # Surface IoU at threshold tau = 0.02 of unit bounding box
    tau = 0.02
    prec = float(np.mean(d_pg <= tau))
    rec = float(np.mean(d_gp <= tau))
    siou = (prec * rec) / (prec + rec - prec * rec) if (prec + rec) > 0 else 0.0

    # Voxel volumetric IoU on 32^3 grid over [-0.55, 0.55]^3
    try:
        pitch = 1.0 / 32.0
        pv = p_norm.voxelized(pitch).fill()
        gv = g_norm.voxelized(pitch).fill()
        p_set = set(map(tuple, np.round(pv.points / pitch).astype(int)))
        g_set = set(map(tuple, np.round(gv.points / pitch).astype(int)))
        union = len(p_set | g_set)
        iou = float(len(p_set & g_set) / union) if union > 0 else 0.0
    except Exception:
        iou = 0.0

    return {"iou": iou, "siou": siou, "cd": cd}


def evaluate_jsonl(
    jsonl_path: Path,
    partup_bin: Path,
    gt_split_dir: Path | None = None,
    geometry: bool = False,
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in jsonl_path.read_text().splitlines() if ln.strip()]
    per_sample: list[dict[str, Any]] = []

    with PartupSession(partup_bin, max_cache_mb=256) as sess:
        for row in rows:
            fid = str(row["file_id"])
            code = str(row.get("generated") or "")
            cm = compute_code_metrics(code)

            geom: dict[str, float] = {}
            status = 0
            detail = ""
            if not code.strip():
                detail = "empty generated program"
            elif geometry and gt_split_dir is not None and (gt_split_dir / f"{fid}.stl").is_file():
                try:
                    import trimesh

                    pred_mesh, bres = sess.compile_to_trimesh(code)
                    if pred_mesh is not None and bres.get("ok"):
                        gt_mesh = trimesh.load(str(gt_split_dir / f"{fid}.stl"), force="mesh")
                        geom = _compute_geometry_metrics(pred_mesh, gt_mesh)
                        status = 1
                        detail = "ok"
                    else:
                        detail = f"compile failed: {bres.get('errors')}"
                except Exception as exc:
                    detail = f"eval error: {exc}"
            else:
                bres = sess.build_verify_render(code, audit=False)
                if bres.get("ok") and (bres.get("solids") or 0) >= 1:
                    status = 1
                    detail = "ok"
                else:
                    detail = f"compile failed: {bres.get('errors')}"

            per_sample.append({
                "file_id": fid,
                "status": status,
                "detail": detail,
                "token_count": cm["token_count"],
                "line_count": cm["line_count"],
                "total_operations": cm["total_operations"],
                "iou": geom.get("iou", 0.0 if status == 0 else math.nan),
                "siou": geom.get("siou", 0.0 if status == 0 else math.nan),
                "cd": geom.get("cd", math.nan),
            })

    n = len(per_sample)
    ok_rows = [r for r in per_sample if r["status"] == 1]
    vsr = len(ok_rows) / n if n else 0.0
    tok_med = statistics.median(r["token_count"] for r in ok_rows) if ok_rows else 0.0
    op_med = statistics.median(r["total_operations"] for r in ok_rows) if ok_rows else 0.0

    iou_vals = [r["iou"] for r in per_sample if not math.isnan(r["iou"])]
    siou_vals = [r["siou"] for r in per_sample if not math.isnan(r["siou"])]
    cd_vals = [r["cd"] for r in ok_rows if not math.isnan(r["cd"])]

    return {
        "split": jsonl_path.stem,
        "count": n,
        "valid_count": len(ok_rows),
        "vsr": round(vsr, 6),
        "token_count_success_median": float(tok_med),
        "total_operations_success_median": float(op_med),
        "aligned_iou_adjusted_median": float(statistics.median(iou_vals)) if iou_vals else None,
        "aligned_surface_iou_adjusted_median": float(statistics.median(siou_vals)) if siou_vals else None,
        "aligned_chamfer_distance_success_median": float(statistics.median(cd_vals)) if cd_vals else None,
        "samples": per_sample,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory containing <split>.jsonl files (e.g. tested_models/<run>/<mod>/r1)")
    ap.add_argument("--gt-dir", type=Path, default=None, help="Optional directory containing <split>/<file_id>.stl ground-truth meshes")
    ap.add_argument("--geometry", action="store_true", help="Compute trimesh IoU/SIoU/CD against --gt-dir")
    ap.add_argument("--partup", type=Path, default=None)
    args = ap.parse_args()

    partup_bin = find_partup(args.partup)
    jsonls = sorted(args.model_dir.glob("*.jsonl"))
    if not jsonls:
        raise SystemExit(f"No .jsonl files found in {args.model_dir}")

    split_reports = []
    for jp in jsonls:
        gt_split = (args.gt_dir / jp.stem) if args.gt_dir else None
        rep = evaluate_jsonl(jp, partup_bin, gt_split_dir=gt_split, geometry=args.geometry)
        (args.model_dir / f"{jp.stem}_metrics.json").write_text(json.dumps(rep, indent=2) + "\n")
        split_reports.append(rep)
        print(
            f"[{rep['split']}] n={rep['count']} VSR={rep['vsr']:.3f} "
            f"med_tokens={rep['token_count_success_median']:.0f} med_ops={rep['total_operations_success_median']:.0f}"
            + (f" IoU={rep['aligned_iou_adjusted_median']:.3f}" if rep["aligned_iou_adjusted_median"] is not None else "")
        )

    avg_vsr = statistics.mean(r["vsr"] for r in split_reports)
    avg_tok = statistics.mean(r["token_count_success_median"] for r in split_reports)
    avg_ops = statistics.mean(r["total_operations_success_median"] for r in split_reports)
    summary_lines = [
        f"average_vsr_across_all_benches: {avg_vsr:.6f}",
        f"average_token_count_success_only_median_across_all_benches: {avg_tok:.2f}",
        f"average_total_operations_success_only_median_across_all_benches: {avg_ops:.2f}",
    ]
    ious = [r["aligned_iou_adjusted_median"] for r in split_reports if r["aligned_iou_adjusted_median"] is not None]
    sious = [r["aligned_surface_iou_adjusted_median"] for r in split_reports if r["aligned_surface_iou_adjusted_median"] is not None]
    cds = [r["aligned_chamfer_distance_success_median"] for r in split_reports if r["aligned_chamfer_distance_success_median"] is not None]
    if ious:
        summary_lines.insert(0, f"average_aligned_iou_adjusted_median_across_all_benches: {statistics.mean(ious):.6f}")
    if sious:
        summary_lines.insert(1, f"average_aligned_surface_iou_adjusted_median_across_all_benches: {statistics.mean(sious):.6f}")
    if cds:
        summary_lines.append(f"average_aligned_chamfer_distance_success_only_median_across_all_benches: {statistics.mean(cds):.6f}")

    summary_path = args.model_dir.parent / "results_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")
    print(f"\nWrote summary -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
