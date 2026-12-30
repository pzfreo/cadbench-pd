"""Stream a stratified pilot subset from DeCoDELab/CADBench on Hugging Face.

Avoids downloading all 18,000 samples when piloting prompts, models, and
Partdown compilation speed. Saves public benchmark inputs under:
  <out>/<modality>/<split>/<file_id>.{png,stl}
and post-hoc ground-truth STLs strictly separated under:
  <out>/gt_stl/<split>/<file_id>.stl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .splits import ALL_SPLITS, HF_REPO, MODALITIES


def fetch_pilot(
    splits: list[str],
    modalities: list[str],
    per_split: int,
    out_dir: Path,
    include_gt_stl: bool = True,
    repo: str = HF_REPO,
) -> dict[str, Any]:
    from datasets import load_dataset  # type: ignore

    manifest: dict[str, Any] = {
        "repo": repo,
        "per_split": per_split,
        "modalities": modalities,
        "splits": {},
    }

    for split in splits:
        print(f"[{split}] streaming up to {per_split} stratified samples from {repo} ...", flush=True)
        ds = load_dataset(repo, split=split, streaming=True)

        # Balance across easy/medium/hard when labels are present, else take first per_split.
        target_per_label = max(1, (per_split + 2) // 3)
        by_label: dict[str, int] = defaultdict(int)
        collected: list[dict[str, str]] = []

        for row in ds:
            if len(collected) >= per_split:
                break
            label = str(row.get("label") or "")
            if label in ("easy", "medium", "hard") and by_label[label] >= target_per_label:
                # Allow overflow once other buckets might be absent, bounded at 5x scan cap
                continue
            by_label[label] += 1
            fid = str(row["file_id"])

            for mod in modalities:
                col, ext = MODALITIES[mod]
                val = row.get(col)
                if val is None:
                    continue
                dst_dir = out_dir / mod / split
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"{fid}.{ext}"
                if ext == "png":
                    val.save(dst)
                else:
                    dst.write_bytes(val)

            if include_gt_stl and row.get("stl") is not None:
                gt_dir = out_dir / "gt_stl" / split
                gt_dir.mkdir(parents=True, exist_ok=True)
                (gt_dir / f"{fid}.stl").write_bytes(row["stl"])

            collected.append({"file_id": fid, "label": label})

        manifest["splits"][split] = {
            "count": len(collected),
            "labels": dict(by_label),
            "samples": collected,
        }
        print(f"[{split}] saved {len(collected)} samples (labels={dict(by_label)})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", choices=list(ALL_SPLITS), default=list(ALL_SPLITS))
    ap.add_argument("--modalities", nargs="+", choices=list(MODALITIES), default=["singleview"])
    ap.add_argument("--per-split", type=int, default=10, help="Samples per split (default: 10)")
    ap.add_argument("--out", type=Path, default=Path("benchmark_data"))
    ap.add_argument("--no-gt-stl", action="store_true", help="Skip saving post-hoc gt_stl/ meshes")
    ap.add_argument("--repo", default=HF_REPO)
    args = ap.parse_args()

    fetch_pilot(
        splits=args.splits,
        modalities=args.modalities,
        per_split=args.per_split,
        out_dir=args.out,
        include_gt_stl=not args.no_gt_stl,
        repo=args.repo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
