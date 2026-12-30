"""Fetch a seeded, label-stratified pilot subset from DeCoDELab/CADBench.

Rows are sorted by difficulty label and carry ~100 GB of unused STEP/OBJ/GLB/PBR
blobs, so this reads only `file_id`/`label` to build an index, then only the
requested columns of the row groups holding the sampled rows. Saves inputs under:
  <out>/<modality>/<split>/<file_id>.{png,stl}
and post-hoc ground-truth STLs strictly separated under:
  <out>/gt_stl/<split>/<file_id>.stl
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .splits import ALL_SPLITS, HF_FILE_PREFIX, HF_REPO, MODALITIES


def stratified_sample(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Seeded sample of n rows, spread as evenly as possible over labels."""
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(r)
    for label, group in by_label.items():
        group.sort(key=lambda r: r["file_id"])
        random.Random(f"{seed}:{label}").shuffle(group)
    order = sorted(by_label, key=lambda x: ({"easy": 0, "medium": 1, "hard": 2}.get(x, 9), x))
    picked: list[dict[str, Any]] = []
    depth = 0
    while len(picked) < min(n, len(rows)):
        for label in order:
            if depth < len(by_label[label]) and len(picked) < n:
                picked.append(by_label[label][depth])
        depth += 1
    return picked


def fetch_pilot(
    splits: list[str],
    modalities: list[str],
    per_split: int,
    out_dir: Path,
    include_gt_stl: bool = True,
    repo: str = HF_REPO,
    seed: int = 0,
    workers: int = 16,
) -> dict[str, Any]:
    import pyarrow.parquet as pq  # type: ignore
    from huggingface_hub import HfApi, HfFileSystem  # type: ignore

    revision = HfApi().dataset_info(repo).sha
    fs = HfFileSystem()
    root = f"datasets/{repo}@{revision}/data"
    paths = [p for p in fs.ls(root, detail=False) if p.endswith(".parquet")]

    def index_shard(path: str) -> list[dict[str, Any]]:
        out = []
        with fs.open(path, block_size=1 << 20) as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(rg, columns=["file_id", "label"]).to_pydict()
                out += [
                    {"file_id": str(f), "label": str(lb or ""), "path": path, "rg": rg}
                    for f, lb in zip(t["file_id"], t["label"])
                ]
        return out

    columns = {mod: MODALITIES[mod] for mod in modalities}
    if include_gt_stl:
        columns["gt_stl"] = ("stl", "stl")

    def fetch_group(job: tuple[str, str, int, set[str]]) -> None:
        split, path, rg, wanted = job
        with fs.open(path, block_size=1 << 20) as fh:
            table = pq.ParquetFile(fh).read_row_group(
                rg, columns=["file_id", *sorted({c for c, _ in columns.values()})]
            )
        ids = table.column("file_id").to_pylist()
        for i, fid in enumerate(ids):
            if str(fid) not in wanted:
                continue
            for name, (col, ext) in columns.items():
                val = table.column(col)[i].as_py()
                data = val.get("bytes") if isinstance(val, dict) else val
                if not data:
                    raise RuntimeError(f"{split}/{fid}: column {col!r} is empty")
                dst = out_dir / name / split / f"{fid}.{ext}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)

    manifest: dict[str, Any] = {
        "repo": repo,
        "revision": revision,
        "seed": seed,
        "per_split": per_split,
        "modalities": modalities,
        "splits": {},
    }
    with ThreadPoolExecutor(max_workers=workers) as ex:
        shards = {s: [p for p in paths if p.rsplit("/", 1)[1].startswith(HF_FILE_PREFIX[s] + "-")] for s in splits}
        futures = {s: [ex.submit(index_shard, p) for p in shards[s]] for s in splits}
        jobs = []
        for split in splits:
            rows = [r for f in futures[split] for r in f.result()]
            picked = stratified_sample(rows, per_split, seed)
            groups: dict[tuple[str, int], set[str]] = defaultdict(set)
            for r in picked:
                groups[(r["path"], r["rg"])].add(r["file_id"])
            jobs += [(split, path, rg, ids) for (path, rg), ids in groups.items()]
            labels: dict[str, int] = defaultdict(int)
            for r in picked:
                labels[r["label"]] += 1
            manifest["splits"][split] = {
                "count": len(picked),
                "labels": dict(labels),
                "samples": [{"file_id": r["file_id"], "label": r["label"]} for r in picked],
            }
            print(f"[{split}] indexed {len(rows)} rows, picked {len(picked)} {dict(labels)}", flush=True)
        list(ex.map(fetch_group, jobs))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved pilot -> {out_dir}", flush=True)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--splits", nargs="+", choices=list(ALL_SPLITS), default=list(ALL_SPLITS))
    ap.add_argument("--modalities", nargs="+", choices=list(MODALITIES), default=["singleview"])
    ap.add_argument("--per-split", type=int, default=10, help="Samples per split (default: 10)")
    ap.add_argument("--seed", type=int, default=0)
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
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
