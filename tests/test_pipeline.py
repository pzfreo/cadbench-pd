"""End-to-end mock generation + PartUp session + local evaluation tests."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from cadbench_pd.evaluate import summarize
from cadbench_pd.fetch_pilot import stratified_sample
from cadbench_pd.generate import extract_partdown, run_generation
from cadbench_pd.partup_session import PartupSession, find_partup


class PipelineTests(unittest.TestCase):
    def test_extract_partdown_variants(self) -> None:
        fenced = "Here is the code:\n```partdown\npartdown 2\npart \"A\" {}\n```\nDone."
        self.assertTrue(extract_partdown(fenced).startswith("partdown 2"))
        raw = "partdown 2\npart \"B\" {}"
        self.assertTrue(extract_partdown(raw).startswith("partdown 2"))

    def test_stratified_sample_is_balanced_and_seeded(self) -> None:
        rows = [{"file_id": str(i), "label": lb} for lb in ("easy", "hard", "medium") for i in range(50)]
        a = stratified_sample(rows, 10, seed=0)
        self.assertEqual(a, stratified_sample(rows, 10, seed=0))
        self.assertNotEqual(a, stratified_sample(rows, 10, seed=1))
        counts = [sum(r["label"] == lb for r in a) for lb in ("easy", "medium", "hard")]
        self.assertEqual(counts, [4, 3, 3])

    def test_summarize_matches_official_aggregation(self) -> None:
        def row(label: str, iou: float, status: int = 1) -> dict:
            return {"label": label, "status": status, "Aligned IoU": iou, "Aligned Surface IoU": iou,
                    "Aligned Chamfer Distance": 0.1 if status == 1 else float("nan"),
                    "token_count": 10 if status == 1 else 999, "total_operations": 2}
        fam = summarize({"benchB": [row("easy", 0.8), row("easy", 0.6), row("hard", 0.4), row("hard", 0.0, 0)]})
        f = fam["families"]["benchB"]
        self.assertAlmostEqual(f["iou"], (0.7 + 0.2) / 2)  # failures count as 0
        self.assertAlmostEqual(f["vsr"], 0.75)
        self.assertAlmostEqual(f["cd"], 0.1)  # successes only
        self.assertEqual(f["tokens"], 10)

    def test_live_partup_session_and_mock_pipeline(self) -> None:
        try:
            partup_bin = find_partup()
        except FileNotFoundError:
            self.skipTest("partup binary unavailable in environment")

        # 1. Direct session compile check
        with PartupSession(partup_bin) as sess:
            res = sess.build_verify_render(
                'partdown 2\npart "Box" {\n  sketch s on xy {\n    p = rect(40, 30)\n  }\n  b = extrude(s, 15)\n}\n',
                audit=True,
            )
            self.assertTrue(res.get("ok"), f"compile failed: {res}")
            self.assertEqual(res.get("solids"), 1)
            self.assertAlmostEqual(float(res.get("volume_mm3")), 40.0 * 30.0 * 15.0, delta=1.0)

        # 2. Full mock generation + evaluation pipeline
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            data_dir = tdir / "benchmark_data"
            img_dir = data_dir / "singleview" / "benchB"
            img_dir.mkdir(parents=True)
            # Minimal valid 1x1 PNG bytes
            png_1x1 = bytes.fromhex(
                "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
                "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
            )
            (img_dir / "00000001.png").write_bytes(png_1x1)
            (img_dir / "00000002.png").write_bytes(png_1x1)

            out_root = run_generation(
                data_dir=data_dir,
                modality="singleview",
                splits=["benchB"],
                run_name=f"test_mock_{os.getpid()}",
                provider="mock",
                model="mock",
                partup_bin=partup_bin,
                max_repair_turns=1,
                visual_critique=True,
                jobs=2,
                resume=False,
            )
            try:
                jsonl_path = out_root / "singleview" / "r1" / "benchB.jsonl"
                self.assertTrue(jsonl_path.is_file())
                rows = [json.loads(ln) for ln in jsonl_path.read_text().splitlines() if ln.strip()]
                self.assertEqual([r["file_id"] for r in rows], ["00000001", "00000002"])
                self.assertTrue((out_root / "run_meta.json").is_file())
                meta = json.loads((out_root / "run_meta.json").read_text())
                self.assertEqual(meta["split_stats"]["benchB"]["compiled_ok"], 2)
                self.assertEqual(meta["errors"], [])
            finally:
                import shutil

                shutil.rmtree(out_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
