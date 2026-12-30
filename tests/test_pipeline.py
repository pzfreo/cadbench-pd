"""End-to-end mock generation + PartUp session + local evaluation tests."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from cadbench_pd.evaluate import evaluate_jsonl
from cadbench_pd.generate import extract_partdown, run_generation
from cadbench_pd.partup_session import PartupSession, find_partup


class PipelineTests(unittest.TestCase):
    def test_extract_partdown_variants(self) -> None:
        fenced = "Here is the code:\n```partdown\npartdown 2\npart \"A\" {}\n```\nDone."
        self.assertTrue(extract_partdown(fenced).startswith("partdown 2"))
        raw = "partdown 2\npart \"B\" {}"
        self.assertTrue(extract_partdown(raw).startswith("partdown 2"))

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

                rep = evaluate_jsonl(jsonl_path, partup_bin, geometry=False)
                self.assertEqual(rep["count"], 2)
                self.assertEqual(rep["vsr"], 1.0)
                self.assertGreater(rep["token_count_success_median"], 15)
                self.assertGreaterEqual(rep["total_operations_success_median"], 4)
            finally:
                import shutil

                shutil.rmtree(out_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
