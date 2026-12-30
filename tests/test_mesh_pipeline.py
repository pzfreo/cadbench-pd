"""Mesh-to-CAD measurement, comparison, Codex parsing and improvement-loop tests."""

import json
import tempfile
import unittest
from pathlib import Path

from cadbench_pd.generate import generate_one_mesh, parse_codex_events
from cadbench_pd.partup_session import PartupSession, find_partup

try:
    import manifold3d  # noqa: F401
    import trimesh

    from cadbench_pd import mesh_input as mi
except ImportError:
    trimesh = None


def events(*items: dict) -> str:
    done = {"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 3}}
    return "\n".join(json.dumps(e) for e in [*({"type": "item.completed", "item": i} for i in items), done])


class CodexParsingTests(unittest.TestCase):
    def test_answer_and_usage(self) -> None:
        text, usage = parse_codex_events(events(
            {"type": "error", "message": "Code Mode is unavailable"}, {"type": "agent_message", "text": "hi"}))
        self.assertEqual(text, "hi")
        self.assertEqual((usage["input_tokens"], usage["cache_read_tokens"]), (6, 4))

    def test_tool_use_and_empty_replies_are_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "used a tool"):
            parse_codex_events(events({"type": "command_execution"}, {"type": "agent_message", "text": "hi"}))
        with self.assertRaisesRegex(RuntimeError, "no answer"):
            parse_codex_events('{"type":"turn.failed","error":"limit"}')


@unittest.skipIf(trimesh is None, "needs the eval extra")
class MeshTests(unittest.TestCase):
    def test_compare_identical_and_smaller(self) -> None:
        target = mi.Target(trimesh.creation.box((100, 60, 20)))
        same = target.compare(trimesh.creation.box((100, 60, 20)))
        self.assertAlmostEqual(same["iou"], 1.0, places=4)
        self.assertGreater(same["surface"], 0.99)
        half = target.compare(trimesh.creation.box((100, 60, 10)))
        self.assertAlmostEqual(half["iou"], 0.5, places=3)
        self.assertEqual((len(half["missing"]), len(half["extra"])), (2, 0))

    def test_describe_reports_size_and_bore(self) -> None:
        text = mi.describe(trimesh.creation.annulus(r_min=10, r_max=50, height=20, sections=128))
        self.assertIn("100.00 x 100.00 x 20.00", text)
        self.assertIn("hole area=", text)
        self.assertIn("d=20.00", text)

    def test_loop_repairs_improves_and_keeps_best(self) -> None:
        try:
            partup = find_partup()
        except FileNotFoundError:
            self.skipTest("partup binary unavailable")

        def box(h: float) -> str:
            return f'partdown 2\npart "M" {{\n  sketch s on xy {{ r = rect(100, 60) }}\n  b = extrude(s, {h}, both: true)\n}}\n'

        replies = ['partdown 2\npart "M" { b = extrude(rect(1, 1), 1) }', 'partdown 2\npart "M" { b = import("mesh.stl") }',
                   box(15), box(5), box(20)]
        prompts: list[str] = []

        class Scripted:
            def generate(self, _system: str, text: str, _images: list) -> tuple[str, dict]:
                prompts.append(text)
                return replies[len(prompts) - 1], {"output_tokens": 1}

        with tempfile.TemporaryDirectory() as tmp, PartupSession(partup) as sess:
            path = Path(tmp) / "s.stl"
            trimesh.creation.box((2, 1.2, 0.4)).export(path)
            tmpl = "{TARGET}\n{CODE}\n{REPORT}\n{NOTE}"
            out = generate_one_mesh("s", path, "mesh", Scripted(), sess, "", tmpl, max_rounds=5)  # type: ignore[arg-type]
            capped = prompts[:]
            prompts.clear()
            worse = generate_one_mesh("s", path, "mesh", Scripted(), sess, "", tmpl, max_rounds=4)  # type: ignore[arg-type]
        self.assertEqual([r["ok"] for r in out["rounds"]], [False, False, True, True, True])
        self.assertFalse(out["first_draft_ok"])
        self.assertEqual(out["best_round"], 4)
        self.assertIn("did not compile", capped[1])
        self.assertIn("not allowed", capped[2])
        self.assertIn("MISSING", capped[3])
        self.assertIn("matched worse", capped[4])
        self.assertIn("extrude(s, 15,", worse["generated"])  # the worse last attempt is not kept


if __name__ == "__main__":
    unittest.main()
