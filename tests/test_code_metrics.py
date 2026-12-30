"""Unit tests for Partdown CADBench-compatible code metrics."""

import unittest

from cadbench_pd.code_metrics import (
    compute_code_metrics,
    count_lines,
    count_operations,
    count_tokens,
    strip_comments,
)

SAMPLE_PARTDOWN = """\
// Simple mounting plate with center bore and 4 corner holes
partdown 2
part "Plate" {
  param w: length = 80
  param h: length = 60
  sketch footprint on xy {
    outline = rect(w, h)
  }
  base = extrude(footprint, 10)
  // center bore
  bore = hole(base.top, at: [[0, 0]], d: 20)
  bolts = spin(hole(base.top, at: [[25, 0]], d: 6), count: 4)
  done = fillet(edges(base.top), 1)
}
"""


class CodeMetricsTests(unittest.TestCase):
    def test_strip_comments_preserves_strings(self) -> None:
        src = 'part "a // not a comment" { // real comment\n  /* block */\n  x = 1\n}\n'
        cleaned = strip_comments(src)
        self.assertIn('"a // not a comment"', cleaned)
        self.assertNotIn("real comment", cleaned)
        self.assertNotIn("block", cleaned)

    def test_counts_tokens_lines_and_operations(self) -> None:
        cm = compute_code_metrics(SAMPLE_PARTDOWN)
        self.assertGreater(cm["token_count"], 40)
        self.assertEqual(cm["line_count"], 12)
        ops = count_operations(SAMPLE_PARTDOWN)
        d = ops["detailed_operations"]
        self.assertEqual(d.get("part"), 1)
        self.assertEqual(d.get("param"), 2)
        self.assertEqual(d.get("sketch"), 1)
        self.assertEqual(d.get("rect"), 1)
        self.assertEqual(d.get("extrude"), 1)
        self.assertEqual(d.get("hole"), 2)
        self.assertEqual(d.get("spin"), 1)
        self.assertEqual(d.get("fillet"), 1)
        self.assertGreaterEqual(ops["total_operations"], 10)
        self.assertEqual(cm["total_operations"], ops["total_operations"])

    def test_named_args_not_double_counted_as_ops(self) -> None:
        src = 'partdown 2\npart "A" {\n  sketch s on xy { p = rect(10, 10) }\n  b = extrude(s, 5)\n  f = fillet(edges(near: [0,0,5]), 1)\n}\n'
        ops = count_operations(src)["detailed_operations"]
        # `near:` is a named argument key, not an operation call
        self.assertNotIn("near", ops)
        self.assertEqual(ops.get("edges"), 1)

    def test_empty_inputs(self) -> None:
        self.assertEqual(count_tokens(""), 0)
        self.assertEqual(count_lines(""), 0)
        self.assertEqual(compute_code_metrics("")["total_operations"], 0)

    def test_pattern_and_selector_ops_are_counted(self) -> None:
        code = "h = hole(b.end, at: ring(center: [0,0], d: 36, count: 6), d: 4)\nk = stroke([[0,0],[1,0]], width: 1)"
        self.assertEqual(count_operations(code)["total_operations"], 4)  # hole, .end, ring, stroke


if __name__ == "__main__":
    unittest.main()
