"""Measure, draw and compare meshes for Mesh-to-CAD generation.

Everything here reads only the benchmark's input mesh (`mesh/` or `noisy_mesh/`)
and the candidate's own mesh. Needs the `eval` extra (numpy, trimesh, manifold3d,
pymeshlab, scipy, Pillow).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

AXES = "xyz"
SIZE_MM = 100.0
_DENSE = 200_000


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Load a mesh centred on the origin with its largest dimension scaled to 100 mm."""
    m = trimesh.load(str(path), force="mesh")
    m.apply_translation(-m.bounds.mean(axis=0))
    m.apply_scale(SIZE_MM / float(m.extents.max()))
    return m


# --- measurements -----------------------------------------------------------


def _simplify(pts: np.ndarray, tol: float) -> np.ndarray:
    """Ramer-Douglas-Peucker on a closed loop (no repeated end point)."""
    far = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))
    ring = np.vstack([pts, pts[:1]])
    keep = {0, far, len(pts)}
    stack = [(0, far), (far, len(pts))]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = ring[b] - ring[a]
        rel = ring[a + 1 : b] - ring[a]
        n = float(np.linalg.norm(seg))
        d = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / n if n > 1e-9 else np.linalg.norm(rel, axis=1)
        i = int(np.argmax(d))
        if d[i] > tol:
            mid = a + 1 + i
            keep.add(mid)
            stack += [(a, mid), (mid, b)]
    out = pts[sorted(k for k in keep if k < len(pts))]
    # Start vertices are arbitrary: drop one that lies on a straight run.
    if len(out) > 3:
        p, q, r = out[-1], out[0], out[1]
        s = r - p
        if abs(s[0] * (q - p)[1] - s[1] * (q - p)[0]) <= tol * max(float(np.linalg.norm(s)), 1e-9):
            out = out[1:]
    return out


def _area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _contains(poly: np.ndarray, p: np.ndarray) -> bool:
    a, b = poly, np.roll(poly, -1, axis=0)
    cross = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    a, b = a[cross], b[cross]
    xs = a[:, 0] + (p[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return bool(np.count_nonzero(xs > p[0]) % 2)


def _repeats(pts: np.ndarray) -> tuple[int, np.ndarray]:
    """Largest n for which the loop maps onto itself under a 1/n turn, and its centre."""
    from scipy.spatial import cKDTree

    ring = np.vstack([pts, pts[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
    at = np.linspace(0, s[-1], 4000, endpoint=False)
    dense = np.column_stack([np.interp(at, s, ring[:, i]) for i in (0, 1)])
    c = dense.mean(axis=0)
    tree, tol = cKDTree(dense), max(0.1, s[-1] / 4000)
    for n in range(60, 2, -1):
        a = 2 * np.pi / n
        rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        if tree.query((dense[::5] - c) @ rot + c)[0].max() < tol:
            return n, c
    return 1, c


def _describe_loop(pts: np.ndarray) -> str:
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    c, half = (lo + hi) / 2, (hi - lo) / 2
    if len(pts) >= 8 and abs(half[0] - half[1]) < 0.02 * half.max() + 0.02:
        r = np.linalg.norm(pts - c, axis=1)
        if np.ptp(r) < 0.02 * r.max() + 0.03:
            return f"circle center=[{c[0]:.2f},{c[1]:.2f}] d={2 * r.max():.2f}"
    tol = min(0.15, 0.03 * float(max(min(half) * 2, 0.05)))
    s = _simplify(pts, tol)
    if len(s) > 16:
        n, mid = _repeats(pts)
        if n > 2:
            if _area(s) < 0:
                s = s[::-1]
            s = np.roll(s, -int(np.argmax(np.linalg.norm(s - mid, axis=1))), axis=0)
            part = s[: len(s) // n + 2]
            rel = part - mid
            body = ",".join(
                f"[{np.hypot(*q):.2f},{np.degrees(np.arctan2(q[1], q[0])):.1f}]" for q in rel[:60]
            )
            return (
                f"outline repeating {n} times around [{mid[0]:.2f},{mid[1]:.2f}]; "
                f"one repeat as [radius, angle in degrees]: {body}"
            )
    while len(s) > 90:
        tol *= 1.3
        s = _simplify(pts, tol)
    if _area(s) < 0:
        s = s[::-1]
    s = np.roll(s, -int(np.lexsort((s[:, 1].round(2), s[:, 0].round(2)))[0]), axis=0)
    body = ",".join(f"[{p[0]:.2f},{p[1]:.2f}]" for p in s)
    return f"polygon({len(s)} points, within {tol:.2f} mm) {body}"


def section(mesh: trimesh.Trimesh, axis: int, at: float) -> list[dict[str, Any]]:
    """Closed loops of the cross-section at `axis = at`, largest first."""
    normal = np.eye(3)[axis]
    path = mesh.section(plane_origin=normal * at, plane_normal=normal)
    if path is None:
        return []
    keep = [i for i in range(3) if i != axis]
    raw = []
    for loop in path.discrete:
        pts = np.asarray(loop)[:, keep]
        if len(pts) > 3 and np.linalg.norm(pts[0] - pts[-1]) < 1e-3:
            pts = pts[:-1]
            if abs(_area(pts)) > 1e-3:
                raw.append(pts)
    raw.sort(key=lambda p: -abs(_area(p)))
    return [
        {
            "pts": p,
            "area": abs(_area(p)),
            "hole": sum(_contains(q, p[0]) for q in raw[:i]) % 2 == 1,
        }
        for i, p in enumerate(raw)
    ]


def _levels(mesh: trimesh.Trimesh, axis: int) -> list[tuple[float, str, float]]:
    """Flat faces perpendicular to an axis: (position, facing, area)."""
    n = mesh.face_normals[:, axis]
    flat = np.abs(n) > 0.9999
    if not flat.any():
        return []
    pos = mesh.triangles_center[flat, axis]
    areas, signs = mesh.area_faces[flat], np.sign(n[flat])
    acc: dict[tuple[float, str], float] = defaultdict(float)
    for p, s, a in zip(np.round(pos, 2), signs, areas):
        acc[(float(p), "+" if s > 0 else "-")] += float(a)
    big = [(p, s, a) for (p, s), a in acc.items() if a > 2e-4 * mesh.area]
    big.sort(key=lambda t: -t[2])
    return sorted(big[:16])


def describe(mesh: trimesh.Trimesh, per_axis: int = 5) -> str:
    """Text measurements of a mesh: size, flat faces and cross-sections."""
    e = mesh.extents
    lines = [
        f"size x,y,z = {e[0]:.2f} x {e[1]:.2f} x {e[2]:.2f} mm, centred on the origin",
        f"volume = {abs(mesh.volume):.1f} mm3 ({100 * abs(mesh.volume) / float(np.prod(e)):.1f}% of the bounding box), "
        f"surface area = {mesh.area:.1f} mm2",
    ]
    if mesh.is_watertight:
        lines.append(f"separate surfaces = {mesh.body_count}, Euler number = {mesh.euler_number}")
    for ax in range(3):
        lv = _levels(mesh, ax)
        name = AXES[ax]
        lines.append(f"\nFlat faces perpendicular to {name} (position, facing, area): " + (
            "; ".join(f"{name}={p:.2f} {s}{name} {a:.1f}" for p, s, a in lv) or "none"))
        lo, hi = mesh.bounds[0][ax], mesh.bounds[1][ax]
        cuts = sorted({lo, hi, *(p for p, _, _ in lv)})
        slabs = [(b - a, (a + b) / 2) for a, b in zip(cuts, cuts[1:]) if b - a > 0.002 * (hi - lo)]
        slabs.sort(reverse=True)
        picks = [m for _, m in slabs[:per_axis]]
        if len(picks) < 3:  # Tapered or curved along this axis: sample it evenly as well.
            picks += [lo + f * (hi - lo) for f in (0.03, 0.25, 0.75, 0.97)]
        u, v = (AXES[i] for i in range(3) if i != ax)
        prev = None
        seen: dict[str, str] = {}
        for at in sorted(picks):
            loops = section(mesh, ax, float(at))
            if not loops:
                continue
            rows = []
            for lp in loops[:14]:
                kind, shape = "hole" if lp["hole"] else "solid", _describe_loop(lp["pts"])
                if shape in seen and not shape.startswith("circle"):
                    shape = f"same outline as {seen[shape]}"
                elif not shape.startswith("circle"):
                    seen[shape] = f"{name.upper()}{len(seen) + 1}"
                    shape = f"{seen[shape]} = {shape}"
                rows.append(f"  {kind} area={lp['area']:.1f} {shape}")
            text = "\n".join(rows)
            if len(loops) > 14:
                text += f"\n  ... and {len(loops) - 14} smaller loops"
            lines.append(f"Section {name}={at:.2f}, coordinates [{u},{v}]:" + (
                " same as previous section" if text == prev else "\n" + text))
            prev = text
    return "\n".join(lines)


# --- drawing ----------------------------------------------------------------

_VIEWS = {
    "front (from -y)": ([1, 0, 0], [0, 0, 1]),
    "right (from +x)": ([0, 1, 0], [0, 0, 1]),
    "top (from +z)": ([1, 0, 0], [0, 1, 0]),
    "iso (+x -y +z)": ([1, 1, 0], [-1, 1, 2]),
    "back (from +y)": ([-1, 0, 0], [0, 0, 1]),
    "left (from -x)": ([0, -1, 0], [0, 0, 1]),
    "bottom (from -z)": ([1, 0, 0], [0, -1, 0]),
    "iso (-x +y -z)": ([-1, -1, 0], [-1, 1, -2]),
}


def draw_sheet(mesh: trimesh.Trimesh, out: Path, tile: int = 360) -> Path:
    """Eight shaded orthographic views drawn from surface samples (any mesh size)."""
    from PIL import Image, ImageDraw

    pts, fid = trimesh.sample.sample_surface(mesh, 1_500_000, seed=0)
    nrm = mesh.face_normals[fid]
    span = float(np.linalg.norm(mesh.extents)) * 1.04
    sheet = Image.new("RGB", (tile * 4, (tile + 18) * 2), "white")
    pen = ImageDraw.Draw(sheet)
    for k, (name, (right, up)) in enumerate(_VIEWS.items()):
        r = np.array(right, float) / np.linalg.norm(right)
        u = np.array(up, float) / np.linalg.norm(up)
        d = np.cross(r, u)  # towards the viewer
        px = np.clip(((pts @ r) / span + 0.5) * tile, 0, tile - 1).astype(int)
        py = np.clip((0.5 - (pts @ u) / span) * tile, 0, tile - 1).astype(int)
        depth = pts @ d
        cell = py * tile + px
        order = np.argsort(depth)  # nearest written last
        near = np.full(tile * tile, -np.inf)
        near[cell[order]] = depth[order]
        img = np.full((tile * tile, 3), 255.0)
        shade = 70 + 150 * np.clip(nrm @ (d * 0.75 + u * 0.5 + r * 0.25), 0, 1)
        img[cell[order]] = (shade[order, None] * np.array([0.82, 0.92, 1.0])).clip(0, 255)
        z = near.reshape(tile, tile)
        z = np.where(np.isfinite(z), z, -span)
        edge = np.zeros((tile, tile), bool)
        for ax in (0, 1):
            step = np.abs(np.diff(z, axis=ax)) > 0.02 * span
            edge[(slice(0, -1), slice(None)) if ax == 0 else (slice(None), slice(0, -1))] |= step
        img = img.reshape(tile, tile, 3)
        img[edge] = 20
        x0, y0 = (k % 4) * tile, (k // 4) * (tile + 18)
        sheet.paste(Image.fromarray(img.astype(np.uint8)), (x0, y0 + 18))
        pen.text((x0 + 4, y0 + 3), name, fill="black")
    sheet.save(out)
    return out


# --- comparison -------------------------------------------------------------


def to_manifold(mesh: trimesh.Trimesh) -> Any:
    """manifold3d solid; meshes with holes or bad edges are alpha-wrapped first."""
    import manifold3d as m3

    def build(m: trimesh.Trimesh) -> Any:
        return m3.Manifold(m3.Mesh(
            vert_properties=np.asarray(m.vertices, dtype=np.float32),
            tri_verts=np.asarray(m.faces, dtype=np.uint32),
        ))

    try:
        man = build(mesh)
        if man.status() == m3.Error.NoError and man.volume() > 0:
            return man
    except Exception:  # manifold3d raises on some non-manifold input instead of setting status()
        pass
    import pymeshlab as pml

    ms = pml.MeshSet()
    ms.add_mesh(pml.Mesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int32)))
    ms.apply_filter("generate_alpha_wrap")
    cm = ms.current_mesh()
    man = build(trimesh.Trimesh(cm.vertex_matrix(), cm.face_matrix(), process=False))
    if man.status() != m3.Error.NoError or man.volume() <= 0:
        raise RuntimeError("mesh could not be made solid")
    return man


class Target:
    """The input mesh, prepared once for repeated comparison."""

    def __init__(self, mesh: trimesh.Trimesh) -> None:
        self.mesh = mesh
        self.solid = to_manifold(mesh)
        # Match sparse points against dense ones, so identical shapes score 1.0.
        self.points = trimesh.sample.sample_surface(mesh, _DENSE, seed=0)[0]

    def compare(self, cand: trimesh.Trimesh) -> dict[str, Any]:
        from scipy.spatial import cKDTree

        other = to_manifold(cand)
        missing, extra = self.solid - other, other - self.solid
        union = other.volume() + missing.volume()
        pts = trimesh.sample.sample_surface(cand, _DENSE, seed=1)[0]
        tol = 0.02 * SIZE_MM / 2  # CADBench surface threshold on a [-1, 1] box
        a = float(np.mean(cKDTree(pts).query(self.points[:10_000])[0] < tol))
        b = float(np.mean(cKDTree(self.points).query(pts[:10_000])[0] < tol))
        iou = max(0.0, 1 - (missing.volume() + extra.volume()) / union)
        return {
            "iou": iou,
            "surface": (a + b) / 2,
            "score": (iou + (a + b) / 2) / 2,
            "missing": _regions(missing, self.solid.volume()),
            "extra": _regions(extra, self.solid.volume()),
            "size": [round(float(x), 2) for x in cand.extents],
            "bounds": np.round(cand.bounds, 2).tolist(),
        }


def _regions(man: Any, ref: float, limit: int = 6) -> list[str]:
    out = []
    for part in sorted(man.decompose(), key=lambda p: -p.volume())[:limit]:
        pct = 100 * part.volume() / ref
        if pct < 0.05:
            break
        b = part.bounding_box()
        out.append(
            f"{pct:.1f}% of target volume in x[{b[0]:.2f},{b[3]:.2f}] y[{b[1]:.2f},{b[4]:.2f}] z[{b[2]:.2f},{b[5]:.2f}]"
        )
    return out


def report(cmp: dict[str, Any]) -> str:
    def block(title: str, rows: list[str]) -> str:
        return f"{title}:" + ("".join(f"\n- {r}" for r in rows) or " nothing significant")

    return "\n".join([
        f"volume overlap (IoU) = {cmp['iou']:.3f}, surface match = {cmp['surface']:.3f} (1.000 is perfect)",
        f"your size = {cmp['size']}, your bounds = {cmp['bounds']}",
        block("Material MISSING from your model", cmp["missing"]),
        block("EXTRA material in your model", cmp["extra"]),
    ])
