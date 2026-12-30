"""Persistent warm `partup session` client and mesh export helpers for cadbench-pd."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_partup(explicit: Path | str | None = None) -> Path:
    """Resolve the pinned `.partup/bin/partup` binary, env `PARTUP_BIN`, or PATH."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("PARTUP_BIN"):
        candidates.append(Path(os.environ["PARTUP_BIN"]))
    candidates.append(REPO_ROOT / ".partup" / "bin" / "partup")
    on_path = shutil.which("partup")
    if on_path:
        candidates.append(Path(on_path))
    for p in candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p.resolve()
    raise FileNotFoundError(
        "partup binary not found. Run `tools/install_partup.sh --sync-ref` or pass --partup."
    )


class PartupSession:
    """Persistent newline-delimited JSON session keeping PartUp caches warm."""

    def __init__(self, partup_bin: Path | str | None = None, max_cache_mb: int = 256) -> None:
        self.partup_bin = find_partup(partup_bin)
        self.max_cache_mb = max_cache_mb
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0

    def __enter__(self) -> "PartupSession":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [str(self.partup_bin), "session", "--max-cache-mb", str(self.max_cache_mb)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            if self._proc.stdout and not self._proc.stdout.closed:
                self._proc.stdout.close()
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None

    def call(self, op: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._req_id += 1
        req: dict[str, Any] = {"id": f"r{self._req_id}", "op": op}
        if params is not None:
            req["params"] = params
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        # A build that hangs would block forever; the official scorer allows 30 s per sample.
        watchdog = threading.Timer(60, self._proc.kill)
        watchdog.start()
        try:
            line = self._proc.stdout.readline()
        finally:
            watchdog.cancel()
        if not line:
            self.close()
            raise RuntimeError(f"partup crashed or took over 60 s during op={op}")
        resp = json.loads(line)
        return resp.get("result", resp)

    def build_verify_render(
        self,
        source: str,
        *,
        base_dir: Path | str | None = None,
        output_step: Path | str | None = None,
        output_stl: Path | str | None = None,
        renders: list[dict[str, Any]] | None = None,
        audit: bool = True,
        verify_step: bool = False,
        compact: bool = True,
        force: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "source": source,
            "audit": audit,
            "verify_step": verify_step,
            "compact": compact,
            "force": force,
        }
        if base_dir is not None:
            params["base_dir"] = str(base_dir)
        if output_step is not None:
            params["output_step"] = str(output_step)
        if output_stl is not None:
            params["output_stl"] = str(output_stl)
        if renders:
            params["renders"] = renders
        return self.call("build_verify_render", params)

    def compile_to_trimesh(self, source: str) -> tuple[Any, dict[str, Any]]:
        """Compile Partdown source into a `trimesh.Trimesh` (returns `(mesh, build_res)`).

        Uses native `output_stl` when supported by the pinned `partup` binary
        (pzfreo/partup#298), falling back cleanly to STEP -> CadQuery -> STL.
        """
        import trimesh

        with tempfile.TemporaryDirectory(prefix="cadbench_pd_mesh_") as tmp:
            tdir = Path(tmp)
            stl_path = tdir / "out.stl"
            step_path = tdir / "out.step"

            # Attempt native STL export first if supported; fall back to STEP if ignored/rejected.
            res = self.build_verify_render(
                source,
                base_dir=tdir,
                output_step=step_path,
                output_stl=stl_path,
                audit=False,
                verify_step=False,
            )
            if not res.get("ok"):
                # Retry without output_stl in case older partup rejects unknown param
                errs = res.get("errors") or []
                if any("output_stl" in str(e) for e in errs):
                    res = self.build_verify_render(
                        source,
                        base_dir=tdir,
                        output_step=step_path,
                        audit=False,
                        verify_step=False,
                    )
                if not res.get("ok"):
                    return None, res

            if stl_path.is_file() and stl_path.stat().st_size > 0:
                mesh = trimesh.load(str(stl_path), force="mesh")
                return mesh, res

            if not step_path.is_file() or step_path.stat().st_size == 0:
                return None, res

            # Fallback STEP -> STL via cadquery (standard in CADBench conda env)
            try:
                import cadquery as cq  # type: ignore

                shape = cq.importers.importStep(str(step_path))
                cq.exporters.export(shape, str(stl_path))
                mesh = trimesh.load(str(stl_path), force="mesh")
                return mesh, res
            except ImportError as exc:
                raise RuntimeError(
                    "Native STL export unavailable in this partup build and `cadquery` is not installed "
                    "for STEP->STL fallback. Upgrade partup (pzfreo/partup#298) or run in the CADBench conda env."
                ) from exc
