"""Lightweight 2-3-turn direct-API + warm `partup session` Partdown generator for CADBench.

Outputs CADBench-compliant JSONL files under:
  tested_models/<run>/<modality>/r1/<split>.jsonl
where each row is:
  {"file_id": "<stem>", "generated": "<partdown source>"}
alongside full provenance in `tested_models/<run>/run_meta.json`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import itertools
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .partup_session import PartupSession, find_partup
from .splits import ALL_SPLITS, IMAGE_MODALITIES, MODALITIES

REPO_ROOT = Path(__file__).resolve().parent.parent

_CODE_FENCE_RE = re.compile(r"```(?:partdown|part|pd)?\s*\n([\s\S]*?)```", re.IGNORECASE)


def extract_partdown(text: str) -> str:
    """Extract raw Partdown source from an LLM response."""
    if not text:
        return ""
    m = _CODE_FENCE_RE.search(text)
    if m:
        return m.group(1).strip() + "\n"
    idx = text.find("partdown ")
    if idx != -1:
        return text[idx:].strip() + "\n"
    return text.strip() + "\n"


def _b64_png(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


class LLMClient:
    """Minimal client for Anthropic, OpenAI and Gemini APIs, the Codex CLI, and an offline mock."""

    def __init__(
        self, provider: str, model: str, max_tokens: int = 8192, timeout: int = 120, effort: str = "high"
    ) -> None:
        self.effort = effort
        self.provider = provider.lower()
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path] | None = None,
    ) -> tuple[str, dict[str, int]]:
        imgs = [p for p in (image_paths or []) if p.is_file()]
        if self.provider == "mock":
            code = (
                'partdown 2\n'
                'part "MockBlock" {\n'
                '  sketch s on xy {\n'
                '    profile = rect(60, 40)\n'
                '  }\n'
                '  base = extrude(s, 25)\n'
                '  bore = hole(base.top, at: [[0, 0]], d: 14)\n'
                '}\n'
            )
            return f"```partdown\n{code}```\n", {"input_tokens": 0, "output_tokens": 0}
        if self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_text, imgs)
        if self.provider == "openai":
            return self._call_openai(system_prompt, user_text, imgs)
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_text, imgs)
        if self.provider == "codex":
            return self._call_codex(system_prompt, user_text, imgs)
        raise ValueError(f"Unsupported provider: {self.provider!r}")

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                if exc.code not in (408, 409, 429) and exc.code < 500 or attempt == 5:
                    raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
                wait = float(exc.headers.get("retry-after") or 2 ** (attempt + 1))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == 5:
                    raise
                wait = 2 ** (attempt + 1)
            time.sleep(min(wait, 60))
        raise AssertionError("unreachable")

    def _call_anthropic(self, system_prompt: str, user_text: str, imgs: list[Path]) -> tuple[str, dict[str, int]]:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        content: list[dict[str, Any]] = []
        for p in imgs:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": _b64_png(p)},
            })
        content.append({"type": "text", "text": user_text})
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
        }
        data = self._post_json(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            payload,
        )
        text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
        u = data.get("usage") or {}
        usage = {
            "input_tokens": int(u.get("input_tokens") or 0),
            "cache_read_tokens": int(u.get("cache_read_input_tokens") or 0),
            "cache_create_tokens": int(u.get("cache_creation_input_tokens") or 0),
            "output_tokens": int(u.get("output_tokens") or 0),
        }
        return text, usage

    def _call_openai(self, system_prompt: str, user_text: str, imgs: list[Path]) -> tuple[str, dict[str, int]]:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for p in imgs:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_b64_png(p)}"},
            })
        payload = {
            "model": self.model,
            "max_completion_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
        }
        data = self._post_json(
            "https://api.openai.com/v1/chat/completions",
            {"Authorization": f"Bearer {api_key}"},
            payload,
        )
        text = data["choices"][0]["message"]["content"]
        u = data.get("usage") or {}
        cached = int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
        usage = {
            "input_tokens": max(0, int(u.get("prompt_tokens") or 0) - cached),
            "cache_read_tokens": cached,
            "output_tokens": int(u.get("completion_tokens") or 0),
        }
        return text, usage

    def _call_codex(self, system_prompt: str, user_text: str, imgs: list[Path]) -> tuple[str, dict[str, int]]:
        """One tool-free turn on the user's ChatGPT login (API keys are removed from the environment)."""
        env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY")}
        with tempfile.TemporaryDirectory(prefix="cb_codex_") as tmp:
            sys_file = Path(tmp) / "system.txt"
            sys_file.write_text(system_prompt)
            work = Path(tmp) / "empty"
            work.mkdir()
            cmd = [
                "codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules",
                "--skip-git-repo-check", "-C", str(work), "-s", "read-only", "-m", self.model,
                "-c", f'model_reasoning_effort="{self.effort}"',
                "-c", f"model_instructions_file={json.dumps(str(sys_file))}",
                "-c", "project_doc_max_bytes=0", "-c", 'web_search="disabled"',
            ]
            for f in _CODEX_DISABLE:
                cmd += ["--disable", f]
            for p in imgs:
                cmd += ["-i", str(p)]
            for attempt in range(3):
                try:
                    r = subprocess.run(
                        [*cmd, "-"], input=user_text, capture_output=True, text=True, env=env, timeout=900
                    )
                    return parse_codex_events(r.stdout)
                except (RuntimeError, subprocess.TimeoutExpired) as exc:
                    if attempt == 2:
                        raise RuntimeError(f"codex failed: {exc}") from exc
                    time.sleep(10 * (attempt + 1))
        raise AssertionError("unreachable")

    def _call_gemini(self, system_prompt: str, user_text: str, imgs: list[Path]) -> tuple[str, dict[str, int]]:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set")
        parts: list[dict[str, Any]] = []
        for p in imgs:
            parts.append({"inline_data": {"mime_type": "image/png", "data": _b64_png(p)}})
        parts.append({"text": user_text})
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"maxOutputTokens": self.max_tokens},
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={api_key}"
        data = self._post_json(url, {}, payload)
        cands = data.get("candidates") or []
        text = ""
        if cands:
            text = "".join(p.get("text", "") for p in (cands[0].get("content") or {}).get("parts") or [])
        u = data.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(u.get("promptTokenCount") or 0),
            "cache_read_tokens": int(u.get("cachedContentTokenCount") or 0),
            "output_tokens": int(u.get("candidatesTokenCount") or 0),
        }
        return text, usage


# Codex features that would let the model read files, browse or call other services.
_CODEX_DISABLE = (
    "shell_tool", "unified_exec", "code_mode_host", "apps", "plugins", "multi_agent", "goals", "hooks",
    "image_generation", "view_image", "browser_use", "computer_use", "skill_search", "tool_suggest", "sleep_tool",
)


def parse_codex_events(stdout: str) -> tuple[str, dict[str, int]]:
    """Final message and token usage from `codex exec --json`; rejects any reply that used a tool."""
    text, usage, failure = "", {}, ""
    for ln in stdout.splitlines():
        if not ln.startswith("{"):
            continue
        ev = json.loads(ln)
        item = ev.get("item") or {}
        if ev.get("type") == "item.completed":
            kind = item.get("type")
            if kind == "agent_message":
                text = item.get("text") or ""
            elif kind not in ("reasoning", "error"):
                raise RuntimeError(f"codex used a tool ({kind}); reply discarded")
        elif ev.get("type") == "turn.completed":
            u = ev.get("usage") or {}
            cached = int(u.get("cached_input_tokens") or 0)
            usage = {
                "input_tokens": max(0, int(u.get("input_tokens") or 0) - cached),
                "cache_read_tokens": cached,
                "output_tokens": int(u.get("output_tokens") or 0),
                "reasoning_tokens": int(u.get("reasoning_output_tokens") or 0),
            }
        elif ev.get("type") in ("turn.failed", "error"):
            failure = str(ev.get("error") or ev.get("message"))
    if not text or not usage:
        raise RuntimeError(f"codex returned no answer: {failure or stdout[-300:]}")
    return text, usage


def _format_errors(build_res: dict[str, Any]) -> str:
    errs = build_res.get("errors") or []
    lines = []
    for e in errs[:6]:
        if isinstance(e, dict):
            loc = f"line {e['line']}" if e.get("line") else ""
            hint = f" (hint: {e['hint']})" if e.get("hint") else ""
            lines.append(f"- [{e.get('code', 'ERR')}] {loc} {e.get('message', '')}{hint}".strip())
        else:
            lines.append(f"- {e}")
    return "\n".join(lines) or "unknown compile error"


def _add_usage(dst: dict[str, int], src: dict[str, int]) -> None:
    for k, v in src.items():
        dst[k] = dst.get(k, 0) + int(v or 0)


def generate_one(
    file_id: str,
    input_path: Path,
    modality: str,
    client: LLMClient,
    session: PartupSession,
    system_prompt: str,
    critique_tmpl: str,
    max_repair_turns: int = 1,
    visual_critique: bool = False,
) -> dict[str, Any]:
    """Run lightweight draft -> compile/repair -> optional visual critique for one sample."""
    t0 = time.perf_counter()
    usage: dict[str, int] = {}
    turns = 0

    with tempfile.TemporaryDirectory(prefix=f"cb_pd_{file_id}_") as tmp:
        tdir = Path(tmp)
        input_images = [input_path]
        extra_user_text = f"Reconstruct sample `{file_id}` ({modality}) in clean Partdown 2."

        # Turn 1: initial Partdown draft
        turns += 1
        raw, u = client.generate(system_prompt, extra_user_text, input_images)
        _add_usage(usage, u)
        code = extract_partdown(raw)

        preview_png = tdir / "preview_sheet.png"
        renders = (
            [{"view": "sheet", "output": str(preview_png), "force": True, "inline_base64": False}]
            if visual_critique
            else []
        )
        res = session.build_verify_render(code, base_dir=tdir, audit=False, renders=renders)
        first_draft_ok = bool(res.get("ok"))

        # Repair loop if compile failed
        repairs = 0
        while (not res.get("ok")) and repairs < max_repair_turns:
            repairs += 1
            turns += 1
            err_txt = _format_errors(res)
            repair_prompt = (
                f"Your Partdown 2 code failed to compile with `partup`:\n{err_txt}\n\n"
                f"Previous code:\n```partdown\n{code}```\n\n"
                "Fix the error and output ONLY the corrected Partdown 2 program inside a ```partdown ... ``` block."
            )
            raw_fix, u = client.generate(system_prompt, repair_prompt, input_images)
            _add_usage(usage, u)
            cand_code = extract_partdown(raw_fix)
            cand_res = session.build_verify_render(cand_code, base_dir=tdir, audit=False, renders=renders)
            code, res = cand_code, cand_res

        best_code = code if res.get("ok") else code
        best_ok = bool(res.get("ok"))

        # Optional Turn 2: visual render-and-compare critique
        if visual_critique and best_ok and preview_png.is_file() and input_images:
            turns += 1
            crit_prompt = (
                critique_tmpl
                .replace("{DIMENSIONS}", str(res.get("dimensions_mm")))
                .replace("{FACES}", str(res.get("faces")))
                .replace("{SOLIDS}", str(res.get("solids")))
                .replace("{TOPOLOGY}", str(res.get("topology")))
                .replace("{CURRENT_CODE}", best_code)
            )
            raw_v2, u = client.generate(system_prompt, crit_prompt, [input_images[0], preview_png])
            _add_usage(usage, u)
            cand_code = extract_partdown(raw_v2)
            if cand_code and cand_code.strip() != best_code.strip():
                cand_res = session.build_verify_render(cand_code, base_dir=tdir, audit=False)
                if cand_res.get("ok") and (cand_res.get("solids") or 0) >= 1:
                    best_code = cand_code
                    res = cand_res

    return {
        "file_id": file_id,
        "generated": best_code,
        "ok": best_ok,
        "first_draft_ok": first_draft_ok,
        "turns": turns,
        "repairs": repairs,
        "wall_s": round(time.perf_counter() - t0, 3),
        "usage": usage,
    }


def generate_one_mesh(
    file_id: str,
    input_path: Path,
    modality: str,
    client: LLMClient,
    session: PartupSession,
    system_prompt: str,
    refine_tmpl: str,
    max_rounds: int = 4,
    good_enough: float = 0.985,
) -> dict[str, Any]:
    """Draft from measurements, then repair or improve against the input mesh; keep the best program."""
    from . import mesh_input as mi

    t0 = time.perf_counter()
    usage: dict[str, int] = {}
    rounds: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    code, error = "", ""

    with tempfile.TemporaryDirectory(prefix="cb_pd_mesh_") as tmp:
        tdir = Path(tmp)
        mesh = mi.load_mesh(input_path)
        target = mi.Target(mesh)
        sheet = mi.draw_sheet(mesh, tdir / "target.png")
        intro = f"Reconstruct this target mesh in Partdown 2.\n\n## Target measurements\n{mi.describe(mesh)}"

        for n in range(max_rounds):
            images = [sheet]
            if n == 0:
                prompt = intro
            elif best is None:
                prompt = (
                    f"{intro}\n\n## Your previous program did not compile\n```partdown\n{code}```\n"
                    f"Error:\n{error}\n\nReturn the complete corrected program only."
                )
            else:
                note = ""
                if error:
                    note = f"\nYour last attempt to improve it failed, so it was discarded:\n{error}\n"
                elif rounds[-1]["score"] < best["score"]:
                    note = (
                        f"\nYour last attempt to improve it matched worse (IoU {rounds[-1]['iou']:.3f}), "
                        "so it was discarded. Try a different correction.\n"
                    )
                prompt = (
                    refine_tmpl.replace("{TARGET}", intro)
                    .replace("{REPORT}", mi.report(best["cmp"]))
                    .replace("{NOTE}", note)
                    .replace("{CODE}", best["code"].rstrip())
                )
                images.append(best["sheet"])
            raw, u = client.generate(system_prompt, prompt, images)
            _add_usage(usage, u)
            code, error = extract_partdown(raw), ""
            row: dict[str, Any] = {"ok": False, "score": 0.0, "iou": 0.0, "surface": 0.0}
            rounds.append(row)
            if re.search(r"\bimport\b", code):
                error = "- `import` is not allowed"
            else:
                try:
                    cand, res = session.compile_to_trimesh(code)
                    if cand is None:
                        error = _format_errors(res)
                    else:
                        cmp = target.compare(cand)
                except Exception as exc:
                    error = f"- {exc}"
            if error:
                row["error"] = error[:400]
                continue
            row.update(ok=True, **{k: round(cmp[k], 4) for k in ("score", "iou", "surface")})
            if best is None or cmp["score"] > best["score"]:
                best = {
                    "code": code, "score": cmp["score"], "cmp": cmp, "round": n,
                    "sheet": mi.draw_sheet(cand, tdir / f"cand{n}.png"),
                }
            if min(best["cmp"]["iou"], best["cmp"]["surface"]) >= good_enough:
                break

    return {
        "file_id": file_id,
        "generated": best["code"] if best else code,
        "ok": best is not None,
        "first_draft_ok": rounds[0]["ok"],
        "turns": len(rounds),
        "best_round": best["round"] if best else None,
        "rounds": rounds,
        "wall_s": round(time.perf_counter() - t0, 3),
        "usage": usage,
    }


def _load_cheatsheet(partup_bin: Path) -> str:
    ref = REPO_ROOT / "reference" / "CHEATSHEET.md"
    if ref.is_file():
        return ref.read_text()
    return subprocess.check_output([str(partup_bin), "docs", "cheatsheet"], text=True)


def _read_rows(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {str(r["file_id"]): r for r in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def _codex_version() -> str:
    return subprocess.check_output(["codex", "--version"], text=True).strip().split()[-1]


def run_generation(
    data_dir: Path,
    modality: str,
    splits: list[str],
    run_name: str,
    provider: str,
    model: str,
    partup_bin: Path,
    max_repair_turns: int = 1,
    visual_critique: bool = False,
    jobs: int = 4,
    limit: int | None = None,
    resume: bool = True,
    effort: str = "high",
    max_rounds: int = 4,
) -> Path:
    _, ext = MODALITIES[modality]
    cheatsheet = _load_cheatsheet(partup_bin)
    prompt_file = "image_to_partdown.txt" if modality in IMAGE_MODALITIES else "mesh_to_partdown.txt"
    sys_tmpl = (REPO_ROOT / "prompts" / prompt_file).read_text()
    system_prompt = sys_tmpl.replace("{CHEATSHEET}", cheatsheet)
    critique_tmpl = (REPO_ROOT / "prompts" / "visual_critique.txt").read_text()
    refine_tmpl = (REPO_ROOT / "prompts" / "mesh_refine.txt").read_text()

    out_root = REPO_ROOT / "tested_models" / run_name
    r1_dir = out_root / modality / "r1"
    r1_dir.mkdir(parents=True, exist_ok=True)

    client = LLMClient(provider=provider, model=model, effort=effort)
    tls = threading.local()
    sessions: list[PartupSession] = []
    sess_lock = threading.Lock()

    def get_session() -> PartupSession:
        s = getattr(tls, "session", None)
        if s is None:
            s = PartupSession(partup_bin, max_cache_mb=256)
            s.start()
            tls.session = s
            with sess_lock:
                sessions.append(s)
        return s

    total_usage: dict[str, int] = {}
    split_stats: dict[str, Any] = {}
    errors: list[str] = []
    t_start = time.perf_counter()

    def _worker(p: Path) -> dict[str, Any]:
        if modality not in IMAGE_MODALITIES:
            return generate_one_mesh(
                file_id=p.stem, input_path=p, modality=modality, client=client,
                session=get_session(), system_prompt=system_prompt,
                refine_tmpl=refine_tmpl, max_rounds=max_rounds,
            )
        return generate_one(
            file_id=p.stem,
            input_path=p,
            modality=modality,
            client=client,
            session=get_session(),
            system_prompt=system_prompt,
            critique_tmpl=critique_tmpl,
            max_repair_turns=max_repair_turns,
            visual_critique=visual_critique,
        )

    try:
        todo: dict[str, list[Path]] = {}
        for split in splits:
            in_dir = data_dir / modality / split
            if not in_dir.is_dir():
                print(f"[{split}] skipping missing dir: {in_dir}", flush=True)
                continue
            files = sorted(in_dir.rglob(f"*.{ext}"))
            if limit is not None:
                files = files[:limit]
            jsonl_path = r1_dir / f"{split}.jsonl"
            if not resume:
                jsonl_path.unlink(missing_ok=True)
            done = set(_read_rows(jsonl_path))
            todo[split] = [p for p in files if p.stem not in done]
            split_stats[split] = {"resumed": len(files) - len(todo[split]), "results": []}
            print(f"[{split}] {len(files)} total ({len(done)} resumed, {len(todo[split])} to generate)", flush=True)

        # One queue over all splits, taking a sample from each in turn, so no worker waits for a split to finish.
        queue = [(s, p) for row in itertools.zip_longest(*todo.values()) for s, p in zip(todo, row) if p]
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_worker, p): (split, p) for split, p in queue}
            for n, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                split, p = futs[fut]
                try:
                    r = fut.result()
                except Exception as exc:
                    # Not written to the JSONL: re-running resumes just these samples.
                    errors.append(f"{split}/{p.stem}: {exc}")
                    print(f"[{n}/{len(queue)}] ERROR {errors[-1]}", flush=True)
                    continue
                split_stats[split]["results"].append(r)
                _add_usage(total_usage, r["usage"])
                with open(r1_dir / f"{split}.jsonl", "a") as fout:
                    row = {"file_id": r["file_id"], "generated": r["generated"]}
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                with open(r1_dir / f"{split}_gen.log.jsonl", "a") as flog:
                    flog.write(json.dumps({k: v for k, v in r.items() if k != "generated"}) + "\n")
                print(f"[{n}/{len(queue)}] {split}/{p.stem} ok={r['ok']} turns={r['turns']}", flush=True)

        for split, stats in split_stats.items():
            jsonl_path = r1_dir / f"{split}.jsonl"
            rows = _read_rows(jsonl_path)
            jsonl_path.write_text("".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in sorted(rows)))
            results = stats.pop("results")
            ok_n = sum(1 for r in results if r["ok"])
            stats.update(
                total=len(rows),
                generated_this_run=len(results),
                compiled_ok=ok_n,
                first_draft_ok=sum(1 for r in results if r["first_draft_ok"]),
                compile_rate=round(ok_n / len(results), 4) if results else None,
            )
            print(f"[{split}] {len(rows)} rows -> {jsonl_path} (compiled ok={ok_n}/{len(results)})", flush=True)
    finally:
        for s in sessions:
            s.close()

    git_commit = "unknown"
    git_dirty = False
    try:
        git_commit = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        git_dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        )
    except Exception:
        pass
    partup_ver = subprocess.check_output([str(partup_bin), "--version"], text=True).strip().split()[-1]

    meta = {
        "run": run_name,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "modality": modality,
        "splits": splits,
        "provider": provider,
        "model": model,
        **(
            {"max_repair_turns": max_repair_turns, "visual_critique": visual_critique}
            if modality in IMAGE_MODALITIES
            else {"max_rounds": max_rounds}
        ),
        **({"reasoning_effort": effort, "codex_version": _codex_version()} if provider == "codex" else {}),
        "partup_version": partup_ver,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "usage": total_usage,
        "split_stats": split_stats,
        "errors": errors,
    }
    (out_root / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_root


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("benchmark_data"))
    ap.add_argument("--modality", choices=list(MODALITIES), required=True)
    ap.add_argument("--splits", nargs="+", choices=list(ALL_SPLITS), default=list(ALL_SPLITS))
    ap.add_argument("--run", required=True, help="Output run name under tested_models/<run>")
    ap.add_argument("--provider", choices=["codex", "anthropic", "openai", "gemini", "mock"], default="anthropic")
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--partup", type=Path, default=None)
    ap.add_argument("--max-repair-turns", type=int, default=1)
    ap.add_argument("--visual-critique", action="store_true")
    ap.add_argument("--effort", default="high", help="Codex reasoning effort")
    ap.add_argument("--max-rounds", type=int, default=4, help="Mesh modalities: model calls per sample")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="Optional per-split sample limit")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    partup_bin = find_partup(args.partup)
    run_generation(
        data_dir=args.data_dir,
        modality=args.modality,
        splits=args.splits,
        run_name=args.run,
        provider=args.provider,
        model=args.model,
        partup_bin=partup_bin,
        max_repair_turns=args.max_repair_turns,
        visual_critique=args.visual_critique,
        jobs=args.jobs,
        limit=args.limit,
        resume=not args.no_resume,
        effort=args.effort,
        max_rounds=args.max_rounds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
