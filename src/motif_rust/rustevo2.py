"""Official `SYSUSELab/RustEvo2` API-Evolution Benchmark Loader & `rustc --test` Verifier.

Loads `Dataset/RustEvo^2.json` (588 Rust stdlib API-evolution tasks) from Hugging Face,
filters out dataset sentinel rows (`INCORRECT CODE`) and optionally pre-verifies reference
solutions on the host `rustc` toolchain so every evaluated task is 100% solvable.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from motif_rust.verifier import (
    BORROW_CHECKER_CODES,
    TYPE_TRAIT_CODES,
    extract_rust_code,
)

RUSTEVO2_URL = "https://huggingface.co/datasets/SYSUSELab/RustEvo2/resolve/main/Dataset/RustEvo%5E2.json"


@dataclass(frozen=True)
class RustEvo2Task:
    task_idx: int
    query: str
    function_signature: str
    reference_code: str
    test_program: str

    @property
    def task_id(self) -> str:
        return f"rustevo2_{self.task_idx:03d}"

    def format_instruct_prompt(self) -> str:
        return (
            f"{self.query.strip()}\n\n"
            f"Use this exact Rust function signature:\n"
            f"```rust\n{self.function_signature.strip()}\n```\n"
            f"Return ONLY the complete Rust implementation (with any needed `std` imports) inside a single "
            f"```rust code block. Do not include `#[cfg(test)]`, `mod tests`, or `fn main()`."
        )


@dataclass
class RustEvo2Result:
    task_id: str
    compiled: bool
    passed_tests: bool
    borrow_checker_error: bool
    type_trait_error: bool
    error_codes: list[str]
    failure_mode: str
    compiler_feedback: str
    runtime_stderr: str
    compile_ms: float
    run_ms: float


def _strip_model_test_blocks(code: str) -> str:
    """Remove any model-emitted `#[cfg(test)] mod tests { ... }` or `fn main()` to avoid collision."""
    # Strip from `#[cfg(test)]` to end if present
    idx = code.find("#[cfg(test)]")
    if idx != -1:
        code = code[:idx].rstrip()
    # Strip trailing `fn main() { ... }` if present
    m = re.search(r"\n(?:pub\s+)?fn\s+main\s*\(\s*\)\s*\{", code)
    if m:
        code = code[: m.start()].rstrip()
    return code.strip()


def load_rustevo2_tasks(
    *,
    cache_path: Path | None = None,
    limit: int | None = None,
    verify_refs: bool = False,
) -> list[RustEvo2Task]:
    """Download/cache `SYSUSELab/RustEvo2` and return clean, non-sentinel tasks."""
    cpath = cache_path or (Path.home() / ".cache" / "cairn" / "rustevo2.json")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    if not cpath.exists():
        last_exc: Exception | None = None
        for attempt in range(1, 6):
            try:
                req = urllib.request.Request(RUSTEVO2_URL, headers={"User-Agent": "cairn-lab"})
                cpath.write_bytes(urllib.request.urlopen(req, timeout=30).read())
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(min(attempt * 2, 8))
        else:
            raise RuntimeError(f"Failed to download RustEvo2: {last_exc}")

    raw_rows = json.loads(cpath.read_text(encoding="utf-8"))
    tasks: list[RustEvo2Task] = []
    for row in raw_rows:
        code = str(row.get("code") or "")
        test_prog = str(row.get("test_program") or "")
        if "INCORRECT CODE" in code or not code.strip() or not test_prog.strip():
            continue
        t = RustEvo2Task(
            task_idx=int(row["task_idx"]),
            query=str(row.get("query") or ""),
            function_signature=str(row.get("function_signature") or ""),
            reference_code=code,
            test_program=test_prog,
        )
        if verify_refs:
            res = verify_rustevo2_candidate(t, f"```rust\n{t.reference_code}\n```")
            if not (res.compiled and res.passed_tests):
                continue
        tasks.append(t)
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def verify_rustevo2_candidate(
    task: RustEvo2Task,
    raw_response: str,
    *,
    compile_timeout: float = 15.0,
    run_timeout: float = 10.0,
) -> RustEvo2Result:
    """Compile and execute a candidate Rust solution against RustEvo2's `#[cfg(test)]` suite."""
    extracted = _strip_model_test_blocks(extract_rust_code(raw_response))
    if not extracted:
        return RustEvo2Result(
            task_id=task.task_id,
            compiled=False,
            passed_tests=False,
            borrow_checker_error=False,
            type_trait_error=False,
            error_codes=[],
            failure_mode="empty_code",
            compiler_feedback="No Rust code block extracted.",
            runtime_stderr="",
            compile_ms=0.0,
            run_ms=0.0,
        )

    full_src = f"{extracted}\n\n{task.test_program}\n"
    with tempfile.TemporaryDirectory(prefix="cairn_revo2_") as td:
        src_path = Path(td) / "lib.rs"
        bin_path = Path(td) / ("test_bin.exe" if Path("C:\\").exists() else "test_bin")
        src_path.write_text(full_src, encoding="utf-8")

        t0 = time.perf_counter()
        try:
            comp = subprocess.run(
                [
                    "rustc",
                    "--test",
                    "--edition=2021",
                    "--error-format=json",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
                timeout=compile_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return RustEvo2Result(
                task_id=task.task_id,
                compiled=False,
                passed_tests=False,
                borrow_checker_error=False,
                type_trait_error=False,
                error_codes=[],
                failure_mode="compile_timeout",
                compiler_feedback="rustc timed out.",
                runtime_stderr="",
                compile_ms=(time.perf_counter() - t0) * 1000.0,
                run_ms=0.0,
            )
        compile_ms = (time.perf_counter() - t0) * 1000.0

        error_codes: list[str] = []
        rendered_errs: list[str] = []
        for ln in comp.stderr.splitlines():
            ln = ln.strip()
            if not ln.startswith("{"):
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if obj.get("level") == "error":
                code_obj = obj.get("code") or {}
                if isinstance(code_obj, dict) and code_obj.get("code"):
                    c = str(code_obj["code"])
                    if c not in error_codes:
                        error_codes.append(c)
                if obj.get("rendered"):
                    rendered_errs.append(str(obj["rendered"]).strip())

        if comp.returncode != 0 or not bin_path.exists():
            is_bc = any(c in BORROW_CHECKER_CODES for c in error_codes)
            is_tt = any(c in TYPE_TRAIT_CODES for c in error_codes)
            fmode = "borrow_checker_error" if is_bc else ("type_trait_error" if is_tt else "compile_error")
            fb = "\n".join(rendered_errs[:3]) or comp.stderr[:800]
            return RustEvo2Result(
                task_id=task.task_id,
                compiled=False,
                passed_tests=False,
                borrow_checker_error=is_bc,
                type_trait_error=is_tt,
                error_codes=error_codes,
                failure_mode=fmode,
                compiler_feedback=fb[:1200],
                runtime_stderr="",
                compile_ms=round(compile_ms, 1),
                run_ms=0.0,
            )

        t1 = time.perf_counter()
        try:
            run = subprocess.run(
                [str(bin_path), "--nocapture"],
                capture_output=True,
                text=True,
                timeout=run_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return RustEvo2Result(
                task_id=task.task_id,
                compiled=True,
                passed_tests=False,
                borrow_checker_error=False,
                type_trait_error=False,
                error_codes=[],
                failure_mode="runtime_timeout",
                compiler_feedback="",
                runtime_stderr="Test binary timed out.",
                compile_ms=round(compile_ms, 1),
                run_ms=(time.perf_counter() - t1) * 1000.0,
            )
        run_ms = (time.perf_counter() - t1) * 1000.0
        passed = run.returncode == 0
        err_out = ((run.stdout or "") + "\n" + (run.stderr or "")).strip()
        return RustEvo2Result(
            task_id=task.task_id,
            compiled=True,
            passed_tests=passed,
            borrow_checker_error=False,
            type_trait_error=False,
            error_codes=[],
            failure_mode="passed" if passed else "test_fail",
            compiler_feedback="",
            runtime_stderr="" if passed else err_out[-1200:],
            compile_ms=round(compile_ms, 1),
            run_ms=round(run_ms, 1),
        )
