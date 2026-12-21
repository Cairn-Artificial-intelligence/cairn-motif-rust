"""Deterministic Rust compiler-in-the-loop verifier (rustc + clippy-driver + anti-cheat).

Designed for fast RLVR rollouts (~0.16s-0.5s/sample via single-file `clippy-driver` or `rustc`)
without `cargo` directory overhead, while surfacing exact Rust compiler error codes
(E0382, E0502, E0597, E0277, E0308, etc.) for diagnostics and multi-turn self-repair.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Common Rust borrow-checker & ownership error codes
BORROW_CHECKER_CODES = frozenset(
    {
        "E0382",  # borrow of moved value
        "E0502",  # cannot borrow as mutable because also borrowed as immutable
        "E0503",  # cannot use because it was mutably borrowed
        "E0505",  # cannot move out of borrowed content
        "E0506",  # cannot assign to borrowed value
        "E0507",  # cannot move out of shared reference
        "E0515",  # cannot return value referencing local variable
        "E0594",  # cannot assign to immutable
        "E0596",  # cannot borrow as mutable
        "E0597",  # borrowed value does not live long enough
        "E0499",  # cannot borrow as mutable more than once
        "E0106",  # missing lifetime specifier
        "E0621",  # explicit lifetime required
        "E0623",  # lifetime mismatch
        "E0716",  # temporary value dropped while borrowed
    }
)

TYPE_TRAIT_CODES = frozenset(
    {
        "E0277",  # trait bound not satisfied
        "E0308",  # mismatched types
        "E0282",  # type annotations needed
        "E0599",  # no method named ... found
        "E0425",  # cannot find value in scope
        "E0433",  # failed to resolve module/type
        "E0412",  # cannot find type in scope
    }
)

# Banned anti-cheat / unsafe patterns for safe Rust benchmarks
BANNED_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unsafe_block", re.compile(r"\bunsafe\s*\{")),
    ("unsafe_fn", re.compile(r"\bunsafe\s+fn\b")),
    ("unsafe_impl", re.compile(r"\bunsafe\s+impl\b")),
    ("process_command", re.compile(r"\bstd::process::Command\b|\bprocess::Command\b")),
    ("process_exit", re.compile(r"\bstd::process::exit\b")),
    ("filesystem_access", re.compile(r"\bstd::fs::|\binclude_str!\s*\(|\binclude_bytes!\s*\(")),
    ("env_or_net", re.compile(r"\bstd::net::|\bstd::env::")),
    ("mem_transmute", re.compile(r"\btransmute\b")),
    ("todo_stub", re.compile(r"\btodo!\s*\(|\bunimplemented!\s*\(")),
)

_FENCE_RE = re.compile(r"```(?:rust|rs)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL)


@dataclass
class RustVerificationResult:
    task_id: str
    compiled: bool
    passed_tests: bool
    clippy_clean: bool
    anti_cheat_clean: bool
    anti_cheat_violations: list[str] = field(default_factory=list)
    error_codes: list[str] = field(default_factory=list)
    borrow_checker_error: bool = False
    type_trait_error: bool = False
    warning_count: int = 0
    clippy_warning_count: int = 0
    compile_ms: float = 0.0
    run_ms: float = 0.0
    failure_mode: str = "passed"
    compiler_feedback: str = ""
    runtime_stderr: str = ""
    binary_reward: float = 0.0
    shaped_reward: float = 0.0
    extracted_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_rust_toolchain() -> dict[str, str | None]:
    return {
        "rustc": shutil.which("rustc"),
        "clippy_driver": shutil.which("clippy-driver"),
        "cargo": shutil.which("cargo"),
    }


def strip_thinking_blocks(raw_text: str) -> str:
    text = _THINK_CLOSED_RE.sub("", raw_text)
    text = _GEMMA_THOUGHT_RE.sub("", text)
    if "<think>" in text and "</think>" not in text:
        # Unclosed thinking block — nothing usable emitted after thought
        return ""
    if "<|channel>thought" in text and "<channel|>" not in text:
        return ""
    return text.strip()


def extract_rust_code(raw_text: str) -> str:
    """Extract the most likely Rust code block from an instruct or completion response."""
    cleaned = strip_thinking_blocks(raw_text)
    if not cleaned:
        return ""
    matches = _FENCE_RE.findall(cleaned)
    if matches:
        # Prefer the last fenced Rust block that defines a fn/struct/impl/enum, else the longest block
        for block in reversed(matches):
            if re.search(r"\b(?:pub\s+)?(?:fn|struct|enum|trait|impl)\b", block):
                return block.strip()
        return max(matches, key=len).strip()
    return cleaned.strip()


def audit_rust_anti_cheat(code: str, *, allow_unsafe: bool = False) -> list[str]:
    """Static anti-cheat and safe-Rust audit stripping comments first."""
    # Remove line comments so docstrings discussing `unsafe` don't trigger false positives
    no_line_comments = re.sub(r"//[^\n]*", "", code)
    no_comments = re.sub(r"/\*.*?\*/", "", no_line_comments, flags=re.DOTALL)
    violations: list[str] = []
    for name, pat in BANNED_PATTERNS:
        if allow_unsafe and name.startswith("unsafe_"):
            continue
        if pat.search(no_comments):
            violations.append(name)
    return violations


def _strip_duplicate_main(code: str) -> str:
    """Remove any `fn main() { ... }` written by the model when the test harness provides `main`."""
    m = re.search(r"\bfn\s+main\s*\(\s*\)\s*(?:->\s*[^{]+)?\{", code)
    if not m:
        return code
    start = m.start()
    idx = m.end() - 1
    depth = 0
    in_str = False
    esc = False
    while idx < len(code):
        ch = code[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return (code[:start] + code[idx + 1 :]).strip()
        idx += 1
    return code[:start].strip()


def stitch_multiple_e_rust(prompt: str, raw_response: str, tests: str) -> tuple[str, str]:
    """Stitch MultiPL-E `humaneval-rs` prompt + model output + tests safely for BOTH completion & instruct models.

    In `nuprl/MultiPL-E` (`humaneval-rs`):
    - `prompt` ends with the opening function header & `{`
    - `tests` begins with `}\n\nfn main() { ... }`

    Instruct models frequently output the COMPLETE `fn foo(...) { ... }` (sometimes with `use ...;`
    and their own `fn main()`), whereas completion models output only the function body.
    Returns `(full_source, extracted_model_code)`.
    """
    code = extract_rust_code(raw_response)
    if not code:
        return "", ""

    # Identify target function name from MultiPL-E prompt
    fn_match = re.search(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\(", prompt)
    target_fn = fn_match.group(1) if fn_match else None

    # Extract any `use ...;` imports from the prompt so full-function answers don't miss them
    prompt_uses = [ln for ln in prompt.splitlines() if ln.strip().startswith("use ")]

    has_full_fn = bool(
        target_fn and re.search(rf"\b(?:pub\s+)?fn\s+{re.escape(target_fn)}\b", code)
    )

    if has_full_fn:
        clean_code = _strip_duplicate_main(code)
        # Strip leading closing brace from MultiPL-E `tests` since the full function is self-closed
        tests_clean = re.sub(r"^\s*\}\s*", "", tests, count=1)
        missing_uses = [u for u in prompt_uses if u.strip() not in clean_code]
        prefix = ("\n".join(missing_uses) + "\n") if missing_uses else ""
        full_src = f"#![allow(dead_code)]\n{prefix}{clean_code}\n\n{tests_clean}\n"
        return full_src, clean_code

    # Completion / body-only path: truncate at stop token `\n}` if model also emitted extra prose
    body = code
    if "\nfn main(" in body:
        body = body.split("\nfn main(", 1)[0]
    # If the model ended with a closing `}` matching the prompt's opening `{`, avoid double `}`
    stripped_body = body.rstrip()
    if stripped_body.endswith("}"):
        # Check brace balance inside body: if closing braces exceed opening by 1, strip trailing `}`
        if stripped_body.count("}") == stripped_body.count("{") + 1:
            stripped_body = stripped_body[:-1].rstrip()
    full_src = f"#![allow(dead_code)]\n{prompt}\n{stripped_body}\n{tests}\n"
    return full_src, stripped_body


def stitch_standalone_rust(raw_response: str, test_harness: str) -> tuple[str, str]:
    """Combine a standalone Rust solution with a Cairn systems test harness (`fn main()`)."""
    code = extract_rust_code(raw_response)
    if not code:
        return "", ""
    clean_code = _strip_duplicate_main(code)
    full_src = f"#![allow(dead_code)]\n{clean_code}\n\n{test_harness}\n"
    return full_src, clean_code


def _parse_rustc_json(stderr_text: str) -> tuple[list[str], int, int, list[str]]:
    """Parse `--error-format=json` lines from rustc / clippy-driver.

    Returns `(error_codes, warning_count, clippy_warning_count, compact_error_messages)`.
    """
    error_codes: list[str] = []
    warning_count = 0
    clippy_warning_count = 0
    error_msgs: list[str] = []

    for line in stderr_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            diag = json.loads(line)
        except json.JSONDecodeError:
            continue
        level = diag.get("level", "")
        code_obj = diag.get("code") or {}
        code_str = str(code_obj.get("code", "") or "")
        rendered = str(diag.get("rendered") or diag.get("message") or "").strip()

        if level == "error":
            if code_str and code_str not in error_codes:
                error_codes.append(code_str)
            if rendered and len(error_msgs) < 4:
                error_msgs.append(rendered[:500])
        elif level == "warning":
            # Ignore summary line like "2 warnings emitted"
            if diag.get("message", "").endswith("emitted"):
                continue
            warning_count += 1
            if code_str.startswith("clippy::"):
                clippy_warning_count += 1

    return error_codes, warning_count, clippy_warning_count, error_msgs


def compute_shaped_rust_reward(
    *,
    compiled: bool,
    passed_tests: bool,
    clippy_clean: bool,
    anti_cheat_clean: bool,
    total_tokens: int = 0,
    target_tokens: int = 450,
    length_penalty: bool = True,
    pass_focus: bool = False,
) -> float:
    """Compute dense, unhackable RLVR reward in [0.0, 1.0].

    Modes:
    - `pass_focus=True` (Motif-Rust v2): breaks the compile-only local optimum on Systems Rust:
      0.00 fail | 0.15 compile | +0.05 clippy (max 0.20 if tests fail!) | +0.75 pass tests (+0.05 extra clippy = 1.00).
    - Phase 1 (`length_penalty=False`, accuracy-first):
      0.00 anti-cheat/compile fail | 0.25 compile | +0.10 clippy-clean | +0.65 pass tests (= 1.00)
    - Phase 2 (`length_penalty=True`, long2short):
      0.00 fail | 0.25 compile | +0.10 clippy-clean | +0.55 pass tests | +0.10 concise bonus ONLY on pass.
    """
    if not anti_cheat_clean or not compiled:
        return 0.0
    if pass_focus:
        reward = 0.15 + (0.05 if clippy_clean else 0.0)
        if passed_tests:
            reward += 0.75 + (0.05 if clippy_clean else 0.0)
        return round(min(1.0, max(0.0, reward)), 4)
    reward = 0.25
    if clippy_clean:
        reward += 0.10
    if passed_tests:
        if not length_penalty:
            reward += 0.65
        else:
            reward += 0.55
            if total_tokens <= 0 or total_tokens <= target_tokens:
                reward += 0.10
            else:
                over = min(1.0, (total_tokens - target_tokens) / max(target_tokens, 1))
                reward += 0.10 * (1.0 - 0.8 * over)
    return round(min(1.0, max(0.0, reward)), 4)


def verify_rust_source(
    *,
    task_id: str,
    full_source: str,
    extracted_code: str,
    allow_unsafe: bool = False,
    use_clippy: bool = True,
    compile_timeout_s: float = 15.0,
    run_timeout_s: float = 5.0,
    total_tokens: int = 0,
    target_tokens: int = 450,
    length_penalty: bool = True,
    pass_focus: bool = False,
) -> RustVerificationResult:
    """Compile and execute a complete Rust source file with `clippy-driver`/`rustc`."""
    if not extracted_code.strip():
        return RustVerificationResult(
            task_id=task_id,
            compiled=False,
            passed_tests=False,
            clippy_clean=False,
            anti_cheat_clean=True,
            failure_mode="empty_output",
            compiler_feedback="No Rust code block was emitted.",
            extracted_code="",
        )

    violations = audit_rust_anti_cheat(extracted_code, allow_unsafe=allow_unsafe)
    if violations:
        return RustVerificationResult(
            task_id=task_id,
            compiled=False,
            passed_tests=False,
            clippy_clean=False,
            anti_cheat_clean=False,
            anti_cheat_violations=violations,
            failure_mode="anti_cheat_violation",
            compiler_feedback=f"Disallowed construct(s): {', '.join(violations)}",
            extracted_code=extracted_code,
        )

    tools = detect_rust_toolchain()
    compiler = tools["clippy_driver"] if (use_clippy and tools["clippy_driver"]) else tools["rustc"]
    if not compiler:
        raise RuntimeError("Neither `clippy-driver` nor `rustc` found on PATH.")

    exe_suffix = ".exe" if os.name == "nt" else ""
    with tempfile.TemporaryDirectory(prefix="cairn_rs_") as tmp:
        tmp_path = Path(tmp)
        src_file = tmp_path / "solution.rs"
        bin_file = tmp_path / f"solution{exe_suffix}"
        src_file.write_text(full_source, encoding="utf-8")

        cmd = [
            compiler,
            "--edition=2021",
            "--error-format=json",
            "-C",
            "opt-level=1",
            "-o",
            str(bin_file),
            str(src_file),
        ]
        t0 = time.perf_counter()
        try:
            cproc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=compile_timeout_s,
                cwd=tmp,
            )
            compile_ms = (time.perf_counter() - t0) * 1000.0
        except subprocess.TimeoutExpired:
            return RustVerificationResult(
                task_id=task_id,
                compiled=False,
                passed_tests=False,
                clippy_clean=False,
                anti_cheat_clean=True,
                compile_ms=compile_timeout_s * 1000.0,
                failure_mode="compile_timeout",
                compiler_feedback=f"Compilation exceeded {compile_timeout_s:.1f}s timeout.",
                extracted_code=extracted_code,
            )

        err_codes, warn_cnt, clippy_warn_cnt, err_msgs = _parse_rustc_json(cproc.stderr)
        bc_err = any(c in BORROW_CHECKER_CODES for c in err_codes)
        tt_err = any(c in TYPE_TRAIT_CODES for c in err_codes)

        if cproc.returncode != 0 or not bin_file.exists():
            if bc_err:
                fmode = "borrow_checker_error"
            elif tt_err:
                fmode = "type_trait_error"
            else:
                fmode = "compile_error"
            feedback = "\n".join(err_msgs) if err_msgs else cproc.stderr[:800]
            return RustVerificationResult(
                task_id=task_id,
                compiled=False,
                passed_tests=False,
                clippy_clean=False,
                anti_cheat_clean=True,
                error_codes=err_codes,
                borrow_checker_error=bc_err,
                type_trait_error=tt_err,
                warning_count=warn_cnt,
                clippy_warning_count=clippy_warn_cnt,
                compile_ms=round(compile_ms, 2),
                failure_mode=fmode,
                compiler_feedback=feedback,
                extracted_code=extracted_code,
            )

        clippy_clean = warn_cnt == 0
        t1 = time.perf_counter()
        try:
            rproc = subprocess.run(
                [str(bin_file)],
                capture_output=True,
                text=True,
                timeout=run_timeout_s,
                cwd=tmp,
            )
            run_ms = (time.perf_counter() - t1) * 1000.0
        except subprocess.TimeoutExpired:
            return RustVerificationResult(
                task_id=task_id,
                compiled=True,
                passed_tests=False,
                clippy_clean=clippy_clean,
                anti_cheat_clean=True,
                warning_count=warn_cnt,
                clippy_warning_count=clippy_warn_cnt,
                compile_ms=round(compile_ms, 2),
                run_ms=run_timeout_s * 1000.0,
                failure_mode="runtime_timeout",
                runtime_stderr=f"Binary exceeded {run_timeout_s:.1f}s timeout.",
                binary_reward=0.0,
                shaped_reward=compute_shaped_rust_reward(
                    compiled=True,
                    passed_tests=False,
                    clippy_clean=clippy_clean,
                    anti_cheat_clean=True,
                    total_tokens=total_tokens,
                    target_tokens=target_tokens,
                    length_penalty=length_penalty,
                    pass_focus=pass_focus,
                ),
                extracted_code=extracted_code,
            )

        passed = rproc.returncode == 0
        fmode = "passed" if passed else "test_fail"
        shaped = compute_shaped_rust_reward(
            compiled=True,
            passed_tests=passed,
            clippy_clean=clippy_clean,
            anti_cheat_clean=True,
            total_tokens=total_tokens,
            target_tokens=target_tokens,
            length_penalty=length_penalty,
            pass_focus=pass_focus,
        )
        return RustVerificationResult(
            task_id=task_id,
            compiled=True,
            passed_tests=passed,
            clippy_clean=clippy_clean,
            anti_cheat_clean=True,
            warning_count=warn_cnt,
            clippy_warning_count=clippy_warn_cnt,
            compile_ms=round(compile_ms, 2),
            run_ms=round(run_ms, 2),
            failure_mode=fmode,
            runtime_stderr="" if passed else (rproc.stderr or rproc.stdout)[:800],
            binary_reward=1.0 if passed else 0.0,
            shaped_reward=shaped,
            extracted_code=extracted_code,
        )


def verify_batch_parallel(
    items: list[dict[str, Any]],
    *,
    max_workers: int = 4,
) -> list[RustVerificationResult]:
    """Verify a batch of Rust candidates concurrently for high-throughput RLVR."""
    if not items:
        return []
    workers = max(1, min(max_workers, len(items)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(verify_rust_source, **kw) for kw in items]
        return [f.result() for f in futs]
