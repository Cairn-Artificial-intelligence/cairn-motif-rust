"""External standard Rust benchmark & SFT dataset loaders (Hugging Face).

Supports:
1. `nuprl/MultiPL-E` (`humaneval-rs`, 156 official Rust tasks) — standard community benchmark
2. `Fortytwo-Network/Strandset-Rust-v1` (Apache-2.0, 191k peer-ranked Rust tasks) — high-signal SFT corpus
"""

from __future__ import annotations

import ast
import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator

_UNSAFE_RE = re.compile(r"\bunsafe\s*(?:\{|fn\b|impl\b)")


def _parse_structured_field(raw: Any) -> dict[str, Any] | None:
    """Parse JSON or Python-literal dict strings (Strandset-Rust-v1 stores `input_data` as Python repr)."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, SyntaxError):
        pass
    return None

HIGH_SIGNAL_STRANDSET_CATEGORIES = frozenset(
    {
        "code_generation",
        "bug_detection",
        "code_review",
        "code_refactoring",
        "code_optimization",
    }
)


@dataclass(frozen=True)
class MultiPLERustTask:
    task_id: str
    prompt: str
    tests: str
    stop_tokens: tuple[str, ...] = ()

    def format_instruct_prompt(self) -> str:
        return (
            "Complete the following Rust function cleanly and accurately (std library only, no `unsafe`, "
            "no `fn main()`). You may return either the complete function definition or just the body "
            "inside a single ```rust code block.\n\n"
            f"```rust\n{self.prompt}\n```"
        )


def load_multiple_e_humaneval_rs(
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[MultiPLERustTask]:
    """Load official `nuprl/MultiPL-E` (`humaneval-rs`, 156 tasks).

    Tries Hugging Face `datasets` first; falls back to the public Hugging Face datasets-server REST API
    so evaluation works even without `datasets` installed locally.
    """
    rows: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset

        ds = load_dataset("nuprl/MultiPL-E", "humaneval-rs", split="test")
        end = len(ds) if limit is None else min(len(ds), offset + limit)
        rows = [dict(ds[i]) for i in range(offset, end)]
    except Exception:
        # Paginated fallback via datasets-server (max 100 rows per request)
        remaining = 156 - offset if limit is None else limit
        cur = offset
        while remaining > 0:
            chunk = min(100, remaining)
            url = (
                "https://datasets-server.huggingface.co/rows?"
                f"dataset=nuprl%2FMultiPL-E&config=humaneval-rs&split=test&offset={cur}&length={chunk}"
            )
            with urllib.request.urlopen(url, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            batch = [r["row"] for r in payload.get("rows", [])]
            if not batch:
                break
            rows.extend(batch)
            cur += len(batch)
            remaining -= len(batch)

    out: list[MultiPLERustTask] = []
    for row in rows:
        out.append(
            MultiPLERustTask(
                task_id=str(row.get("name") or row.get("task_id")),
                prompt=str(row["prompt"]),
                tests=str(row["tests"]),
                stop_tokens=tuple(row.get("stop_tokens") or ()),
            )
        )
    return out


def format_strandset_example(
    row: dict[str, Any],
    *,
    safe_only: bool = True,
) -> tuple[str, str] | None:
    """Convert a high-signal `Fortytwo-Network/Strandset-Rust-v1` row into `(user_prompt, assistant_response)`.

    Filters out low-signal commenting/naming rows, parses both Python-literal (`input_data`) and
    JSON (`output_data`) fields, includes `function_signature` and `rationale`, and optionally drops
    samples containing `unsafe` blocks so SFT reinforces strictly safe idiomatic Rust.
    """
    cat = str(row.get("task_category") or "")
    if cat not in HIGH_SIGNAL_STRANDSET_CATEGORIES:
        return None

    crate = str(row.get("crate_name") or "std")
    in_obj = _parse_structured_field(row.get("input_data"))
    out_obj = _parse_structured_field(row.get("output_data"))
    if in_obj is None or out_obj is None:
        return None

    ctx = str(in_obj.get("code_context") or "").strip()
    ctx_block = f"\n\nContext (`{crate}`):\n```rust\n{ctx[:1800]}\n```" if ctx else ""

    if cat == "code_generation":
        title = str(in_obj.get("title") or "Implement Rust function").strip()
        desc = str(in_obj.get("description") or "").strip()
        sig = str(in_obj.get("function_signature") or "").strip()
        code = str(out_obj.get("code") or "").strip()
        if not desc or not code:
            return None
        if safe_only and _UNSAFE_RE.search(code):
            return None
        sig_block = f"\n\nRequired signature:\n```rust\n{sig}\n```" if sig else ""
        user = f"Task: {title}\n\n{desc}{sig_block}{ctx_block}\n\nWrite idiomatic, safe Rust code."
        assistant = f"```rust\n{code}\n```"
        return user, assistant

    if cat == "bug_detection":
        buggy = str(in_obj.get("buggy_code") or "").strip()
        fixed = str(out_obj.get("fixed_code") or "").strip()
        expl = str(out_obj.get("bug_description") or out_obj.get("rationale") or "").strip()
        if not buggy or not fixed:
            return None
        if safe_only and _UNSAFE_RE.search(fixed):
            return None
        user = f"Find and fix the bug in this Rust snippet:\n```rust\n{buggy}\n```{ctx_block}"
        assistant = f"{expl}\n\n```rust\n{fixed}\n```" if expl else f"```rust\n{fixed}\n```"
        return user, assistant

    if cat in {"code_review", "code_refactoring", "code_optimization"}:
        before = str(in_obj.get("code_before") or in_obj.get("code") or "").strip()
        after = str(
            out_obj.get("code_after")
            or out_obj.get("refactored_code")
            or out_obj.get("optimized_code")
            or out_obj.get("code")
            or ""
        ).strip()
        comment = str(
            out_obj.get("review_comment")
            or out_obj.get("rationale")
            or out_obj.get("explanation")
            or ""
        ).strip()
        if not before or not after:
            return None
        if safe_only and _UNSAFE_RE.search(after):
            return None
        verb = {
            "code_review": "Review and improve",
            "code_refactoring": "Refactor",
            "code_optimization": "Optimize",
        }[cat]
        user = f"{verb} this Rust code for safety, clarity, and performance:\n```rust\n{before}\n```{ctx_block}"
        assistant = f"{comment}\n\n```rust\n{after}\n```" if comment else f"```rust\n{after}\n```"
        return user, assistant

    return None


def stream_strandset_sft_pairs(
    *,
    max_samples: int = 4000,
    max_chars: int = 4500,
    seed: int = 42,
) -> Iterator[dict[str, str]]:
    """Stream curated SFT `(system, user, assistant)` pairs from `Fortytwo-Network/Strandset-Rust-v1`."""
    from datasets import load_dataset

    ds = load_dataset("Fortytwo-Network/Strandset-Rust-v1", split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)

    system = (
        "You are Motif-Rust, an expert Rust systems engineer. Write idiomatic, memory-safe, "
        "clippy-clean Rust code with strict ownership, lifetime, and error-handling discipline."
    )
    yielded = 0
    for row in ds:
        pair = format_strandset_example(dict(row))
        if pair is None:
            continue
        user, assistant = pair
        if len(user) + len(assistant) > max_chars:
            continue
        yield {
            "system": system,
            "user": user,
            "assistant": assistant,
            "category": str(row.get("task_category") or ""),
            "crate_name": str(row.get("crate_name") or ""),
        }
        yielded += 1
        if yielded >= max_samples:
            break
