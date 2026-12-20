"""External standard Rust benchmark & SFT dataset loaders (Hugging Face).

Supports:
1. `nuprl/MultiPL-E` (`humaneval-rs`, 156 official Rust tasks) — standard community benchmark
2. `Fortytwo-Network/Strandset-Rust-v1` (Apache-2.0, 191k peer-ranked Rust tasks) — high-signal SFT corpus
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator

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


def format_strandset_example(row: dict[str, Any]) -> tuple[str, str] | None:
    """Convert a high-signal `Fortytwo-Network/Strandset-Rust-v1` row into `(user_prompt, assistant_response)`.

    Filters out low-signal commenting/naming rows and parses structured JSON `input_data` / `output_data`.
    """
    cat = str(row.get("task_category") or "")
    if cat not in HIGH_SIGNAL_STRANDSET_CATEGORIES:
        return None

    raw_in = row.get("input_data")
    raw_out = row.get("output_data")
    crate = str(row.get("crate_name") or "std")

    if isinstance(raw_in, str):
        try:
            in_obj = json.loads(raw_in)
        except json.JSONDecodeError:
            in_obj = {"text": raw_in}
    elif isinstance(raw_in, dict):
        in_obj = raw_in
    else:
        return None

    if isinstance(raw_out, str):
        try:
            out_obj = json.loads(raw_out)
        except json.JSONDecodeError:
            out_obj = {"code": raw_out}
    elif isinstance(raw_out, dict):
        out_obj = raw_out
    else:
        return None

    ctx = str(in_obj.get("code_context") or "").strip()
    ctx_block = f"\n\nContext (`{crate}`):\n```rust\n{ctx[:1800]}\n```" if ctx else ""

    if cat == "code_generation":
        title = str(in_obj.get("title") or "Implement Rust function").strip()
        desc = str(in_obj.get("description") or "").strip()
        code = str(out_obj.get("code") or "").strip()
        if not desc or not code:
            return None
        user = f"Task: {title}\n\n{desc}{ctx_block}\n\nWrite idiomatic, safe Rust code."
        assistant = f"```rust\n{code}\n```"
        return user, assistant

    if cat == "bug_detection":
        buggy = str(in_obj.get("buggy_code") or "").strip()
        fixed = str(out_obj.get("fixed_code") or "").strip()
        expl = str(out_obj.get("bug_description") or "").strip()
        if not buggy or not fixed:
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
        comment = str(out_obj.get("review_comment") or out_obj.get("explanation") or "").strip()
        if not before or not after:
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
