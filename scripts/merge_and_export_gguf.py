#!/usr/bin/env python3
"""Stage C — Merge LoRA adapter, export GGUF (Q4_K_M / Q6_K), run Tokenization Parity Test,
and generate Ollama Modelfile + Hugging Face release card for Cairn Motif-Rust.

Can run directly on Kaggle/Colab (Linux) or locally wherever `llama.cpp` tools (`convert_hf_to_gguf.py`,
`llama-quantize`, `llama-tokenize`) are available.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PARITY_CONVERSATIONS: list[dict[str, Any]] = [
    {
        "name": "single_turn_rust",
        "messages": [
            {"role": "system", "content": "You are Motif-Rust, an expert Rust systems programmer."},
            {"role": "user", "content": "Implement `pub fn add(a: i32, b: i32) -> i32` in safe Rust."},
        ],
    },
    {
        "name": "multi_turn_repair",
        "messages": [
            {"role": "system", "content": "You are Motif-Rust, an expert Rust systems programmer."},
            {"role": "user", "content": "Return the longest word slice from `&str`."},
            {"role": "assistant", "content": "```rust\npub fn longest<'a>(s: &'a str) -> &'a str { s }\n```"},
            {"role": "user", "content": "Fix edge case: split by ASCII whitespace and return empty string if blank."},
        ],
    },
    {
        "name": "special_symbols_lifetimes",
        "messages": [
            {"role": "user", "content": "Explain `Cow<'a, str>` vs `&'a str` with a `Result<T, E>` example."},
        ],
    },
]


def _resolve_adapter_dir(adapter_spec: str) -> Path:
    p = Path(adapter_spec)
    if p.is_file() and (p.name.endswith(".tar.gz") or p.name.endswith(".tgz")):
        extract_dir = p.parent / "_extracted_adapter"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(p, "r:gz") as tf:
            tf.extractall(extract_dir)
        if (extract_dir / "adapter_config.json").exists():
            return extract_dir
        for child in extract_dir.iterdir():
            if child.is_dir() and (child / "adapter_config.json").exists():
                return child
        raise FileNotFoundError(f"No adapter_config.json inside {p}")
    if not p.exists():
        raise FileNotFoundError(f"Adapter path not found: {p}")
    return p


def merge_lora_to_hf(base_model: str, adapter_path: str, merged_dir: Path) -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = _resolve_adapter_dir(adapter_path)
    merged_dir.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None

    print(f"[merge] Loading base `{base_model}` in FP16 on CPU/GPU...", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
        token=token,
    )
    print(f"[merge] Applying LoRA adapter `{adapter_dir}` and calling merge_and_unload()...", flush=True)
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="2GB")
    tok.save_pretrained(str(merged_dir))
    print(f"[merge] Saved merged FP16 Hugging Face checkpoint -> {merged_dir}", flush=True)
    return merged_dir


def run_tokenization_parity_test(
    hf_dir: Path,
    gguf_path: Path,
    llama_tokenize_bin: Path | None,
) -> dict[str, Any]:
    """Verify exact Token ID parity between HF `apply_chat_template` and `llama-tokenize` on the GGUF."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(hf_dir), trust_remote_code=True)
    report: dict[str, Any] = {
        "hf_dir": str(hf_dir),
        "gguf_path": str(gguf_path),
        "llama_tokenize_found": bool(llama_tokenize_bin and llama_tokenize_bin.exists()),
        "passed": 0,
        "total": len(PARITY_CONVERSATIONS),
        "cases": [],
    }

    for conv in PARITY_CONVERSATIONS:
        try:
            rendered = tok.apply_chat_template(
                conv["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            rendered = tok.apply_chat_template(conv["messages"], tokenize=False, add_generation_prompt=True)
        hf_ids = tok.encode(rendered, add_special_tokens=False)
        case_rec: dict[str, Any] = {
            "name": conv["name"],
            "hf_len": len(hf_ids),
            "hf_head": hf_ids[:8],
            "hf_tail": hf_ids[-8:],
            "status": "hf_only_no_llama_tokenize",
        }
        if llama_tokenize_bin and llama_tokenize_bin.exists():
            proc = subprocess.run(
                [
                    str(llama_tokenize_bin),
                    "-m",
                    str(gguf_path),
                    "--no-bos",
                    "--ids",
                    "-p",
                    rendered,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                raw_out = proc.stdout.strip()
                # llama-tokenize --ids prints `[151644, 8948, ...]`
                gguf_ids = [
                    int(x.strip())
                    for x in raw_out.strip("[] \n\r").split(",")
                    if x.strip().lstrip("-").isdigit()
                ]
                exact = hf_ids == gguf_ids
                case_rec.update(
                    {
                        "gguf_len": len(gguf_ids),
                        "gguf_head": gguf_ids[:8],
                        "gguf_tail": gguf_ids[-8:],
                        "exact_match": exact,
                        "status": "PASS" if exact else "MISMATCH",
                    }
                )
                if exact:
                    report["passed"] += 1
            else:
                case_rec["status"] = f"llama_tokenize_error:{proc.returncode}"
                case_rec["stderr"] = proc.stderr[:400]
        report["cases"].append(case_rec)

    report["all_passed"] = report["llama_tokenize_found"] and (report["passed"] == report["total"])
    return report


def write_ollama_modelfile(out_path: Path, gguf_filename: str, model_label: str) -> None:
    content = f"""# Cairn Artificial Intelligence — {model_label}
# Verified for 4 GB VRAM consumer GPUs (RTX 3050m: Q4_K_M + Q8_0 KV @ 8K context)
FROM ./{gguf_filename}

PARAMETER temperature 0.0
PARAMETER top_p 0.95
PARAMETER num_ctx 8192

SYSTEM \"\"\"You are Motif-Rust, an expert Rust systems programmer built by Cairn Artificial Intelligence. Write clean, idiomatic, memory-safe Rust 2021 code using the standard library unless asked otherwise. Avoid unsafe blocks and ensure zero clippy warnings.\"\"\"
"""
    out_path.write_text(content, encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description="Merge Motif-Rust LoRA & export GGUF Q4_K_M / Q6_K")
    p.add_argument("--base-model", required=True)
    p.add_argument("--adapter-path", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-name", default="motif-rust-3b")
    p.add_argument("--quants", nargs="+", default=["Q4_K_M", "Q6_K"])
    p.add_argument("--llama-cpp-dir", default=None, help="Path to llama.cpp checkout containing convert_hf_to_gguf.py")
    p.add_argument("--skip-gguf", action="store_true", help="Only merge LoRA into FP16 HF weights")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"
    merge_lora_to_hf(args.base_model, args.adapter_path, merged_dir)

    if args.skip_gguf:
        return 0

    llama_dir = Path(args.llama_cpp_dir) if args.llama_cpp_dir else Path("/tmp/llama.cpp")
    convert_py = llama_dir / "convert_hf_to_gguf.py"
    if not convert_py.exists():
        raise FileNotFoundError(
            f"convert_hf_to_gguf.py not found at {convert_py}. Clone ggml-org/llama.cpp and pass --llama-cpp-dir."
        )

    f16_gguf = out_dir / f"{args.model_name}-f16.gguf"
    subprocess.run(
        [sys.executable, str(convert_py), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
        check=True,
    )

    quant_bin = shutil.which("llama-quantize") or str(llama_dir / "build" / "bin" / "llama-quantize")
    tok_bin_str = shutil.which("llama-tokenize") or str(llama_dir / "build" / "bin" / "llama-tokenize")
    tok_bin = Path(tok_bin_str) if tok_bin_str and Path(tok_bin_str).exists() else None

    exported: list[str] = [str(f16_gguf)]
    if Path(quant_bin).exists():
        for q in args.quants:
            q_gguf = out_dir / f"{args.model_name}-{q}.gguf"
            subprocess.run([str(quant_bin), str(f16_gguf), str(q_gguf), q], check=True)
            exported.append(str(q_gguf))
            write_ollama_modelfile(out_dir / f"Modelfile.{q}", q_gguf.name, f"{args.model_name} ({q})")
    else:
        print(f"[warn] llama-quantize not found at {quant_bin}; kept F16 GGUF only.", flush=True)

    parity_target = Path(exported[-1])
    parity = run_tokenization_parity_test(merged_dir, parity_target, tok_bin)
    (out_dir / "tokenization_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print(f"[parity] {json.dumps(parity, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
