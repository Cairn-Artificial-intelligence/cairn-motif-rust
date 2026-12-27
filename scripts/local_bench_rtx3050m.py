#!/usr/bin/env python3
"""Headless Local Consumer GPU Benchmark & Quantization Retention (QR_q) Runner
for Cairn Motif-Rust (RTX 3050m 4 GB Reference).

Measures real local GGUF usability WITHOUT any GUI VRAM tax:
- Continuous background polling of Peak Dedicated VRAM (nvidia-smi) AND Peak Windows
  Shared GPU Memory (`\\GPU Adapter Memory(*)\\Shared Usage` WDDM counter) WHILE running
  (rejects silent WDDM sysmem spillover where `shared_gpu_delta_mib >= 128 MiB`).
- Hardware matrix (`llama-server.exe` CUDA `sm_86`):
  - `A_f16kv_4k`: FP16 KV @ 4K
  - `B_q8kv_4k`: Q8_0 KV @ 4K
  - `C_q8kv_8k`: Q8_0 KV @ 8K
  - `D_q8kv_8k_ngram_scratch`: Q8_0 KV @ 8K + `--spec-type ngram-simple` on from-scratch generation
  - `E_q8kv_8k_ngram_refactor`: Q8_0 KV @ 8K + `--spec-type ngram-simple` on Rust refactoring/repair
- Full local `Quantization Retention` (`QR_q = Pass@1_q / Pass@1_FP16`, `delta_pp`) on
  blind `MultiPL-E humaneval-rs [0..29]` and/or `Cairn Rust Systems (21)` compiled with local
  `rustc + clippy`, exporting unified `cairn.trace.v1` JSONL traces.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

SYSTEM_PROMPT = (
    "You are Motif-Rust, an expert Rust systems programmer. Write clean, idiomatic, safe Rust 2021 "
    "code using only the standard library (no `unsafe`, no `fn main()`). Output your final code inside "
    "a single ```rust code block."
)

SCRATCH_PROMPT = (
    "Implement a safe generic `RingBuffer<T>` in Rust 2021 using `Vec<Option<T>>` with "
    "`new(capacity: usize)`, `push(&mut self, value: T) -> Result<(), T>`, "
    "`pop(&mut self) -> Option<T>`, `len(&self) -> usize`, and `is_empty(&self) -> bool`."
)

REFACTOR_PROMPT = (
    "Refactor the following Rust function to avoid unnecessary clones, fix the clippy warnings, "
    "and keep the exact public signature and behavior:\n"
    "```rust\n"
    "pub fn normalize_tokens(input: &str, min_len: usize) -> Vec<String> {\n"
    "    let mut result: Vec<String> = Vec::new();\n"
    "    let parts: Vec<String> = input.split_whitespace().map(|s| s.to_string()).collect();\n"
    "    for i in 0..parts.len() {\n"
    "        let item = parts[i].clone().to_lowercase();\n"
    "        let trimmed = item.trim_matches(|c: char| !c.is_alphanumeric()).to_string();\n"
    "        if trimmed.len() >= min_len {\n"
    "            if !result.contains(&trimmed) {\n"
    "                result.push(trimmed.clone());\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    return result;\n"
    "}\n"
    "```"
)


def compute_quantization_retention(pass_q_pct: float, pass_fp16_pct: float) -> dict[str, float]:
    """Compute Quantization Retention ratio QR_q and absolute percentage-point delta."""
    qr = (pass_q_pct / pass_fp16_pct) if pass_fp16_pct > 0.0 else 0.0
    return {
        "pass_fp16_pct": round(pass_fp16_pct, 2),
        "pass_quant_pct": round(pass_q_pct, 2),
        "qr_ratio": round(qr, 4),
        "qr_pct": round(qr * 100.0, 2),
        "delta_pp": round(pass_q_pct - pass_fp16_pct, 2),
    }


def build_cairn_trace_record(
    *,
    experiment_id: str,
    model: str,
    quantization: str,
    device: str,
    task_id: str,
    compiled: bool,
    passed: bool,
    generated_tokens: int,
    decode_tps: float,
    dedicated_vram_mib: float,
    shared_gpu_mib: float,
    mean_entropy: float | None = None,
    seed: int = 2027,
    clippy_clean: bool | None = None,
    failure_mode: str | None = None,
    true_full_gpu: bool | None = None,
) -> dict[str, Any]:
    """Construct a schema-compliant `cairn.trace.v1` JSONL record."""
    metrics: dict[str, Any] = {
        "compiled": compiled,
        "passed": passed,
        "generated_tokens": generated_tokens,
        "decode_tps": round(decode_tps, 2),
        "mean_entropy": round(mean_entropy, 4) if mean_entropy is not None else None,
        "dedicated_vram_mib": round(dedicated_vram_mib, 1),
        "shared_gpu_mib": round(shared_gpu_mib, 1),
        "true_full_gpu": (shared_gpu_mib < 256.0) if true_full_gpu is None else bool(true_full_gpu),
    }
    if clippy_clean is not None:
        metrics["clippy_clean"] = bool(clippy_clean)
    if failure_mode is not None:
        metrics["failure_mode"] = failure_mode
    return {
        "schema": "cairn.trace.v1",
        "experiment_id": experiment_id,
        "model": model,
        "quantization": quantization,
        "backend": "llama.cpp-server",
        "device": device,
        "seed": seed,
        "task_id": task_id,
        "metrics": metrics,
    }


_DGPU_INSTANCE: str | None = None


def _detect_dgpu_instance() -> str | None:
    if os.name != "nt":
        return None
    ps_cmd = (
        "$ded = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Sort-Object CookedValue -Descending | Select-Object -First 1; "
        "if ($ded) { $ded.InstanceName }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return None


def query_gpu_memory_mib() -> dict[str, float]:
    """Query Dedicated VRAM (nvidia-smi) and dGPU-LUID-isolated Windows Shared GPU Memory (WDDM counter)."""
    global _DGPU_INSTANCE
    dedicated = 0.0
    shared = 0.0
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            dedicated = float(parts[0])
    except Exception:
        pass

    if os.name == "nt":
        if _DGPU_INSTANCE is None:
            _DGPU_INSTANCE = _detect_dgpu_instance()
        if _DGPU_INSTANCE:
            try:
                ps_cmd = (
                    f"$s = (Get-Counter \"\\GPU Adapter Memory({_DGPU_INSTANCE})\\Shared Usage\" "
                    "-ErrorAction SilentlyContinue).CounterSamples | Select-Object -First 1 -ExpandProperty CookedValue; "
                    "if ($null -ne $s) { [math]::Round($s / 1MB, 1) } else { 0 }"
                )
                proc = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    capture_output=True,
                    text=True,
                    timeout=6,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    shared = float(proc.stdout.strip().replace(",", "."))
            except Exception:
                pass
    return {"dedicated_mib": round(dedicated, 1), "shared_mib": round(shared, 1)}


class PeakGpuMemoryMonitor:
    """Polls Dedicated VRAM and Windows Shared GPU Memory in a background thread."""

    def __init__(self, interval_sec: float = 0.5, query_fn=query_gpu_memory_mib) -> None:
        self._interval = interval_sec
        self._query_fn = query_fn
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline = {"dedicated_mib": 0.0, "shared_mib": 0.0}
        self.peak_dedicated_mib = 0.0
        self.peak_shared_mib = 0.0
        self.samples = 0

    def start(self) -> None:
        self.baseline = self._query_fn()
        if os.name == "nt" and self._query_fn is query_gpu_memory_mib:
            for _ in range(3):
                if self.baseline["shared_mib"] > 0.0:
                    break
                time.sleep(0.5)
                self.baseline = self._query_fn()
        self.peak_dedicated_mib = self.baseline["dedicated_mib"]
        self.peak_shared_mib = self.baseline["shared_mib"]
        self.samples = 1
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = self._query_fn()
            if snap["dedicated_mib"] > self.peak_dedicated_mib:
                self.peak_dedicated_mib = snap["dedicated_mib"]
            if snap["shared_mib"] > self.peak_shared_mib:
                self.peak_shared_mib = snap["shared_mib"]
            self.samples += 1
            self._stop.wait(self._interval)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        snap = self._query_fn()
        self.peak_dedicated_mib = max(self.peak_dedicated_mib, snap["dedicated_mib"])
        self.peak_shared_mib = max(self.peak_shared_mib, snap["shared_mib"])
        ded_delta = round(self.peak_dedicated_mib - self.baseline["dedicated_mib"], 1)
        shr_delta = round(self.peak_shared_mib - self.baseline["shared_mib"], 1)
        return {
            "baseline_dedicated_mib": self.baseline["dedicated_mib"],
            "peak_dedicated_mib": round(self.peak_dedicated_mib, 1),
            "dedicated_delta_mib": ded_delta,
            "baseline_shared_mib": self.baseline["shared_mib"],
            "peak_shared_mib": round(self.peak_shared_mib, 1),
            "shared_delta_mib": shr_delta,
            "true_full_gpu": shr_delta < 128.0,
            "samples": self.samples,
        }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def build_llama_server_cmd(
    llama_server: Path,
    gguf_path: Path,
    *,
    port: int,
    context: int,
    kv_type: str,
    flash_attn: bool,
    ngl: int,
    ngram_spec: bool = False,
    reasoning_off: bool = False,
) -> list[str]:
    """Build verified `llama.cpp b13559+` server CLI invocation for consumer 4 GB VRAM GPUs."""
    cmd = [
        str(llama_server),
        "-m",
        str(gguf_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(ngl),
        "-c",
        str(context),
        "-np",
        "1",
        "-b",
        "128",
        "-ub",
        "64",
        "--jinja",
    ]
    if reasoning_off:
        cmd.extend(["--reasoning", "off"])
    if flash_attn:
        cmd.extend(["-fa", "on"])
    if kv_type != "f16":
        cmd.extend(["-ctk", kv_type, "-ctv", kv_type])
    if ngram_spec:
        cmd.extend(
            [
                "--spec-type",
                "ngram-simple",
                "--spec-ngram-simple-size-n",
                "4",
                "--spec-ngram-simple-size-m",
                "16",
                "--spec-ngram-simple-min-hits",
                "1",
            ]
        )
    return cmd


def _wait_for_server_health(port: int, proc: subprocess.Popen, timeout_sec: float = 90.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.perf_counter() + timeout_sec
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.4)
    return False


def _chat_completion(
    port: int,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 2027,
    timeout_sec: float = 180.0,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": "local-gguf",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "stream": False,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning_chars = len(str(msg.get("reasoning_content") or ""))
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    pred_tps = timings.get("predicted_per_second")
    prompt_tps = timings.get("prompt_per_second")
    if pred_tps is None and pred_n > 0 and elapsed > 0:
        pred_tps = pred_n / elapsed
    return {
        "content": content,
        "reasoning_chars": reasoning_chars,
        "prompt_tokens": prompt_n,
        "generated_tokens": pred_n,
        "prompt_tps": round(float(prompt_tps), 2) if prompt_tps is not None else None,
        "decode_tps": round(float(pred_tps), 2) if pred_tps is not None else None,
        "elapsed_sec": round(elapsed, 2),
        "timings": timings,
    }


def _resolve_llama_server(bin_path: Path) -> Path:
    if bin_path.is_dir():
        cand = bin_path / ("llama-server.exe" if os.name == "nt" else "llama-server")
        if cand.exists():
            return cand
    if bin_path.name.lower().startswith("llama-cli"):
        sibling = bin_path.with_name("llama-server.exe" if os.name == "nt" else "llama-server")
        if sibling.exists():
            return sibling
    return bin_path


def run_hardware_matrix_probe(
    llama_server: Path,
    gguf_path: Path,
    *,
    cfg_id: str,
    context: int,
    kv_type: str,
    flash_attn: bool,
    ngl: int,
    n_predict: int,
    user_prompt: str,
    ngram_spec: bool = False,
) -> dict[str, Any]:
    port = _find_free_port()
    cmd = build_llama_server_cmd(
        llama_server,
        gguf_path,
        port=port,
        context=context,
        kv_type=kv_type,
        flash_attn=flash_attn,
        ngl=ngl,
        ngram_spec=ngram_spec,
    )
    mon = PeakGpuMemoryMonitor(interval_sec=0.4)
    mon.start()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    res: dict[str, Any] = {
        "id": cfg_id,
        "context": context,
        "kv_type": kv_type,
        "flash_attn": flash_attn,
        "ngl": ngl,
        "ngram_spec": ngram_spec,
        "status": "unknown",
    }
    try:
        ready = _wait_for_server_health(port, proc, timeout_sec=90.0)
        if not ready:
            res["status"] = "server_failed_to_start"
            res["returncode"] = proc.poll()
        else:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            # Warmup already done by server; run measured completion
            out = _chat_completion(port, msgs, max_tokens=n_predict, temperature=0.0, seed=2027)
            res.update(
                {
                    "status": "ok",
                    "prompt_tokens": out["prompt_tokens"],
                    "generated_tokens": out["generated_tokens"],
                    "prompt_tps": out["prompt_tps"],
                    "decode_tps": out["decode_tps"],
                    "elapsed_sec": out["elapsed_sec"],
                }
            )
            draft_n = out["timings"].get("draft_n")
            draft_acc = out["timings"].get("draft_n_accepted")
            if draft_n:
                res["ngram_draft_n"] = draft_n
                res["ngram_draft_accepted"] = draft_acc
                res["ngram_accept_rate_pct"] = round(100.0 * float(draft_acc or 0) / float(draft_n), 1)
    except Exception as exc:
        res["status"] = f"error:{type(exc).__name__}:{exc}"
    finally:
        proc.terminate()
        try:
            _, stderr_txt = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr_txt = proc.communicate(timeout=5)
        mem = mon.stop()
        res.update(mem)
        res["true_full_gpu"] = bool(mem["true_full_gpu"] and res["status"] == "ok")
        if res["status"] != "ok" and stderr_txt:
            res["stderr_tail"] = stderr_txt[-600:]
    return res


def run_local_quantization_retention_eval(
    llama_server: Path,
    gguf_path: Path,
    *,
    quant_label: str,
    model_name: str,
    device_name: str,
    suite: str,
    limit: int | None,
    fp16_pass_pct: float | None,
    context: int,
    kv_type: str,
    ngl: int,
    max_new_tokens: int,
    out_dir: Path,
    reasoning_off: bool = False,
) -> dict[str, Any]:
    from motif_rust.datasets import MultiPLERustTask, load_multiple_e_humaneval_rs
    from motif_rust.tasks import RustSystemsTask, select_systems_tasks
    from motif_rust.verifier import stitch_multiple_e_rust, stitch_standalone_rust, verify_rust_source

    tasks: list[tuple[str, RustSystemsTask | MultiPLERustTask]] = []
    if suite in {"multiple_e", "both"}:
        for t in load_multiple_e_humaneval_rs(limit=limit):
            tasks.append(("multiple_e_humaneval_rs", t))
    if suite in {"systems", "both"}:
        for t in select_systems_tasks(limit=limit if suite == "systems" else None):
            tasks.append(("cairn_systems", t))

    port = _find_free_port()
    cmd = build_llama_server_cmd(
        llama_server,
        gguf_path,
        port=port,
        context=context,
        kv_type=kv_type,
        flash_attn=True,
        ngl=ngl,
        ngram_spec=False,
        reasoning_off=reasoning_off,
    )
    mon = PeakGpuMemoryMonitor(interval_sec=0.5)
    mon.start()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"cairn_trace_{quant_label.lower()}.jsonl"
    traces: list[dict[str, Any]] = []
    suite_stats: dict[str, dict[str, Any]] = {}

    try:
        if not _wait_for_server_health(port, proc, timeout_sec=90.0):
            raise RuntimeError("llama-server failed to start for QR_q eval")

        exp_id = f"{model_name}-{quant_label.lower()}-rtx3050m"
        for idx, (suite_name, task) in enumerate(tasks, 1):
            user_msg = (
                task.format_instruct_prompt() if isinstance(task, MultiPLERustTask) else task.format_user_prompt()
            )
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            out = _chat_completion(port, msgs, max_tokens=max_new_tokens, temperature=0.0, seed=2027)
            raw = out["content"]
            if isinstance(task, MultiPLERustTask):
                full_src, ext = stitch_multiple_e_rust(task.prompt, raw, task.tests)
            else:
                full_src, ext = stitch_standalone_rust(raw, task.test_harness)
            ver = verify_rust_source(
                task_id=task.task_id,
                full_source=full_src,
                extracted_code=ext,
                use_clippy=not isinstance(task, MultiPLERustTask),
                total_tokens=out["generated_tokens"],
            )
            snap = query_gpu_memory_mib()
            rec = build_cairn_trace_record(
                experiment_id=exp_id,
                model=f"CairnLab/{model_name}",
                quantization=quant_label,
                device=device_name,
                task_id=f"{suite_name}/{task.task_id}",
                compiled=ver.compiled,
                passed=ver.passed_tests,
                generated_tokens=out["generated_tokens"],
                decode_tps=float(out["decode_tps"] or 0.0),
                dedicated_vram_mib=snap["dedicated_mib"],
                shared_gpu_mib=snap["shared_mib"],
                mean_entropy=None,
                seed=2027,
                clippy_clean=ver.clippy_clean,
                failure_mode=ver.failure_mode,
                true_full_gpu=(snap["shared_mib"] - mon.baseline["shared_mib"]) < 128.0,
            )
            traces.append(rec)
            print(
                f"  [{idx:02d}/{len(tasks):02d}] {task.task_id:28s} | {ver.failure_mode:18s} "
                f"| toks={out['generated_tokens']:4d} | {out['decode_tps'] or 0.0:5.1f} tok/s "
                f"| VRAM={snap['dedicated_mib']:.0f} MiB",
                flush=True,
            )
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=5)
        mem = mon.stop()

    with trace_path.open("w", encoding="utf-8") as fh:
        for rec in traces:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    for sname in sorted({r["task_id"].split("/", 1)[0] for r in traces}):
        sub = [r for r in traces if r["task_id"].startswith(f"{sname}/")]
        n = max(len(sub), 1)
        pass_pct = round(100.0 * sum(bool(r["metrics"]["passed"]) for r in sub) / n, 2)
        comp_pct = round(100.0 * sum(bool(r["metrics"]["compiled"]) for r in sub) / n, 2)
        clip_pct = round(100.0 * sum(bool(r["metrics"].get("clippy_clean")) for r in sub) / n, 2)
        mean_tps = round(sum(float(r["metrics"]["decode_tps"]) for r in sub) / n, 2)
        mean_toks = round(sum(int(r["metrics"]["generated_tokens"]) for r in sub) / n, 1)
        sdict: dict[str, Any] = {
            "n": len(sub),
            "compile_at_1_pct": comp_pct,
            "pass_at_1_pct": pass_pct,
            "clippy_clean_pct": clip_pct,
            "mean_tokens": mean_toks,
            "mean_decode_tps": mean_tps,
        }
        if sname == "multiple_e_humaneval_rs" and fp16_pass_pct is not None:
            sdict["quantization_retention"] = compute_quantization_retention(pass_pct, fp16_pass_pct)
        suite_stats[sname] = sdict

    summary = {
        "model": f"CairnLab/{model_name}",
        "quantization": quant_label,
        "gguf_file": gguf_path.name,
        "gguf_size_mib": round(gguf_path.stat().st_size / (1024 * 1024), 1),
        "device": device_name,
        "context": context,
        "kv_type": kv_type,
        "memory": mem,
        "suites": suite_stats,
        "trace_file": str(trace_path),
    }
    summary_path = out_dir / f"qr_eval_{quant_label.lower()}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[qr_eval] Saved summary -> {summary_path}", flush=True)
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description="Headless RTX 3050m 4 GB Local GGUF Benchmark & QR_q Runner")
    p.add_argument("--llama-bin", "--llama-cli", dest="llama_bin", required=True, help="Path to llama-server.exe or llama.cpp bin dir")
    p.add_argument("--gguf", required=True, help="Path to quantized GGUF model (Q4_K_M or Q6_K)")
    p.add_argument("--quant-label", default="Q4_K_M")
    p.add_argument("--model-name", default="motif-rust-3b")
    p.add_argument("--device-name", default="NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)")
    p.add_argument("--out-dir", default="runs/local_rtx3050m")
    p.add_argument("--n-predict", type=int, default=256)
    p.add_argument("--skip-matrix", action="store_true")
    p.add_argument("--eval-suite", choices=["none", "multiple_e", "systems", "both"], default="none")
    p.add_argument("--eval-limit", type=int, default=30)
    p.add_argument("--eval-context", type=int, default=8192)
    p.add_argument("--eval-kv-type", default="q8_0")
    p.add_argument("--eval-max-tokens", type=int, default=1024)
    p.add_argument("--reasoning-off", action="store_true", help="Pass --reasoning off to llama-server for non-thinking apples-to-apples Rust eval")
    p.add_argument("--fp16-pass-pct", type=float, default=None, help="FP16 blind MultiPL-E Pass@1 % for QR_q calculation")
    args = p.parse_args()

    llama_server = _resolve_llama_server(Path(args.llama_bin))
    gguf_path = Path(args.gguf)
    if not llama_server.exists():
        raise FileNotFoundError(f"llama-server not found: {llama_server}")
    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_matrix:
        matrix = [
            {"id": "A_f16kv_4k", "context": 4096, "kv_type": "f16", "flash_attn": True, "ngl": 99, "ngram_spec": False, "prompt": SCRATCH_PROMPT},
            {"id": "B_q8kv_4k", "context": 4096, "kv_type": "q8_0", "flash_attn": True, "ngl": 99, "ngram_spec": False, "prompt": SCRATCH_PROMPT},
            {"id": "C_q8kv_8k", "context": 8192, "kv_type": "q8_0", "flash_attn": True, "ngl": 99, "ngram_spec": False, "prompt": SCRATCH_PROMPT},
            {"id": "D_q8kv_8k_ngram_scratch", "context": 8192, "kv_type": "q8_0", "flash_attn": True, "ngl": 99, "ngram_spec": True, "prompt": SCRATCH_PROMPT},
            {"id": "E_q8kv_8k_ngram_refactor", "context": 8192, "kv_type": "q8_0", "flash_attn": True, "ngl": 99, "ngram_spec": True, "prompt": REFACTOR_PROMPT},
        ]
        results = []
        for cfg in matrix:
            print(f"[matrix] Running {cfg['id']} ({args.quant_label}) ...", flush=True)
            res = run_hardware_matrix_probe(
                llama_server,
                gguf_path,
                cfg_id=cfg["id"],
                context=cfg["context"],
                kv_type=cfg["kv_type"],
                flash_attn=cfg["flash_attn"],
                ngl=cfg["ngl"],
                n_predict=args.n_predict,
                user_prompt=cfg["prompt"],
                ngram_spec=cfg["ngram_spec"],
            )
            results.append(res)
            print(
                f"  -> {res['status']} | decode={res.get('decode_tps')} tok/s | prompt={res.get('prompt_tps')} tok/s "
                f"| peak_VRAM={res['peak_dedicated_mib']} MiB (+{res['dedicated_delta_mib']}) "
                f"| shared_delta={res['shared_delta_mib']} MiB | full_gpu={res['true_full_gpu']}",
                flush=True,
            )
        mpath = out_dir / f"matrix_{args.quant_label.lower()}.json"
        mpath.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[matrix] Saved hardware matrix -> {mpath}", flush=True)

    if args.eval_suite != "none":
        run_local_quantization_retention_eval(
            llama_server,
            gguf_path,
            quant_label=args.quant_label,
            model_name=args.model_name,
            device_name=args.device_name,
            suite=args.eval_suite,
            limit=args.eval_limit,
            fp16_pass_pct=args.fp16_pass_pct,
            context=args.eval_context,
            kv_type=args.eval_kv_type,
            ngl=99,
            max_new_tokens=args.eval_max_tokens,
            out_dir=out_dir,
            reasoning_off=args.reasoning_off,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
