#!/usr/bin/env python3
"""Dual-cloud resilient autonomous runner for Cairn AI Motif-Rust (Colab WSL2 CLI + Kaggle CLI).

Key reliability feature for Colab: runs the remote workload **detached** inside the Colab VM
(`nohup python3 /content/remote_job.py > /content/cairn_out/run.log 2>&1 &`) and polls via short
retry-wrapped `colab exec` calls. Even if the local Windows ISP/TLS connection drops mid-run,
the GPU job keeps running cleanly inside Google Colab without interruption.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

REPO_URL = "https://github.com/Cairn-Artificial-intelligence/cairn-motif-rust.git"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
STAGING_ROOT = PROJECT_ROOT / ".kaggle_runs"


def _win_to_wsl(p: Path) -> str:
    resolved = str(p.resolve()).replace("\\", "/")
    if len(resolved) >= 2 and resolved[1] == ":":
        drive = resolved[0].lower()
        return f"/mnt/{drive}{resolved[2:]}"
    return resolved


def _render_remote_script(
    *,
    repo_url: str,
    branch: str,
    out_dir_remote: str,
    inner_cmd: list[str],
    extra_pip: list[str],
) -> str:
    return textwrap.dedent(
        f"""\
        #!/usr/bin/env python3
        import json
        import os
        import shutil
        import subprocess
        import sys
        import time
        import traceback
        from pathlib import Path

        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["PYTHONUNBUFFERED"] = "1"
        os.environ["HF_HOME"] = "/tmp/hf_cache"
        os.environ["RUSTUP_HOME"] = "/tmp/rustup"
        os.environ["CARGO_HOME"] = "/tmp/cargo"
        os.environ["PATH"] = f"/tmp/cargo/bin:{{os.environ.get('PATH', '')}}"

        OUT_DIR = Path({out_dir_remote!r})
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        WORK_REPO = Path("/tmp/cairn-motif-rust")
        STATUS_FILE = OUT_DIR / "job_status.json"
        T0 = time.time()


        def run(cmd, cwd=None, env=None):
            print("[cmd]", " ".join(map(str, cmd)), flush=True)
            child_env = dict(env or os.environ)
            child_env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                list(map(str, cmd)),
                cwd=cwd,
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, cmd)


        def ensure_rust():
            if shutil.which("rustc") and shutil.which("clippy-driver"):
                print("[rust] Toolchain already present.", flush=True)
            else:
                print("[rust] Installing minimal rustc + clippy via rustup...", flush=True)
                run(
                    [
                        "bash",
                        "-lc",
                        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | "
                        "sh -s -- -y --profile minimal --component clippy --no-modify-path",
                    ],
                    env=dict(os.environ),
                )
            run(["rustc", "--version"])
            run(["clippy-driver", "--version"])


        def main():
            STATUS_FILE.write_text(json.dumps({{"state": "running", "started_at": T0}}), encoding="utf-8")
            try:
                ensure_rust()
                run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "-U",
                        "transformers",
                        "peft",
                        "accelerate",
                        "bitsandbytes",
                        "datasets",
                        "duckdb",
                        "pyarrow",
                        "pyyaml",
                        "pytest",
                        "huggingface_hub",
                        *{extra_pip!r},
                    ]
                )
                if WORK_REPO.exists():
                    run(["git", "-C", str(WORK_REPO), "pull", "--ff-only"])
                else:
                    run(["git", "clone", "--depth", "1", "--branch", {branch!r}, {repo_url!r}, str(WORK_REPO)])

                env = dict(os.environ, PYTHONPATH=str(WORK_REPO / "src"))
                run([sys.executable, "-m", "pytest", "-q"], cwd=str(WORK_REPO), env=env)
                inner = [sys.executable if x == "__PY__" else x for x in {inner_cmd!r}]
                run(inner, cwd=str(WORK_REPO), env=env)

                # Pack any LoRA adapter directory into a single tarball for fast download
                adapter_dir = OUT_DIR / "adapter_final"
                if adapter_dir.exists():
                    run(["tar", "-czf", str(OUT_DIR / "adapter_final.tar.gz"), "-C", str(OUT_DIR), "adapter_final"])

                manifest = {{"state": "complete", "elapsed_sec": round(time.time() - T0, 2)}}
                (OUT_DIR / "cloud_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                STATUS_FILE.write_text(json.dumps(manifest), encoding="utf-8")
                print("[done]", json.dumps(manifest), flush=True)
            except Exception as exc:
                err = {{"state": "error", "error": str(exc), "traceback": traceback.format_exc()}}
                STATUS_FILE.write_text(json.dumps(err, indent=2), encoding="utf-8")
                print("[error]", err["traceback"], flush=True)
                raise


        if __name__ == "__main__":
            main()
        """
    )


def _colab_cmd(
    colab_args: list[str],
    *,
    wsl_distro: str = "Ubuntu",
    retries: int = 6,
    stdin_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        "wsl.exe",
        "-d",
        wsl_distro,
        "-u",
        "root",
        "--",
        "env",
        "PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring",
        "/root/.local/bin/colab",
        *colab_args,
    ]
    last_proc: subprocess.CompletedProcess[str] | None = None
    for attempt in range(1, retries + 1):
        try:
            proc = subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, timeout=90)
        except subprocess.TimeoutExpired:
            if attempt < retries:
                wait = min(15.0, 2.5 * attempt)
                print(f"[colab retry {attempt}/{retries}] colab CLI timed out (90s); waiting {wait:.1f}s...", flush=True)
                time.sleep(wait)
                continue
            if not check:
                return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr="timeout")
            raise RuntimeError(f"colab {' '.join(colab_args)} timed out after {retries} retries.")
        if proc.returncode == 0:
            return proc
        last_proc = proc
        combined = f"{proc.stdout}\n{proc.stderr}"
        is_transient = any(
            k in combined
            for k in ("SSLError", "SSLEOFError", "ConnectionError", "Connection was lost", "Max retries", "502", "503")
        )
        if is_transient and attempt < retries:
            wait = min(15.0, 2.5 * attempt)
            print(f"[colab retry {attempt}/{retries}] transient TLS/network error; waiting {wait:.1f}s...", flush=True)
            time.sleep(wait)
            continue
        if not check:
            return proc
        raise RuntimeError(f"colab {' '.join(colab_args)} failed (rc={proc.returncode}):\n{combined}")
    assert last_proc is not None
    if not check:
        return last_proc
    raise RuntimeError(f"colab {' '.join(colab_args)} failed after {retries} retries.")


def run_on_colab_detached(
    *,
    job_name: str,
    script_text: str,
    gpu: str,
    poll_interval_s: int = 25,
    wsl_distro: str = "Ubuntu",
) -> int:
    stage_dir = STAGING_ROOT / f"colab_{job_name}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    script_path = stage_dir / "remote_job.py"
    script_path.write_text(script_text, encoding="utf-8")
    wsl_script = _win_to_wsl(script_path)

    out_local = ARTIFACTS_ROOT / job_name
    out_local.mkdir(parents=True, exist_ok=True)
    session_name = re.sub(r"[^a-z0-9-]+", "-", job_name.lower()).strip("-")[:32]

    print(f"[colab] Provisioning resilient detached session `{session_name}` (GPU={gpu}) ...", flush=True)
    _colab_cmd(["new", "-s", session_name, "--gpu", gpu], wsl_distro=wsl_distro)

    rc = 0
    try:
        _colab_cmd(["upload", "-s", session_name, wsl_script, "/content/remote_job.py"], wsl_distro=wsl_distro)
        launch_py = (
            "import subprocess, pathlib\n"
            "pathlib.Path('/content/cairn_out').mkdir(parents=True, exist_ok=True)\n"
            "logf = open('/content/cairn_out/run.log', 'wb')\n"
            "p = subprocess.Popen(['python3', '-u', '/content/remote_job.py'], stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "pathlib.Path('/content/cairn_out/pid').write_text(str(p.pid))\n"
            "print('LAUNCHED_PID', p.pid)\n"
        )
        res = _colab_cmd(["exec", "-s", session_name], wsl_distro=wsl_distro, stdin_text=launch_py)
        print(res.stdout.strip(), flush=True)

        printed_lines = 0
        t0 = time.time()
        while True:
            time.sleep(poll_interval_s)
            poll_py = (
                "import json, os, pathlib\n"
                "lp = pathlib.Path('/content/cairn_out/run.log')\n"
                "lines = lp.read_text(encoding='utf-8', errors='replace').splitlines() if lp.exists() else []\n"
                "sp = pathlib.Path('/content/cairn_out/job_status.json')\n"
                "st = json.loads(sp.read_text(encoding='utf-8')) if sp.exists() else {'state': 'starting'}\n"
                "pid_p = pathlib.Path('/content/cairn_out/pid')\n"
                "alive = False\n"
                "if pid_p.exists():\n"
                "    try:\n"
                "        os.kill(int(pid_p.read_text().strip()), 0)\n"
                "        alive = True\n"
                "    except OSError:\n"
                "        alive = False\n"
                f"print(json.dumps({{'state': st.get('state'), 'alive': alive, 'total_lines': len(lines), 'new_lines': lines[{printed_lines}:]}}))\n"
            )
            p_res = _colab_cmd(["exec", "-s", session_name], wsl_distro=wsl_distro, stdin_text=poll_py, check=False)
            if p_res.returncode != 0:
                print(f"[{int(time.time() - t0):4d}s] transient poll issue; retrying...", flush=True)
                continue
            payload_line = ""
            for ln in reversed(p_res.stdout.splitlines()):
                if ln.strip().startswith("{"):
                    payload_line = ln.strip()
                    break
            if not payload_line:
                continue
            info = json.loads(payload_line)
            for new_ln in info.get("new_lines", []):
                print(new_ln, flush=True)
            printed_lines = int(info.get("total_lines", printed_lines))
            state = info.get("state")
            alive = bool(info.get("alive"))
            if state == "complete":
                print(f"[colab] Job `{session_name}` completed cleanly in {int(time.time() - t0)}s.", flush=True)
                break
            if state == "error" or (not alive and state != "starting"):
                print(f"[colab] Job `{session_name}` stopped with state={state}, alive={alive}.", file=sys.stderr, flush=True)
                rc = 1
                break

        # Pull all produced artifacts back to Windows with automatic TLS retries
        for fname in (
            "summary.json",
            "summary.md",
            "traces.parquet",
            "traces.jsonl",
            "sft_metrics.jsonl",
            "adapter_final.tar.gz",
            "cloud_manifest.json",
            "run.log",
        ):
            remote_file = f"/content/cairn_out/{fname}"
            local_wsl = _win_to_wsl(out_local / fname)
            d_res = _colab_cmd(
                ["download", "-s", session_name, remote_file, local_wsl],
                wsl_distro=wsl_distro,
                retries=4,
                check=False,
            )
            if d_res.returncode == 0:
                print(f"[download] {fname} -> {out_local / fname}", flush=True)
    finally:
        print(f"[colab] Releasing session `{session_name}` ...", flush=True)
        _colab_cmd(["stop", "-s", session_name], wsl_distro=wsl_distro, retries=6, check=False)
    return rc


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "cairn-rust-job"


def _detect_kaggle_user(explicit_owner: str | None = None) -> str:
    if explicit_owner:
        return explicit_owner.strip()
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value("username")
    if not user:
        raise RuntimeError("Kaggle CLI not authenticated. Run `kaggle auth login` first.")
    return str(user).strip()


def run_on_kaggle(
    *,
    job_name: str,
    script_text: str,
    accelerator: str,
    owner: str | None = None,
    wait: bool = False,
    kernel_sources: list[str] | None = None,
) -> int:
    user = _detect_kaggle_user(owner)
    slug = _slugify(job_name)
    if len(slug) < 5:
        slug = f"cairn-{slug}"
    kernel_ref = f"{user}/{slug}"
    stage_dir = STAGING_ROOT / f"kaggle_{slug}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": kernel_ref,
        "title": " ".join(p for p in slug.split("-") if p),
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": "tpu" not in accelerator.lower() and accelerator.lower() != "none",
        "enable_tpu": "tpu" in accelerator.lower(),
        "enable_internet": True,
        "machine_shape": None if accelerator.lower() == "none" else accelerator,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": list(kernel_sources or []),
        "model_sources": [],
    }
    (stage_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (stage_dir / "run.py").write_text(script_text, encoding="utf-8")

    push_cmd = ["kaggle", "kernels", "push", "-p", str(stage_dir)]
    if accelerator.lower() != "none":
        push_cmd.extend(["--accelerator", accelerator])
    for attempt in range(1, 6):
        proc = subprocess.run(push_cmd, text=True, capture_output=True)
        if proc.returncode == 0:
            print(proc.stdout.strip(), flush=True)
            break
        if attempt == 5:
            raise RuntimeError(f"kaggle push failed:\n{proc.stdout}\n{proc.stderr}")
        time.sleep(3 * attempt)

    if not wait:
        print(f"[kaggle] Submitted {kernel_ref} (https://www.kaggle.com/code/{kernel_ref})", flush=True)
        return 0

    t0 = time.time()
    while True:
        time.sleep(25)
        st = subprocess.run(["kaggle", "kernels", "status", kernel_ref], text=True, capture_output=True)
        line = (st.stdout or st.stderr).strip()
        print(f"[{int(time.time() - t0):4d}s] {line}", flush=True)
        if "complete" in line.lower():
            out_local = ARTIFACTS_ROOT / slug
            out_local.mkdir(parents=True, exist_ok=True)
            subprocess.run(["kaggle", "kernels", "output", kernel_ref, "-p", str(out_local), "-o"], check=True)
            print(f"[kaggle] Artifacts downloaded to {out_local}", flush=True)
            return 0
        if "error" in line.lower() or "cancel" in line.lower():
            subprocess.run(["kaggle", "kernels", "logs", kernel_ref], check=False)
            return 1


def main() -> int:
    p = argparse.ArgumentParser(description="Cairn Motif-Rust Resilient Dual-Cloud Runner")
    p.add_argument("--cloud", choices=["colab", "kaggle"], default="colab")
    p.add_argument("--gpu", default="T4", help="Colab GPU (T4, L4, A100)")
    p.add_argument("--accelerator", default="NvidiaTeslaT4", help="Kaggle accelerator (NvidiaTeslaT4)")
    p.add_argument("--owner", default=None, help="Optional Kaggle username")
    p.add_argument("--wait", action="store_true", help="Wait for Kaggle completion and download artifacts")
    p.add_argument("--repo-url", default=REPO_URL)
    p.add_argument("--branch", default="main")
    p.add_argument("--job-name", default="motif-rust-eval")
    p.add_argument("--kaggle-kernel-source", action="append", default=[], help="Mount prior Kaggle kernel output")
    p.add_argument("--poll-interval", type=int, default=25)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("eval", help="Run Rust benchmark evaluation")
    pe.add_argument("--models", nargs="+", required=True)
    pe.add_argument("--suite", choices=["systems", "multiple_e", "both"], default="both")
    pe.add_argument("--modes", nargs="+", default=["non_thinking"])
    pe.add_argument("--max-new-tokens", type=int, default=1024)
    pe.add_argument("--limit", type=int, default=None)
    pe.add_argument("--repair-turns", type=int, default=0)
    pe.add_argument("--adapter-path", default=None)
    pe.add_argument("--load-in-4bit", action="store_true")

    ps = sub.add_parser("sft", help="Run Stage A Strandset-Rust-v1 SFT")
    ps.add_argument("--model", required=True)
    ps.add_argument("--max-steps", type=int, default=300)
    ps.add_argument("--max-samples", type=int, default=4000)
    ps.add_argument("--grad-accum", type=int, default=8)
    ps.add_argument("--lr", type=float, default=1.5e-4)
    ps.add_argument("--eval-every-steps", type=int, default=100)
    ps.add_argument("--merge-top-k", type=int, default=2)
    ps.add_argument("--eval-after", action="store_true")
    ps.add_argument("--load-in-4bit", action="store_true")

    pr = sub.add_parser("rlvr", help="Run Stage B Compiler-in-the-Loop RLVR")
    pr.add_argument("--model", required=True)
    pr.add_argument("--init-adapter", default=None)
    pr.add_argument("--algo", choices=["dapo_drgrpo", "sapo"], default="dapo_drgrpo")
    pr.add_argument("--reward-phase", choices=["accuracy", "long2short"], default="accuracy")
    pr.add_argument("--no-mgpo", action="store_true")
    pr.add_argument("--steps", type=int, default=40)
    pr.add_argument("--group-size", type=int, default=4)
    pr.add_argument("--systems-ratio", type=float, default=0.5)
    pr.add_argument("--max-new-tokens", type=int, default=640)
    pr.add_argument("--eval-every-steps", type=int, default=20)
    pr.add_argument("--eval-after", action="store_true")
    pr.add_argument("--load-in-4bit", action="store_true")

    prel = sub.add_parser("release", help="Run Stage C Full 156 MultiPL-E Eval + GGUF Q4_K_M/Q6_K Export")
    prel.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    prel.add_argument("--release-variant", choices=["sft", "rlvr"], default="rlvr")
    prel.add_argument("--model-name", default="motif-rust-3b")
    prel.add_argument("--skip-eval", action="store_true")

    args = p.parse_args()
    out_remote = "/content/cairn_out" if args.cloud == "colab" else "/kaggle/working/out"

    if args.cmd == "eval":
        inner = [
            "__PY__",
            "scripts/eval_rust.py",
            "--models",
            *args.models,
            "--suite",
            args.suite,
            "--modes",
            *args.modes,
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--repair-turns",
            str(args.repair_turns),
            "--out-dir",
            out_remote,
        ]
        if args.limit is not None:
            inner.extend(["--limit", str(args.limit)])
        if args.adapter_path:
            inner.extend(["--adapter-path", args.adapter_path])
        if args.load_in_4bit:
            inner.append("--load-in-4bit")
    elif args.cmd == "sft":
        inner = [
            "__PY__",
            "scripts/train_sft_strandset.py",
            "--model",
            args.model,
            "--max-steps",
            str(args.max_steps),
            "--max-samples",
            str(args.max_samples),
            "--grad-accum",
            str(args.grad_accum),
            "--lr",
            str(args.lr),
            "--eval-every-steps",
            str(args.eval_every_steps),
            "--merge-top-k",
            str(args.merge_top_k),
            "--out-dir",
            out_remote,
        ]
        if args.eval_after:
            inner.append("--eval-after")
        if args.load_in_4bit:
            inner.append("--load-in-4bit")
    elif args.cmd == "rlvr":
        inner = [
            "__PY__",
            "scripts/train_rlvr_rust.py",
            "--model",
            args.model,
            "--algo",
            args.algo,
            "--reward-phase",
            args.reward_phase,
            "--steps",
            str(args.steps),
            "--group-size",
            str(args.group_size),
            "--systems-ratio",
            str(args.systems_ratio),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--eval-every-steps",
            str(args.eval_every_steps),
            "--out-dir",
            out_remote,
        ]
        if args.init_adapter:
            inner.extend(["--init-adapter", args.init_adapter])
        if args.no_mgpo:
            inner.append("--no-mgpo")
        if args.eval_after:
            inner.append("--eval-after")
        if args.load_in_4bit:
            inner.append("--load-in-4bit")
    else:
        inner = [
            "__PY__",
            "scripts/release_motif_rust.py",
            "--base-model",
            args.base_model,
            "--release-variant",
            args.release_variant,
            "--model-name",
            args.model_name,
            "--out-dir",
            out_remote,
        ]
        if args.skip_eval:
            inner.append("--skip-eval")

    script = _render_remote_script(
        repo_url=args.repo_url,
        branch=args.branch,
        out_dir_remote=out_remote,
        inner_cmd=inner,
        extra_pip=[],
    )

    if args.cloud == "colab":
        return run_on_colab_detached(
            job_name=args.job_name,
            script_text=script,
            gpu=args.gpu,
            poll_interval_s=args.poll_interval,
        )

    return run_on_kaggle(
        job_name=args.job_name,
        script_text=script,
        accelerator=args.accelerator,
        owner=args.owner,
        wait=args.wait,
        kernel_sources=args.kaggle_kernel_source,
    )


if __name__ == "__main__":
    raise SystemExit(main())
