#!/usr/bin/env python3
"""Dual-cloud autonomous runner for Cairn AI Motif-Rust (Colab WSL2 CLI + Kaggle CLI).

Zero manual notebooks. Installs `rustup` (`rustc` + `clippy`) automatically on the remote GPU VM,
runs `eval_rust.py` or `train_sft_strandset.py`, and downloads all JSON/Markdown/Parquet artifacts
back to `cairn-motif-rust/artifacts/<job>/`.

Examples:
    python scripts/cloud_run.py --cloud colab --gpu T4 eval --models Qwen/Qwen3.5-2B Qwen/Qwen2.5-Coder-3B-Instruct --suite both --limit 30
    python scripts/cloud_run.py --cloud kaggle eval --models Qwen/Qwen3.5-2B --suite both --wait
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import textwrap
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
        from pathlib import Path

        os.environ["USE_HUB_KERNELS"] = "NO"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HOME"] = "/tmp/hf_cache"
        os.environ["RUSTUP_HOME"] = "/tmp/rustup"
        os.environ["CARGO_HOME"] = "/tmp/cargo"
        os.environ["PATH"] = f"/tmp/cargo/bin:{{os.environ.get('PATH', '')}}"

        OUT_DIR = Path({out_dir_remote!r})
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        WORK_REPO = Path("/tmp/cairn-motif-rust")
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
            manifest = {{"elapsed_sec": round(time.time() - T0, 2), "status": "ok"}}
            (OUT_DIR / "cloud_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print("[done]", json.dumps(manifest), flush=True)


        if __name__ == "__main__":
            main()
        """
    )


def run_on_colab(
    *,
    job_name: str,
    script_text: str,
    gpu: str,
    timeout_s: int,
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

    colab_prefix = [
        "wsl.exe",
        "-d",
        wsl_distro,
        "-u",
        "root",
        "--",
        "env",
        "PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring",
        "/root/.local/bin/colab",
    ]
    print(f"[colab] Launching session `{session_name}` on GPU={gpu} ...", flush=True)
    rc = 0
    try:
        subprocess.check_call(
            [
                *colab_prefix,
                "run",
                "--gpu",
                gpu,
                "--keep",
                "-s",
                session_name,
                "--timeout",
                str(timeout_s),
                wsl_script,
            ]
        )
        # Download summary + traces back to Windows
        for fname in ("summary.json", "summary.md", "traces.parquet", "traces.jsonl", "cloud_manifest.json"):
            remote_file = f"/content/cairn_out/{fname}"
            local_wsl = _win_to_wsl(out_local / fname)
            subprocess.run(
                [*colab_prefix, "download", "-s", session_name, remote_file, local_wsl],
                check=False,
            )
        print(f"[colab] Artifacts downloaded to {out_local}", flush=True)
    except subprocess.CalledProcessError as exc:
        rc = exc.returncode
    finally:
        print(f"[colab] Releasing session `{session_name}` ...", flush=True)
        subprocess.run([*colab_prefix, "stop", "-s", session_name], check=False)
    return rc


def main() -> int:
    p = argparse.ArgumentParser(description="Cairn Motif-Rust Dual-Cloud Runner")
    p.add_argument("--cloud", choices=["colab", "kaggle"], default="colab")
    p.add_argument("--gpu", default="T4", help="Colab GPU (T4, L4, A100)")
    p.add_argument("--repo-url", default=REPO_URL)
    p.add_argument("--branch", default="main")
    p.add_argument("--job-name", default="motif-rust-eval")
    p.add_argument("--timeout", type=int, default=0)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("eval", help="Run Rust benchmark evaluation")
    pe.add_argument("--models", nargs="+", required=True)
    pe.add_argument("--suite", choices=["systems", "multiple_e", "both"], default="both")
    pe.add_argument("--modes", nargs="+", default=["non_thinking"])
    pe.add_argument("--max-new-tokens", type=int, default=1024)
    pe.add_argument("--limit", type=int, default=None)
    pe.add_argument("--repair-turns", type=int, default=0)
    pe.add_argument("--load-in-4bit", action="store_true")

    ps = sub.add_parser("sft", help="Run Stage A Strandset-Rust-v1 SFT")
    ps.add_argument("--model", required=True)
    ps.add_argument("--max-steps", type=int, default=300)
    ps.add_argument("--max-samples", type=int, default=4000)
    ps.add_argument("--load-in-4bit", action="store_true")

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
        if args.load_in_4bit:
            inner.append("--load-in-4bit")
    else:
        inner = [
            "__PY__",
            "scripts/train_sft_strandset.py",
            "--model",
            args.model,
            "--max-steps",
            str(args.max_steps),
            "--max-samples",
            str(args.max_samples),
            "--out-dir",
            out_remote,
        ]
        if args.load_in_4bit:
            inner.append("--load-in-4bit")

    script = _render_remote_script(
        repo_url=args.repo_url,
        branch=args.branch,
        out_dir_remote=out_remote,
        inner_cmd=inner,
        extra_pip=[],
    )

    if args.cloud == "colab":
        return run_on_colab(job_name=args.job_name, script_text=script, gpu=args.gpu, timeout_s=args.timeout)

    raise NotImplementedError("Use --cloud colab for instant zero-queue T4, or Kaggle staging coming next.")


if __name__ == "__main__":
    raise SystemExit(main())
