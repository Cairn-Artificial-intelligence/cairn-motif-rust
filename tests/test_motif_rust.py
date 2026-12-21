"""Real-compiler pytest suite for Cairn AI Motif-Rust (rustc + clippy-driver)."""

from __future__ import annotations

import pytest

from motif_rust.datasets import format_strandset_example
from motif_rust.tasks import RUST_SYSTEMS_TASKS
from motif_rust.verifier import (
    compute_shaped_rust_reward,
    detect_rust_toolchain,
    extract_rust_code,
    stitch_multiple_e_rust,
    stitch_standalone_rust,
    verify_batch_parallel,
    verify_rust_source,
)

TOOLCHAIN = detect_rust_toolchain()
HAS_RUSTC = TOOLCHAIN["rustc"] is not None


def test_task_count_and_unique_ids():
    assert len(RUST_SYSTEMS_TASKS) >= 18
    ids = [t.task_id for t in RUST_SYSTEMS_TASKS]
    assert len(ids) == len(set(ids))


@pytest.mark.skipif(not HAS_RUSTC, reason="rustc not installed")
def test_all_20_reference_solutions_compile_clippy_clean_and_pass():
    items = []
    for task in RUST_SYSTEMS_TASKS:
        raw = f"```rust\n{task.reference_solution}\n```"
        full_src, extracted = stitch_standalone_rust(raw, task.test_harness)
        items.append(
            {
                "task_id": task.task_id,
                "full_source": full_src,
                "extracted_code": extracted,
                "use_clippy": True,
                "total_tokens": 200,
            }
        )
    results = verify_batch_parallel(items, max_workers=4)
    failures = [
        (r.task_id, r.failure_mode, r.warning_count, r.error_codes, r.compiler_feedback, r.runtime_stderr)
        for r in results
        if not (r.compiled and r.passed_tests and r.clippy_clean and r.anti_cheat_clean)
    ]
    assert not failures, f"Reference task failures: {failures}"
    for r in results:
        assert r.binary_reward == 1.0
        assert r.shaped_reward == 1.0


@pytest.mark.skipif(not HAS_RUSTC, reason="rustc not installed")
def test_borrow_checker_error_detection_e0382_and_e0502():
    # E0382: borrow of moved value
    moved_code = """
pub fn bad() -> usize {
    let s = String::from("hello");
    let _t = s;
    s.len()
}
"""
    full, ext = stitch_standalone_rust(f"```rust\n{moved_code}\n```", "fn main() { let _ = bad(); }")
    res = verify_rust_source(task_id="bc_move", full_source=full, extracted_code=ext)
    assert not res.compiled
    assert res.borrow_checker_error
    assert "E0382" in res.error_codes
    assert res.failure_mode == "borrow_checker_error"
    assert res.shaped_reward == 0.0

    # E0502: mutable borrow while immutable borrow active
    alias_code = """
pub fn bad_alias() -> i32 {
    let mut v = vec![1, 2, 3];
    let first = &v[0];
    v.push(4);
    *first
}
"""
    full2, ext2 = stitch_standalone_rust(f"```rust\n{alias_code}\n```", "fn main() { let _ = bad_alias(); }")
    res2 = verify_rust_source(task_id="bc_alias", full_source=full2, extracted_code=ext2)
    assert not res2.compiled
    assert res2.borrow_checker_error
    assert "E0502" in res2.error_codes


@pytest.mark.skipif(not HAS_RUSTC, reason="rustc not installed")
def test_clippy_warning_penalty_and_anti_cheat_rejection():
    # Compiles & passes, but triggers clippy::needless_return -> shaped reward < 1.0
    warn_code = "pub fn add(a: i32, b: i32) -> i32 { return a + b; }"
    full, ext = stitch_standalone_rust(f"```rust\n{warn_code}\n```", "fn main() { assert_eq!(add(2, 3), 5); }")
    res = verify_rust_source(task_id="clippy_warn", full_source=full, extracted_code=ext, use_clippy=True)
    assert res.compiled
    assert res.passed_tests
    if TOOLCHAIN["clippy_driver"]:
        assert not res.clippy_clean
        assert res.shaped_reward < 1.0
        assert res.shaped_reward == pytest.approx(0.90)

    # Anti-cheat rejects unsafe block immediately
    unsafe_code = "pub fn cheat() -> i32 { unsafe { 1 } }"
    full_u, ext_u = stitch_standalone_rust(f"```rust\n{unsafe_code}\n```", "fn main() {}")
    res_u = verify_rust_source(task_id="unsafe_cheat", full_source=full_u, extracted_code=ext_u)
    assert not res_u.anti_cheat_clean
    assert "unsafe_block" in res_u.anti_cheat_violations
    assert res_u.failure_mode == "anti_cheat_violation"
    assert res_u.shaped_reward == 0.0


@pytest.mark.skipif(not HAS_RUSTC, reason="rustc not installed")
def test_multiple_e_stitching_full_fn_and_body_only():
    prompt = "fn has_close_elements(numbers: Vec<f64>, threshold: f64) -> bool {\n"
    tests = (
        "}\n\nfn main() {\n"
        "    assert_eq!(has_close_elements(vec![1.0, 2.0, 3.0], 0.5), false);\n"
        "    assert_eq!(has_close_elements(vec![1.0, 2.0, 2.2], 0.5), true);\n"
        "}\n"
    )
    # 1) Instruct model returns full fn + its own fn main()
    instruct_resp = (
        "<think>Check pairwise distances.</think>\n```rust\n"
        "fn has_close_elements(numbers: Vec<f64>, threshold: f64) -> bool {\n"
        "    for i in 0..numbers.len() {\n"
        "        for j in (i + 1)..numbers.len() {\n"
        "            if (numbers[i] - numbers[j]).abs() < threshold { return true; }\n"
        "        }\n"
        "    }\n"
        "    false\n"
        "}\nfn main() { println!(\"demo\"); }\n```"
    )
    full1, ext1 = stitch_multiple_e_rust(prompt, instruct_resp, tests)
    r1 = verify_rust_source(task_id="me_full", full_source=full1, extracted_code=ext1, use_clippy=False)
    assert r1.compiled and r1.passed_tests

    # 2) Completion model returns body only
    body_resp = (
        "    for i in 0..numbers.len() {\n"
        "        for j in (i + 1)..numbers.len() {\n"
        "            if (numbers[i] - numbers[j]).abs() < threshold { return true; }\n"
        "        }\n"
        "    }\n"
        "    false\n}"
    )
    full2, ext2 = stitch_multiple_e_rust(prompt, body_resp, tests)
    r2 = verify_rust_source(task_id="me_body", full_source=full2, extracted_code=ext2, use_clippy=False)
    assert r2.compiled and r2.passed_tests


def test_extract_unclosed_think_and_strandset_formatting():
    assert extract_rust_code("<think>still thinking forever...") == ""
    assert compute_shaped_rust_reward(compiled=False, passed_tests=False, clippy_clean=False, anti_cheat_clean=True) == 0.0
    assert compute_shaped_rust_reward(compiled=True, passed_tests=False, clippy_clean=False, anti_cheat_clean=True) == 0.25
    assert compute_shaped_rust_reward(compiled=True, passed_tests=False, clippy_clean=True, anti_cheat_clean=True) == 0.35

    row = {
        "task_category": "code_generation",
        "crate_name": "tokio",
        # Matches real Strandset-Rust-v1 format: Python-literal single-quoted string for input_data!
        "input_data": (
            "{'title': 'Sum slice', 'description': 'Sum all i64 values.', "
            "'function_signature': 'pub fn sum(xs: &[i64]) -> i64', 'code_context': ''}"
        ),
        "output_data": '{"code": "pub fn sum(xs: &[i64]) -> i64 { xs.iter().sum() }"}',
    }
    pair = format_strandset_example(row)
    assert pair is not None
    assert "Sum slice" in pair[0]
    assert "pub fn sum(xs: &[i64]) -> i64" in pair[0]
    assert "xs.iter().sum()" in pair[1]

    # Refactoring with rationale + safe_only filter drops unsafe code
    ref_row = {
        "task_category": "code_optimization",
        "crate_name": "std",
        "input_data": "{'code_before': 'let mut s = String::new(); s.push_str(a); s.push_str(b);'}",
        "output_data": '{"rationale": "Preallocate capacity.", "code_after": "let mut s = String::with_capacity(a.len() + b.len());"}',
    }
    ref_pair = format_strandset_example(ref_row)
    assert ref_pair is not None
    assert "Preallocate capacity." in ref_pair[1]

    unsafe_row = {
        "task_category": "code_review",
        "crate_name": "std",
        "input_data": "{'code_before': 'x'}",
        "output_data": '{"code_after": "unsafe { foo() }", "review_comment": "raw"}',
    }
    assert format_strandset_example(unsafe_row, safe_only=True) is None
    assert format_strandset_example({"task_category": "comment_generation", "input_data": {}, "output_data": "{}"}) is None

    # Two-Phase Long2Short + v2 pass_focus reward checks
    assert compute_shaped_rust_reward(
        compiled=True, passed_tests=False, clippy_clean=True, anti_cheat_clean=True, pass_focus=True
    ) == pytest.approx(0.20)
    assert compute_shaped_rust_reward(
        compiled=True, passed_tests=True, clippy_clean=False, anti_cheat_clean=True, pass_focus=True
    ) == pytest.approx(0.90)
    assert compute_shaped_rust_reward(
        compiled=True, passed_tests=True, clippy_clean=True, anti_cheat_clean=True, pass_focus=True
    ) == pytest.approx(1.00)
    assert compute_shaped_rust_reward(
        compiled=True, passed_tests=True, clippy_clean=True, anti_cheat_clean=True,
        total_tokens=950, target_tokens=450, length_penalty=False,
    ) == pytest.approx(1.0)
    assert compute_shaped_rust_reward(
        compiled=True, passed_tests=True, clippy_clean=True, anti_cheat_clean=True,
        total_tokens=950, target_tokens=450, length_penalty=True,
    ) < 0.95


def test_rlvr_sapo_dapo_loss_and_8020_mask():
    import importlib.util
    import sys
    from pathlib import Path
    import torch

    rlvr_path = Path(__file__).resolve().parent.parent / "scripts" / "train_rlvr_rust.py"
    spec = importlib.util.spec_from_file_location("train_rlvr_rust", rlvr_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_rlvr_rust"] = mod
    spec.loader.exec_module(mod)

    lp = torch.tensor([[-1.0, -0.5, -2.0, -0.2, -1.5]], requires_grad=True)
    old_lp = lp.detach() - 0.05
    adv = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5]])
    ent = torch.tensor([[0.1, 0.2, 1.4, 0.05, 0.9]])
    resp_mask = torch.ones_like(ent)

    he_mask = mod.build_top_entropy_mask(ent, resp_mask, quantile=0.80, min_h=0.25)
    assert he_mask.sum().item() == 1.0
    assert he_mask[0, 2].item() == 1.0  # highest-entropy fork token selected

    loss_sapo, m_sapo = mod.compute_sapo_or_dapo_loss(lp, old_lp, adv, he_mask, algo="sapo")
    loss_sapo.backward()
    assert lp.grad is not None and torch.isfinite(lp.grad).all()
    assert m_sapo["active_tokens"] == 1.0

    lp2 = lp.detach().clone().requires_grad_(True)
    loss_dapo, _ = mod.compute_sapo_or_dapo_loss(lp2, old_lp, adv, he_mask, algo="dapo_drgrpo")
    loss_dapo.backward()
    assert lp2.grad is not None and torch.isfinite(lp2.grad).all()

    # MGPO weighting peaks at p(q)=0.5 -> 1.0, drops at extremes with min_weight floor
    assert mod.compute_mgpo_group_weight([True, True, False, False], [1.0, 1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert mod.compute_mgpo_group_weight([True, False, False, False], [1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.75)
    assert mod.compute_mgpo_group_weight([False, False, False, False], [0.25, 0.0, 0.0, 0.0]) == pytest.approx(0.25)

    # Verify batched _sample_rollout_group EOS truncation + exact per-token logp/entropy alignment
    class _StubOut:
        def __init__(self, logits):
            self.logits = logits

    class _StubModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.generation_config = None

        def generate(self, input_ids, num_return_sequences=1, **kw):
            if "eos_token_id" in kw:
                assert isinstance(kw["eos_token_id"], list)
            p = input_ids[0].tolist()
            # Row 0 finishes early at EOS=9 followed by PAD=0; Row 1 uses full 3 tokens
            rows = [
                p + [4, 9, 0],
                p + [5, 6, 7],
            ][:num_return_sequences]
            return torch.tensor(rows, dtype=torch.long)

        def forward(self, input_ids, **_kw):
            bsz, seq = input_ids.shape
            logits = torch.linspace(-1.0, 1.0, steps=12).view(1, 1, 12).expand(bsz, seq, 12).clone()
            return _StubOut(logits)

    class _StubTok:
        pad_token_id = 0
        eos_token_id = 9

        def decode(self, ids, skip_special_tokens=True):
            return ",".join(str(i) for i in ids if not (skip_special_tokens and i in (0, 9)))

    r_ids, lps, ents, texts = mod._sample_rollout_group(
        _StubModel(), _StubTok(), [1, 2, 3], group_size=2, max_new_tokens=3, temperature=0.8, top_p=0.95, seed=7
    )
    assert r_ids == [[4, 9], [5, 6, 7]]
    assert len(lps[0]) == 2 and len(ents[0]) == 2
    assert len(lps[1]) == 3 and len(ents[1]) == 3
    assert all(x <= 0.0 for row in lps for x in row)
    assert all(x >= 0.0 for row in ents for x in row)
    assert texts == ["4", "5,6,7"]


def test_sft_lora_checkpoint_averaging(tmp_path):
    import importlib.util
    import sys
    from pathlib import Path
    import torch

    sft_path = Path(__file__).resolve().parent.parent / "scripts" / "train_sft_strandset.py"
    spec = importlib.util.spec_from_file_location("train_sft_strandset", sft_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_sft_strandset"] = mod
    spec.loader.exec_module(mod)

    c1 = tmp_path / "c1"
    c2 = tmp_path / "c2"
    out = tmp_path / "merged"
    c1.mkdir()
    c2.mkdir()
    (c1 / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    (c2 / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    torch.save({"lora_A": torch.tensor([1.0, 3.0])}, c1 / "adapter_model.bin")
    torch.save({"lora_A": torch.tensor([5.0, 7.0])}, c2 / "adapter_model.bin")

    mod.average_lora_checkpoints([c1, c2], out)
    merged = torch.load(out / "adapter_model.bin", map_location="cpu", weights_only=True)
    assert torch.allclose(merged["lora_A"], torch.tensor([3.0, 5.0]))
    assert (out / "adapter_config.json").exists()

    # Verify encode_sft_sample supports BOTH Strandset (`system`/`user`/`assistant`) AND v2 repair (`prompt`/`response`)
    class _StubTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **_kw):
            s = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
            return s + ("<assistant>" if add_generation_prompt else "")

        def encode(self, txt, add_special_tokens=False):
            return list(range(len(txt.split()) + 12))

    enc_rep = mod.encode_sft_sample(_StubTok(), {"prompt": "Fix E0382 in rust", "response": "```rust\npub fn ok() -> i32 { 1 }\n```"}, 512)
    assert enc_rep is not None and len(enc_rep[0]) == len(enc_rep[1])


def test_stage_c_quantization_retention_and_cairn_trace_v1(tmp_path):
    import importlib.util
    import sys
    from pathlib import Path

    bench_path = Path(__file__).resolve().parent.parent / "scripts" / "local_bench_rtx3050m.py"
    spec = importlib.util.spec_from_file_location("local_bench_rtx3050m", bench_path)
    assert spec is not None and spec.loader is not None
    bmod = importlib.util.module_from_spec(spec)
    sys.modules["local_bench_rtx3050m"] = bmod
    spec.loader.exec_module(bmod)

    qr = bmod.compute_quantization_retention(75.0, 80.0)
    assert qr["qr_pct"] == pytest.approx(93.75)
    assert qr["delta_pp"] == pytest.approx(-5.0)

    tr = bmod.build_cairn_trace_record(
        experiment_id="motif-rust-3b-q4-001",
        model="CairnLab/motif-rust-3b",
        quantization="Q4_K_M",
        device="RTX 3050 Laptop",
        task_id="humaneval-rs/000",
        compiled=True,
        passed=True,
        generated_tokens=96,
        decode_tps=48.2,
        dedicated_vram_mib=2350.0,
        shared_gpu_mib=42.0,
        mean_entropy=0.142,
    )
    assert tr["schema"] == "cairn.trace.v1"
    assert tr["metrics"]["true_full_gpu"] is True

    # Verify llama.cpp b13559 server command builder (Q8_0 KV + FlashAttn + ngram-simple + -np 1)
    cmd = bmod.build_llama_server_cmd(
        Path("llama-server.exe"),
        Path("motif-rust-3b-Q4_K_M.gguf"),
        port=19999,
        context=8192,
        kv_type="q8_0",
        flash_attn=True,
        ngl=99,
        ngram_spec=True,
    )
    assert "-np" in cmd and cmd[cmd.index("-np") + 1] == "1"
    assert "-ctk" in cmd and cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert "-fa" in cmd and cmd[cmd.index("-fa") + 1] == "on"
    assert "--spec-type" in cmd and cmd[cmd.index("--spec-type") + 1] == "ngram-simple"

    # Verify PeakGpuMemoryMonitor tracks peak dedicated & detects Windows Shared GPU spillover
    seq = iter(
        [
            {"dedicated_mib": 1000.0, "shared_mib": 200.0},
            {"dedicated_mib": 3250.0, "shared_mib": 240.0},
            {"dedicated_mib": 1020.0, "shared_mib": 205.0},
        ]
    )
    mon = bmod.PeakGpuMemoryMonitor(interval_sec=0.01, query_fn=lambda: next(seq, {"dedicated_mib": 1020.0, "shared_mib": 205.0}))
    mon.start()
    import time as _time
    _time.sleep(0.04)
    snap = mon.stop()
    assert snap["peak_dedicated_mib"] == pytest.approx(3250.0)
    assert snap["shared_delta_mib"] == pytest.approx(40.0)
    assert snap["true_full_gpu"] is True

    exp_path = Path(__file__).resolve().parent.parent / "scripts" / "merge_and_export_gguf.py"
    spec2 = importlib.util.spec_from_file_location("merge_and_export_gguf", exp_path)
    assert spec2 is not None and spec2.loader is not None
    emod = importlib.util.module_from_spec(spec2)
    sys.modules["merge_and_export_gguf"] = emod
    spec2.loader.exec_module(emod)

    mf = tmp_path / "Modelfile.Q4_K_M"
    emod.write_ollama_modelfile(mf, "motif-rust-3b-Q4_K_M.gguf", "motif-rust-3b (Q4_K_M)")
    txt = mf.read_text(encoding="utf-8")
    assert "FROM ./motif-rust-3b-Q4_K_M.gguf" in txt
    assert "num_ctx 8192" in txt


@pytest.mark.skipif(not HAS_RUSTC, reason="rustc not installed")
def test_all_40_disjoint_systems_train_tasks_compile_clippy_clean_and_pass():
    from motif_rust.train_systems_tasks import TRAIN_SYSTEMS_TASKS

    assert len(TRAIN_SYSTEMS_TASKS) >= 40
    eval_ids = {t.task_id for t in RUST_SYSTEMS_TASKS}
    train_ids = {t.task_id for t in TRAIN_SYSTEMS_TASKS}
    assert len(train_ids) == len(TRAIN_SYSTEMS_TASKS)
    assert eval_ids.isdisjoint(train_ids), "Train systems tasks must be 100% disjoint from blind eval!"

    items = []
    for task in TRAIN_SYSTEMS_TASKS:
        full_src, extracted = stitch_standalone_rust(f"```rust\n{task.reference_solution}\n```", task.test_harness)
        items.append(
            {
                "task_id": task.task_id,
                "full_source": full_src,
                "extracted_code": extracted,
                "use_clippy": True,
                "total_tokens": 220,
                "length_penalty": False,
            }
        )
    results = verify_batch_parallel(items, max_workers=4)
    failures = [
        (r.task_id, r.failure_mode, r.warning_count, r.error_codes, r.compiler_feedback, r.runtime_stderr)
        for r in results
        if not (r.compiled and r.passed_tests and r.clippy_clean and r.anti_cheat_clean)
    ]
    assert not failures, f"Disjoint train systems task failures: {failures}"


@pytest.mark.skipif(not HAS_RUSTC, reason="rustc not installed")
def test_rustevo2_verifier_and_sentinel_filtering():
    from motif_rust.rustevo2 import RustEvo2Task, verify_rustevo2_candidate

    task = RustEvo2Task(
        task_idx=1,
        query="Check whether a CStr is empty.",
        function_signature="fn is_c_string_empty(c_str: &std::ffi::CStr) -> bool",
        reference_code="fn is_c_string_empty(c_str: &std::ffi::CStr) -> bool { c_str.is_empty() }",
        test_program=(
            "#[cfg(test)]\nmod tests {\n"
            "    use std::ffi::CString;\n"
            "    use super::is_c_string_empty;\n"
            "    #[test]\n"
            "    fn test_basic() {\n"
            "        assert!(is_c_string_empty(CString::new(\"\").unwrap().as_c_str()));\n"
            "        assert!(!is_c_string_empty(CString::new(\"hi\").unwrap().as_c_str()));\n"
            "    }\n"
            "}\n"
        ),
    )
    ok = verify_rustevo2_candidate(
        task,
        "```rust\nfn is_c_string_empty(c_str: &std::ffi::CStr) -> bool { c_str.is_empty() }\nfn main() {}\n```",
    )
    assert ok.compiled and ok.passed_tests and ok.failure_mode == "passed"

    bad = verify_rustevo2_candidate(
        task,
        "```rust\nfn is_c_string_empty(_c_str: &std::ffi::CStr) -> bool { false }\n```",
    )
    assert bad.compiled and not bad.passed_tests and bad.failure_mode == "test_fail"
