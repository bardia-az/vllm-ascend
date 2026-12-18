# SPDX-License-Identifier: Apache-2.0
"""Exercise the same-device draft process through vLLM's serving entry point."""

import os
import time

import pytest
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory


def draft_status(wrapper):
    runner = wrapper.model_runner
    spec = runner.speculator
    return spec.process.process.pid, spec.draft_graphs, runner.cudagraph_manager.captured_token_counts()


def test_dflex_process_matches_colocated_and_retires_child(monkeypatch):
    target = os.environ.get("DFLEX_TEST_TARGET")
    draft = os.environ.get("DFLEX_TEST_DRAFT")
    if not target or not draft:
        pytest.skip("Set DFLEX_TEST_TARGET and DFLEX_TEST_DRAFT to local model paths")

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = ["The first fifty prime numbers are", "List the positive integers from 1 to 100."]
    params = SamplingParams(temperature=0, max_tokens=48, ignore_eos=True)
    outputs = []
    for separate, graphs in ((False, False), (True, False), (True, True)):
        policy = dict(mode="ssd", draft_process=separate, num_rejection_points=2, num_correction_candidates=3)
        capture = dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[16])
        model = LLM(
            model=target,
            dtype="bfloat16",
            tensor_parallel_size=1,
            enforce_eager=not graphs,
            compilation_config=capture if graphs else {},
            async_scheduling=False,
            max_model_len=512,
            max_num_batched_tokens=512,
            max_num_seqs=1,
            gpu_memory_utilization=0.30,
            kv_cache_memory_bytes=2 * 1024**3,
            enable_prefix_caching=False,
            disable_log_stats=False,
            generation_config="vllm",
            additional_config={"enable_cpu_binding": False},
            speculative_config=dict(
                method="dflex", model=draft, num_speculative_tokens=15, enforce_eager=not graphs, dflex_tree=policy
            ),
        )
        try:
            if separate:
                ((pid, draft_graphs, sizes),) = model.collective_rpc(draft_status)
                assert draft_graphs == graphs
                if graphs:
                    assert 16 in sizes
                os.kill(pid, 0)
            completions = model.generate(prompts, params, use_tqdm=False)
            tokens = [out.outputs[0].token_ids for out in completions]
            assert all(len(row) == params.max_tokens for row in tokens)
            assert sum(m.value for m in model.get_metrics() if m.name == "vllm:spec_decode_num_drafts") > 0
            outputs.append(tokens)
        finally:
            model.llm_engine.engine_core.shutdown()
            del model
            cleanup_dist_env_and_memory()
        if separate:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                pytest.fail(f"DFlex draft process {pid} still exists after engine shutdown")
    assert outputs[0] == outputs[1] == outputs[2]
