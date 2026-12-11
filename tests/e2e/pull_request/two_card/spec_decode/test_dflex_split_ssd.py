# SPDX-License-Identifier: Apache-2.0
"""Serving parity gate for a local causal, anchor-first DFlex checkpoint."""

import os

import pytest
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import cleanup_dist_env_and_memory


def test_dflex_ssd_split_matches_colocated(monkeypatch):
    target = os.environ.get("DFLEX_TEST_TARGET")
    draft = os.environ.get("DFLEX_TEST_DRAFT")
    if not target or not draft:
        pytest.skip("Set DFLEX_TEST_TARGET and DFLEX_TEST_DRAFT to the local Qwen3-4B and DFlex checkpoints")

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    policy = {"mode": "ssd", "num_rejection_points": 2, "num_correction_candidates": 3}
    spec = {"method": "dflex", "model": draft, "num_speculative_tokens": 15, "enforce_eager": True}
    prompts = ["The first fifty prime numbers are", "List the positive integers from 1 to 100."]
    params = SamplingParams(temperature=0, max_tokens=48, ignore_eos=True)
    runs = []
    for placement in ({}, {"draft_device_index": 1}):
        model = LLM(
            model=target,
            dtype="bfloat16",
            enforce_eager=True,
            tensor_parallel_size=1,
            max_model_len=512,
            max_num_batched_tokens=512,
            max_num_seqs=2,
            gpu_memory_utilization=0.55,
            enable_prefix_caching=False,
            async_scheduling=False,
            disable_log_stats=False,
            generation_config="vllm",
            speculative_config={**spec, "dflex_tree": {**policy, **placement}},
        )
        try:
            completions = model.generate(prompts, params, use_tqdm=False)
            drafts = sum(
                metric.value
                for metric in model.get_metrics()
                if metric.name == "vllm:spec_decode_num_drafts"
            )
            tokens = [output.outputs[0].token_ids for output in completions]
            assert drafts > 0
            assert [len(row) for row in tokens] == [params.max_tokens] * len(prompts)
            print(f"draft_device_index={placement.get('draft_device_index', 0)} drafts={drafts} tokens={tokens}")
            runs.append(tokens)
        finally:
            model.llm_engine.engine_core.shutdown()
            del model
            cleanup_dist_env_and_memory()
    assert runs[1] == runs[0]
