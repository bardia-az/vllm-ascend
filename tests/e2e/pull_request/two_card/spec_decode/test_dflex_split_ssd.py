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


def _greedy_rows(outputs, length):
    rows = []
    for output in outputs:
        completion = output.outputs[0]
        tokens = list(completion.token_ids)
        assert len(tokens) == length
        assert completion.logprobs is not None
        scores = [{k: v.logprob for k, v in step.items()} for step in completion.logprobs]
        for token, step in zip(tokens, scores, strict=True):
            assert step[token] == max(step.values()), (token, step)
        rows.append((tokens, scores))
    return rows


def _check_target_path(model, prompt_ids, reference, draft, prompt_index):
    """Require a target argmax at every step, following the draft path after exact ties."""
    tokens, scores = reference
    proposed, draft_scores = draft
    start = 0
    while tokens != proposed[start:]:
        j = next(j for j, token in enumerate(tokens) if token != proposed[start + j])
        i = start + j
        print(
            f"DFlex divergence prompt={prompt_index} token={i + 1} "
            f"target={tokens[j]} scores={scores[j]} "
            f"ssd={proposed[i]} scores={draft_scores[i]}"
        )
        # A BF16 target tie can be broken differently in block verification.
        # No tolerance for nonzero gaps. Check the entire remaining path too.
        assert scores[j].get(proposed[i]) == scores[j][tokens[j]]
        start = i + 1
        if start == len(proposed):
            break
        remaining = len(proposed) - start
        params = SamplingParams(temperature=0, max_tokens=remaining, ignore_eos=True, logprobs=5)
        continuation = model.generate(
            [{"prompt_token_ids": [*prompt_ids, *proposed[:start]]}], params, use_tqdm=False
        )
        ((tokens, scores),) = _greedy_rows(continuation, remaining)
        print(f"DFlex target replay prompt={prompt_index} start={start} tokens={tokens}")


def _target_cache_layout(worker):
    """Inspect the actual V2 bindings used for verification, excluding the draft layers."""
    runner = worker.model_runner
    layers = runner.compilation_config.static_forward_context
    draft_names = runner.speculator.draft_attn_layer_names
    return {
        name: tuple(t.is_contiguous() for t in layers[name].kv_cache)
        for group in runner.kv_cache_config.kv_cache_groups
        for name in group.layer_names
        if name not in draft_names
    }


def test_ar_fusion_process_graphs_match_eager_and_target(monkeypatch):
    """Gate a joint checkpoint on two visible NPUs, including full-width replay."""
    import json
    from pathlib import Path

    target = os.environ.get("DFLEX_TEST_TARGET")
    draft = os.environ.get("DFLEX_TEST_DRAFT")
    if not target or not draft:
        pytest.skip("Set DFLEX_TEST_TARGET and DFLEX_TEST_DRAFT to local checkpoints")
    mode = json.loads((Path(draft) / "config.json").read_text()).get("dflex_prefix_mode")
    if mode not in ("ar_fusion", "ar_fusion_shared"):
        pytest.skip("Requires a joint AR fusion checkpoint")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = ["The first fifty prime numbers are", "List the positive integers from 1 to 100."]
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, logprobs=5)
    eager = None
    for enabled, graphs in ((True, False), (True, True), (False, False)):
        policy = dict(
            mode="ssd", draft_process=True, draft_device_index=1,
            num_rejection_points=2, num_correction_candidates=3,
            rank_full_block=True, skip_original_correction=False, log_rounds=True,
        )
        spec = dict(
            method="dflex", model=draft, num_speculative_tokens=15,
            enforce_eager=not graphs, dflex_tree=policy,
        )
        model = LLM(
            model=target, dtype="bfloat16", tensor_parallel_size=1,
            enforce_eager=not graphs, async_scheduling=False, max_model_len=512,
            max_num_batched_tokens=512, max_num_seqs=1, kv_cache_memory_bytes=2 * 1024**3,
            gpu_memory_utilization=0.55,
            enable_prefix_caching=False, disable_log_stats=False, generation_config="vllm",
            compilation_config=dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[16])
            if graphs else {},
            additional_config={"enable_cpu_binding": False},
            speculative_config=spec if enabled else None,
        )
        try:
            completions = model.generate(prompts, params, use_tqdm=False)
            rows = _greedy_rows(completions, params.max_tokens)
            tokens = [row[0] for row in rows]
            assert len(tokens) == len(prompts)
            counters = {
                m.name: m.value for m in model.get_metrics()
                if m.name in ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_accepted_tokens")
            }
            print(f"DFlex parity mode={mode} enabled={enabled} graphs={graphs} counters={counters} tokens={tokens}")
            if enabled:
                (layout,) = model.collective_rpc(_target_cache_layout)
                assert layout and all(pair == (True, True) for pair in layout.values()), layout
                assert counters.get("vllm:spec_decode_num_drafts", 0) > 0
                if graphs:
                    assert eager is not None
                    assert tokens == [row[0] for row in eager]
                else:
                    eager = rows
            else:
                assert eager is not None
                for i, (out, ref, draft_row) in enumerate(zip(completions, rows, eager, strict=True)):
                    _check_target_path(model, out.prompt_token_ids, ref, draft_row, i)
        finally:
            model.llm_engine.engine_core.shutdown()
            del model
            cleanup_dist_env_and_memory()
