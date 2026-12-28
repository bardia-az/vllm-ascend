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


def _repair_activity(worker):
    spec = worker.model_runner.speculator
    return dict(spec.repair_stats), {n: g.replays for n, g in spec.repair_graphs.items()}


@pytest.mark.parametrize("nodes,k,stops", [(11, 3, ()), (15, 4, ()), (19, 3, ()), (15, 4, (2, 3))])
def test_repair_device_frontier(nodes, k, stops):
    """Check each prefix and its physical attention mask, including a padded future."""
    import torch
    from vllm.v1.spec_decode.dflex_repair import pack, parallel_tree, unpack_tree

    from vllm_ascend.ops.triton.dflex_frontier import build_frontier
    from vllm_ascend.worker.v2.spec_decode.dflash.repair_draft import pack_chains, pack_inputs

    width, history = 15, 32
    rows = 2 * (nodes + 1)
    rng = torch.Generator(device="cpu").manual_seed(149)
    for count in (1, 2):
        anchors, prefixes = [71, 86][:count], [[0, 4, 7], [0, 6]][:count]
        layout = pack_chains(anchors, prefixes, nodes + 1, rows, history, 98)
        data = pack_inputs(layout, 53).to("npu:0")
        probs = torch.rand(2 * width, k, generator=rng).softmax(-1).sort(descending=True).values
        ids = torch.arange(2 * width * k).view(-1, k) + 100
        if stops:
            ids[::2, :2] = torch.tensor(stops)
            ids[1::2, 1:3] = torch.tensor(stops)
        candidates = torch.cat((probs, ids.float()), dim=1)
        build_frontier(candidates.to(data.device), data, count, history, nodes, 0, width, stops)
        meta = data.cpu()[8 : 8 * (1 + 3 * rows)].view(torch.long).view(3, rows)
        trees = []
        for i, anchor in enumerate(anchors):
            start = i * (nodes + 1)
            tokens, _, parents = meta[:, start : start + nodes + 1].tolist()
            tree = unpack_tree(tokens, [-1] + [p - start for p in parents[1:]], nodes, 512)
            trees.append(tree)
            marginal = candidates[i * width : (i + 1) * width].tolist()
            reference = parallel_tree(anchor, marginal, nodes, stops)

            def paths(t):
                return {tuple(t.tokens[j] for j in t.path(row)) for row in range(nodes + 1)}

            assert paths(tree) == paths(reference)
        expected = pack_inputs(pack(trees, rows, history, prefixes), 53)
        assert torch.equal(data.cpu(), expected)


def test_repair_device_path_matches_tree_walk():
    """All path lengths, including sibling skips and coincidental bonus matches."""
    import random

    import torch
    from vllm.v1.spec_decode.dflex_tree import TokenTree

    from vllm_ascend.ops.triton.dflex_tree_commit import select_path

    rng = random.Random(42)
    device = torch.device("npu:0")
    for rows in (16, 24, 32, 48, 64):
        for chain in (False, True):
            tree = TokenTree(0)
            for i in range(1, rows):
                tree.append(i - 1 if chain else rng.randrange(i), i)
            visible = torch.zeros((rows, rows), dtype=torch.bool)
            for i in range(rows):
                visible[i, tree.path(i)] = True
            mask = visible.to(device)
            ids = torch.tensor(tree.tokens, device=device, dtype=torch.int32)
            positions = torch.tensor(tree.depths, device=device) + 125
            parents = torch.tensor([0, *tree.parents[1:]], device=device)
            for end in range(rows):
                winners = [rng.randrange(rows + 3) for _ in range(rows)]
                path = tree.path(end)
                for child in path[1:]:
                    winners[tree.parents[child]] = tree.tokens[child]
                count = len(path)
                winners[end] = count if count not in tree.children[end] else rows + 1
                assert tree.accept(winners, rows) == path
                src, picked, pos = select_path(torch.tensor(winners, device=device), parents, mask, ids, positions, 128)
                assert src.tolist() == path + list(range(count, rows))
                assert picked[:count].tolist() == path
                assert pos[:count].tolist() == list(range(125, 125 + count))
                if count < rows:
                    assert picked[count].item() != winners[end]


def test_sliding_repair_mask_matches_full_rebuild():
    import torch

    from vllm_ascend.worker.v2.spec_decode.dflash.tree_attention import PagedTreeMask

    for rows, history in ((2, 0), (31, 0), (32, 0), (45, 32), (48, 32), (60, 80)):
        mask = PagedTreeMask(rows, 32768, "npu", history, page_replay=True, fused=True)
        mask.page_size = 128
        for ctx in (1, 2, 103, 127, 128, 130, 251, 1690, 1650, 1989, 64, 14, 32768 - mask.columns):
            visible = torch.rand(rows, mask.columns) > 0.5
            step = visible.to("npu")
            mask.stage(ctx, step)
            reference = torch.zeros(mask.mask.shape, dtype=torch.bool)
            reference[0, 0, :, ctx : ctx + mask.columns] = ~visible
            reference[0, 0, :, ctx + mask.columns : mask.graph_context(ctx) + mask.columns] = True
            assert torch.equal(mask.mask.cpu(), reference), (rows, history, ctx)


def test_activate_repair_matches_physical_slots():
    """Use a nonmonotonic page table and exercise both full and deferred input."""
    from types import SimpleNamespace

    import torch

    from vllm_ascend.ops.triton.v2.spec_decode.activate_ssd import activate_repair

    device = torch.device("npu:0")
    for page, size in ((128, 256), (64, 9)):
        blocks = [23, 17, 35, 6, 21, 10, 8, 39]
        table = torch.full((1, size), -7, dtype=torch.int32, device=device)
        table[0, :len(blocks)] = torch.tensor(blocks, device=device)
        tables = SimpleNamespace(
            kernel_block_sizes=[page], block_tables=[SimpleNamespace(gpu=table)],
            input_block_tables=[torch.full_like(table, -3)],
            slot_mappings=torch.full((1, 256), -1, dtype=torch.int32, device=device),
        )
        buffers = SimpleNamespace(
            input_ids=torch.zeros(256, device=device, dtype=torch.int32),
            positions=torch.zeros(256, device=device, dtype=torch.int64),
            query_start_loc=torch.empty(3, device=device, dtype=torch.int32),
            seq_lens=torch.empty(1, device=device, dtype=torch.int32),
        )
        for width in (2, 7, 16, 31, 32, 48, 64, 128):
            for position in (page - 1, page, 2 * page + 1):
                for n, dtype in ((1, torch.int32), (width, torch.int32), (width, torch.int64)):
                    ids = torch.arange(101, 101 + n, device=device, dtype=dtype)
                    activate_repair(ids, buffers, tables, position, width, len(blocks))
                    physical = list(range(position, position + width))
                    expected = [page * blocks[i // page] + i % page for i in physical]
                    assert tables.slot_mappings[0, :width].tolist() == expected
                    assert tables.input_block_tables[0][0].tolist() == blocks + [0] * (size - len(blocks))
                    assert buffers.input_ids[:width].tolist() == ids.tolist() + [0] * (width - n)
                    assert buffers.positions[:width].tolist() == physical
                    assert buffers.query_start_loc.tolist() == [0, width, width]
                    assert buffers.seq_lens.tolist() == [position + width]
                for anchor in (0, 17, 151935):
                    activate_repair(None, buffers, tables, position, width, len(blocks), anchor=anchor)
                    assert buffers.input_ids[:width].tolist() == [anchor] + [0] * (width - 1)
                    assert tables.slot_mappings[0, :width].tolist() == expected
                    assert buffers.positions[:width].tolist() == physical


@pytest.mark.parametrize("serving_mode", ["ssd", "repair", "repair_replay", "adaptive"])
def test_ar_fusion_process_graphs_match_eager_and_target(monkeypatch, serving_mode):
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
    adaptive = serving_mode == "adaptive"
    if adaptive:
        serving_mode = "repair"
    replay = serving_mode == "repair_replay"
    if replay:
        vocab = os.environ.get("DFLEX_TEST_DRAFT_VOCAB")
        if not vocab:
            pytest.skip("Set DFLEX_TEST_DRAFT_VOCAB to the frequency-ordered draft token IDs")
        serving_mode = "repair"
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = ["The first fifty prime numbers are", "List the positive integers from 1 to 100."]
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, logprobs=5)
    eager = None
    for enabled, graphs in ((True, False), (True, True), (False, False)):
        policy = dict(
            mode=serving_mode, draft_process=True, draft_device_index=1,
            num_rejection_points=2, num_correction_candidates=3,
            rank_full_block=True, skip_original_correction=False, log_rounds=True,
        )
        if serving_mode == "repair":
            policy.update(repair=dict(early_score=True), max_verify_nodes=31)
            if adaptive:
                policy["repair"].update(
                    futures=2, branches=3, repairs=4, tail=8, tail_topk=4, fresh_topk=4, tips=2,
                    spine_topk=4, rescore_nodes=15, allocation="joint", device_frontier=True,
                    overlap_features=True, overlap_commit=True, graph_context=True, overlap_lookup=True,
                    fused_inputs=True, reuse_request_state=True, page_replay=True, graph_sampler=True,
                )
            if replay:
                policy["repair"].update(
                    futures=3, branches=3, repairs=6, tail=10, tail_topk=3, fresh_topk=4, tips=2,
                    draft_vocab_path=vocab, draft_vocab_limit=49152, overlap_features=True,
                    overlap_commit=True, graph_context=True, fused_inputs=True, reuse_request_state=True,
                    page_replay=True, graph_sampler=True,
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
            compilation_config=dict(
                cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[32 if serving_mode == "repair" else 16]
            )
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
                if serving_mode == "repair":
                    ((activity, replays),) = model.collective_rpc(_repair_activity)
                    print(f"DFlex repair activity={activity} replays={replays}")
                    assert activity.get("hits", 0) > 0
                    assert activity.get("branching_trees", 0) > 0
                    if graphs:
                        assert replays.get(32, 0) > 0
                        assert sum(replays.values()) == activity["verifications"]
                        if replay or adaptive:
                            # Logprob requests take the standard sampler.
                            assert activity.get("sample_replay", 0) == 0
                            assert activity.get("fused_inputs", 0) > 0
                            assert activity.get("reused_proposals", 0) + activity.get("queued_lookups", 0) > 0
                            assert activity.get("overlapped_commits", 0) > 0
                            graph_only = {
                                "prepared", "page_replays", "fused_inputs", "reused_request_state",
                                "reused_proposals", "device_paths", "sample_replay",
                            }
                            # Adaptive graph rows are in expansion order.
                            # The eager implementation packs its greedy path
                            # first, so only the verified outputs must agree.
                            if adaptive:
                                assert activity.get("wide_meta", 0) > 0
                                assert activity.get("scalar_anchor", 0) > 0
                            if replay:
                                for key in (activity.keys() | eager_activity.keys()) - graph_only:
                                    assert activity.get(key, 0) == eager_activity.get(key, 0), key
                            greedy = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)
                            plain = model.generate(prompts, greedy, use_tqdm=False)
                            assert [list(out.outputs[0].token_ids) for out in plain] == tokens
                            ((after, _),) = model.collective_rpc(_repair_activity)
                            assert after.get("sample_replay", 0) > 0
                            print(f"DFlex sampler replays={after['sample_replay']}")
                        else:
                            assert replays.get(16, 0) > 0
                            assert activity == eager_activity
                    else:
                        eager_activity = activity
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
