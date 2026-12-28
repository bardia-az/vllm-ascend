# SPDX-License-Identifier: Apache-2.0
"""Split SSD verification setup with CPU tensors and noncontiguous synthetic KV pages."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_speculator import (
    DraftStep,
    ProcessCandidates,
    ProcessDFlexSSDSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.dflash.ssd_speculator import Chain
from vllm_ascend.worker.v2.spec_decode.dflash.ssd_verification import PreparedBatch, SSDVerificationInputs


@pytest.fixture
def setup_inputs(monkeypatch):
    buffers = AscendInputBuffers(1, 64, torch.device("cpu"))
    main, side = Mock(), Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(torch.npu, "stream", lambda s: nullcontext())
    monkeypatch.setattr(torch.npu, "Event", Mock)
    empty_like = torch.empty_like
    monkeypatch.setattr(torch, "empty_like", lambda t, **kw: empty_like(t, device="cpu"))
    tables = SimpleNamespace(
        num_kv_cache_groups=1,
        num_blocks=SimpleNamespace(np=np.array([[3]])),
        kernel_block_sizes=[16],
        blocks_per_kv_block=[1],
        slot_mappings=torch.full((1, 64), -1, dtype=torch.int32),
    )

    def compute(idx, bounds, positions, span, out):
        assert idx.tolist() == [0] and bounds.tolist() == [0, span]
        assert out.data_ptr() != tables.slot_mappings.data_ptr()
        pages = torch.tensor([7, 2, 9])[: tables.num_blocks.np[0, 0]]
        out[0, :span] = pages[positions // 16] * 16 + positions % 16

    tables.compute_slot_mappings = Mock(side_effect=compute)
    inputs = SSDVerificationInputs(buffers, tables, 15, 6, 64, side)
    previous = SimpleNamespace(
        req_ids=["r"],
        has_prefill=False,
        has_structured_output_reqs=False,
        num_computed_tokens_np=np.array([14]),
        num_draft_tokens=15,
        idx_mapping=torch.tensor([0]),
        idx_mapping_np=np.array([0]),
        prefill_len_np=np.array([10]),
        num_computed_prefill_tokens_np=np.array([10]),
        is_prefilling_np=np.array([False]),
        attn_state=object(),
    )
    return inputs, previous, main


def schedule(hit):
    q = len(hit.tokens) + 1
    cached = SimpleNamespace(
        req_ids=["r"], num_computed_tokens=[hit.position], new_block_ids=[None], resumed_req_ids=set()
    )
    output = SimpleNamespace(
        scheduled_cached_reqs=cached,
        has_structured_output_requests=False,
        block_table_updates=None,
        new_block_ids_to_zero=None,
        kv_cache_block_copies=None,
        scheduled_spec_decode_tokens={"r": hit.tokens},
    )
    state = SimpleNamespace(has_prefill=False, req_ids=["r"], idx_mapping_np=np.array([0]), num_tokens=q)
    desc = SimpleNamespace(cg_mode=CUDAGraphMode.FULL, num_reqs=1, num_tokens=q, uniform_token_count=q)
    return output, state, desc


@pytest.mark.parametrize("width", range(1, 16))
def test_select_exact_width_across_pages_and_bonus(setup_inputs, width):
    inputs, previous, main = setup_inputs
    buffers = inputs.buffers
    tokens = list(range(20, 20 + width))
    for accepted in range(16):
        position = 15 + accepted
        hit = Chain(8, position, tokens)
        original = buffers.input_ids.clone()
        inputs.stage(previous, [[0, 2], {f"{accepted}:7": [[3] * width], f"{accepted}:8": [tokens]}])
        main.wait_stream.assert_called_with(inputs.side)
        assert inputs.candidates[position, 7].batch is inputs.candidates[position, 8].batch
        assert inputs.select("r", hit).tolist() == [tokens + [0] * (15 - width)]
        assert torch.equal(original, buffers.input_ids)
        batch = inputs.consume(*schedule(hit))
        assert isinstance(batch, PreparedBatch)
        assert batch.input_ids.data_ptr() == buffers.input_ids.data_ptr()
        assert batch.input_ids.tolist() == [8, *tokens]
        assert batch.positions.tolist() == list(range(position, position + width + 1))
        assert batch.seq_lens.tolist() == batch.seq_lens_np.tolist() == [position + width + 1]
        assert batch.seq_lens_cpu_upper_bound.tolist() == batch.seq_lens.tolist()
        assert batch.query_start_loc.tolist() == batch.cu_num_logits.tolist() == [0, width + 1]
        assert batch.expanded_local_pos.tolist() == batch.logits_indices.tolist() == list(range(width + 1))
        assert batch.expanded_idx_mapping.tolist() == [0] * (width + 1)
        expected = [[7, 2, 9][i // 16] * 16 + i % 16 for i in batch.positions.tolist()]
        assert inputs.tables.slot_mappings[0, : width + 1].tolist() == expected
        assert inputs.consume(*schedule(hit)) is None


@pytest.mark.parametrize(
    "case", ["position", "req", "tokens", "trim", "blocks", "remap", "prefill", "eager", "discard"]
)
def test_invalidated_plan_leaves_graph_buffers_untouched(setup_inputs, case):
    inputs, previous, _ = setup_inputs
    hit = Chain(8, 18, [3, 4])
    inputs.stage(previous, [[3], {"3:8": [hit.tokens]}])
    assert inputs.select("r", hit) is not None
    output, state, desc = schedule(hit)
    if case == "position":
        output.scheduled_cached_reqs.num_computed_tokens = [19]
    elif case == "req":
        state.req_ids = ["new"]
    elif case == "tokens":
        hit.tokens[1] = 5
    elif case == "trim":
        state.num_tokens -= 1
    elif case == "blocks":
        output.scheduled_cached_reqs.new_block_ids = [([8],)]
    elif case == "remap":
        output.block_table_updates = {"r": ([1],)}
    elif case == "prefill":
        state.has_prefill = True
    elif case == "eager":
        desc.cg_mode = CUDAGraphMode.NONE
    else:
        inputs.clear()
    assert inputs.consume(output, state, desc) is None
    assert not inputs.buffers.input_ids.any() and not inputs.buffers.positions.any()
    assert (inputs.tables.slot_mappings == -1).all()


def test_unmapped_pages_late_score_and_busy_pinned_buffer(setup_inputs):
    inputs, previous, _ = setup_inputs
    inputs.tables.num_blocks.np[0, 0] = 2
    reply = [[0, 15], {"0:7": [[1]], "15:9": [[2, 3, 4]]}]
    inputs.stage(previous, reply)
    assert list(inputs.candidates) == [(15, 7)]
    assert inputs.select("r", Chain(9, 30, [2, 3, 4])) is None
    inputs.uploaded.query.return_value = False
    inputs.stage(previous, reply)
    assert not inputs.candidates
    inputs.stage(previous, None)
    inputs.tables.compute_slot_mappings.assert_called_once()


@pytest.mark.parametrize("factor", [1, 2])
def test_append_after_mapped_query_preserves_slots(setup_inputs, factor):
    inputs, previous, _ = setup_inputs
    inputs.tables.blocks_per_kv_block = [factor]
    hit = Chain(8, 18, [3, 4])
    inputs.stage(previous, [[3], {"3:8": [hit.tokens]}])
    inputs.select("r", hit)
    output, state, desc = schedule(hit)
    output.scheduled_cached_reqs.new_block_ids = [([12],)]
    inputs.tables.num_blocks.np[0, 0] += factor
    assert inputs.consume(output, state, desc).input_ids.tolist() == [8, 3, 4]
    assert inputs.tables.slot_mappings[0, :3].tolist() == [34, 35, 36]


@pytest.mark.parametrize("reason", ["resume", "copy", "zero", "remap", "group_count", "shrink"])
def test_append_does_not_override_invalidations(setup_inputs, reason):
    inputs, previous, _ = setup_inputs
    hit = Chain(8, 18, [3, 4])
    inputs.stage(previous, [[3], {"3:8": [hit.tokens]}])
    inputs.select("r", hit)
    output, state, desc = schedule(hit)
    output.scheduled_cached_reqs.new_block_ids = [([12],)]
    inputs.tables.num_blocks.np[0, 0] += 1
    if reason == "resume":
        output.scheduled_cached_reqs.resumed_req_ids.add("r")
    elif reason == "copy":
        output.kv_cache_block_copies = [(7, 12)]
    elif reason == "zero":
        output.new_block_ids_to_zero = [12]
    elif reason == "remap":
        output.block_table_updates = {"r": ([13],)}
    elif reason == "group_count":
        output.scheduled_cached_reqs.new_block_ids = [([12], [])]
    else:
        inputs.tables.num_blocks.np[0, 0] = 2
    assert inputs.consume(output, state, desc) is None
    assert (inputs.tables.slot_mappings == -1).all()


def test_fused_activation_only_after_schedule_validation(setup_inputs, monkeypatch):
    inputs, previous, _ = setup_inputs
    activate = Mock()
    monkeypatch.setattr("vllm_ascend.worker.v2.spec_decode.dflash.ssd_verification.activate_ssd", activate)
    inputs.fused = True
    hit = Chain(8, 18, [3, 4])
    for valid in (False, True):
        inputs.stage(previous, [[3], {"3:7": [[1]], "3:8": [hit.tokens]}])
        inputs.select("r", hit)
        output, state, desc = schedule(hit)
        if not valid:
            output.scheduled_cached_reqs.num_computed_tokens[0] += 1
            assert inputs.consume(output, state, desc) is None
            activate.assert_not_called()
        else:
            assert inputs.consume(output, state, desc).seq_lens_np.tolist() == [21]
            activate.assert_called_once_with(
                inputs.ids, inputs.slots, inputs.buffers, inputs.tables.slot_mappings, 1, 3, 18, 3
            )


def test_retry_only_the_winner_once_without_waiting(setup_inputs):
    inputs, previous, _ = setup_inputs
    hit = Chain(8, 18, [3, 4])
    inputs.stage(previous, None)
    assert inputs.select("r", hit) is not None
    assert inputs.consume(*schedule(hit)).input_ids.tolist() == [8, 3, 4]
    inputs.uploaded.query.return_value = False
    inputs.stage(previous, None)
    assert inputs.select("r", hit) is None
    inputs.uploaded.synchronize.assert_not_called()
    inputs.uploaded.query.return_value = True
    assert inputs.select("r", hit) is None
    inputs.stage(previous, None)
    assert inputs.select("r", None) is None
    inputs.stage(previous, None)
    assert inputs.select("another", hit) is None
    inputs.tables.compute_slot_mappings.assert_called_once()


def test_unannounced_table_change_invalidates_staged_inputs(setup_inputs):
    inputs, previous, _ = setup_inputs
    hit = Chain(8, 18, [3, 4])
    inputs.stage(previous, [[3], {"3:8": [hit.tokens]}])
    inputs.select("r", hit)
    inputs.tables.num_blocks.np[0, 0] -= 1
    assert inputs.consume(*schedule(hit)) is None
    assert (inputs.tables.slot_mappings == -1).all()


@pytest.mark.parametrize("retry", [False, True])
def test_scoring_uses_winning_odds_once_before_attention(setup_inputs, retry):
    inputs, previous, main = setup_inputs
    hit = Chain(8, 18, [3, 4], [0.25, -0.5])
    matches = {"3:7": [[4, 3], 1, "hit", 3, None], "3:8": [hit.tokens, 1, "hit", 3, hit.log_odds]}
    inputs.stage(previous, None if retry else [[3], matches])
    spec = object.__new__(ProcessDFlexSSDSpeculator)
    spec.verification_inputs = inputs
    spec.process, spec.executor, spec.side = Mock(), Mock(), inputs.side
    spec._deferred_step = spec.pending_update = spec.trace = spec.handoff_profile = None
    spec.policy = SimpleNamespace(profile_ssd_rounds=False)
    spec.pending, spec.inflight, spec.deadlines = {}, {}, {}
    spec.finish_step(DraftStep("r", hit))
    spec.process.request.assert_not_called()
    batch = inputs.consume(*schedule(hit))
    assert json.loads(batch.ssd_score.encoded) == ["r", vars(hit)]
    spec.prepare_staged_verification(batch)
    spec.process.request.assert_called_once_with("score", batch.ssd_score)
    spec.side.wait_stream.assert_called_once_with(main)
    assert spec.inflight["r"][0] == hit and not spec.pending
    spec.prepare_staged_verification(batch)
    spec.prepare_tree_verification(batch, {})
    spec.process.request.assert_called_once()
    spec.process.prefetch.assert_called_once_with(spec.process.request.return_value, spec.executor)


def test_changed_odds_use_current_chain_and_preserve_normal_dispatch(setup_inputs):
    inputs, previous, _ = setup_inputs
    hit = Chain(8, 18, [3, 4], [0.25, -0.5])
    inputs.stage(previous, [[3], {"3:8": [hit.tokens, 1, "hit", 3, hit.log_odds]}])
    inputs.select("r", hit)
    batch = inputs.consume(*schedule(hit))
    hit.log_odds[0] = 0.75
    spec = object.__new__(ProcessDFlexSSDSpeculator)
    spec.process, spec.executor = Mock(), Mock()
    spec._deferred_step = spec.pending_update = spec.trace = spec.handoff_profile = None
    spec.policy = SimpleNamespace(profile_ssd_rounds=False)
    spec.pending, spec.inflight, spec.deadlines = {"r": hit}, {}, {}
    spec.prepare_staged_verification(batch)
    spec.process.request.assert_not_called()
    spec.prepare_tree_verification(batch, {})
    spec.process.request.assert_called_once_with("score", ["r", vars(hit)])


@pytest.mark.parametrize("width", [1, 12, 15])
def test_attention_uses_verified_lengths_and_current_tables(setup_inputs, monkeypatch, width):
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
    from vllm_ascend.worker.v2.model_states import default

    inputs, previous, _ = setup_inputs
    builder = object.__new__(AscendAttentionMetadataBuilder)
    builder.kv_cache_spec = object.__new__(FullAttentionSpec)
    builder.pcp_enabled = False
    builder.decode_threshold = 16
    builder.speculative_config = SimpleNamespace(parallel_drafting=True)
    builder.attn_mask_builder = Mock()
    builder.model_config = SimpleNamespace(runner_type="generate")
    group = SimpleNamespace(get_metadata_builder=lambda i: builder, layer_names=["a", "b"])
    inputs.attn_groups = [[group]]
    hit = Chain(8, 18, [3] * width)
    inputs.stage(previous, [[3], {"3:8": [hit.tokens]}])
    staged = inputs.candidates[18, 8].batch.ssd_attention
    md, layers = staged.metadata, staged.layers
    assert md.block_tables is None and md.slot_mapping is None
    inputs.select("r", hit)
    batch = inputs.consume(*schedule(hit))
    state = object.__new__(default.AscendModelState)
    state.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
    state.max_model_len = 64
    normal = Mock(return_value={})
    monkeypatch.setattr(default, "build_attn_metadata", normal)
    table = torch.tensor([[7, 2, 9, 12]])
    args = batch, CUDAGraphMode.FULL, (table,), inputs.tables.slot_mappings
    assert state.prepare_attn(*args, inputs.attn_groups, None) is layers
    normal.assert_not_called()
    q = width + 1
    assert layers["a"] is layers["b"] is md
    assert md.block_tables is table and md.slot_mapping.tolist() == inputs.tables.slot_mappings[0, :q].tolist()
    assert md.num_decodes == 1 and md.num_prefills == 0
    assert md.max_query_len == md.num_actual_tokens == md.num_decode_tokens == q
    assert md.seq_lens_list == md.seq_lens.tolist() == [18 + q]
    assert md.actual_seq_lengths_q == [q]
    assert md.query_start_loc.tolist() == md.query_start_loc_gpu.tolist() == [0, q]
    assert md.attn_mask is builder.attn_mask_builder.get_attention_mask.return_value
    assert state.prepare_attn(*args, [[object()]], None) == {}
    assert state.prepare_attn(*args, inputs.attn_groups, None, for_capture=True) == {}
    group.get_metadata_builder = lambda i: Mock()
    assert state.prepare_attn(*args, inputs.attn_groups, None) == {}
    assert normal.call_count == 3


def test_unrecognized_attention_builder_keeps_standard_metadata(setup_inputs):
    inputs, previous, _ = setup_inputs
    inputs.attn_groups = [[Mock()]]
    inputs.stage(previous, [[3], {"3:8": [[3, 4]]}])
    assert inputs.candidates[18, 8].batch.ssd_attention is None


def test_runner_reuses_slots_and_skips_length_wait_only_for_exact_hits(setup_inputs, monkeypatch):
    from vllm_ascend.worker.v2 import model_runner

    inputs, previous, _ = setup_inputs
    runner = Mock(pcp_manager=None, _ssd_inputs=inputs, block_tables=inputs.tables)
    inputs.tables.gather_block_tables = Mock(return_value=("table",))
    monkeypatch.setattr(model_runner, "update_cos_sin", Mock())
    hit = Chain(8, 18, [3, 4])
    output, state, desc = schedule(hit)
    reply = [[3], {"3:8": [hit.tokens]}]
    inputs.stage(previous, reply)
    inputs.select("r", hit)
    batch = model_runner.NPUModelRunner.prepare_inputs(runner, output, state, desc)
    tables, slots = model_runner.NPUModelRunner.prepare_attn(runner, batch)
    assert tables == ("table",) and slots.tolist() == [[34, 35, 36]]
    runner.speculator.prepare_staged_verification.assert_called_once_with(batch)
    model_runner.update_cos_sin.assert_called_once_with(batch.positions)
    runner._update_seq_lens_cpu.assert_not_called()
    inputs.tables.compute_slot_mappings.assert_called_once()

    inputs.stage(previous, reply)
    inputs.select("r", hit)
    output.scheduled_cached_reqs.new_block_ids = [([8],)]
    runner._update_seq_lens_cpu.side_effect = RuntimeError("normal length update")
    with pytest.raises(RuntimeError, match="normal length update"):
        model_runner.NPUModelRunner.prepare_inputs(runner, output, state, desc)
    runner._update_seq_lens_cpu.assert_called_once_with(output, ["r"])
    runner.speculator.prepare_staged_verification.assert_called_once()


@pytest.mark.parametrize("anchor", [9, 10])
def test_stage_before_output_wait_and_only_publish_the_verified_hit(setup_inputs, anchor):
    inputs, previous, _ = setup_inputs
    spec = object.__new__(ProcessDFlexSSDSpeculator)
    spec.verification_inputs = inputs
    spec.requests = {"r": (64, set())}
    spec.process = Mock()
    reply = [[2], {"2:7": [[1], 1, "hit", 2, None], "2:9": [[2, 3], 1, "hit", 2, None]}]
    spec.process.peek.return_value = spec.process.result.return_value = reply
    chain = Chain(1, 14, [4, 5] + [6] * 13)
    spec.inflight = {"r": (chain, ProcessCandidates(spec.process, 1))}
    spec.pending, spec.outcomes, spec.deadlines = {}, {}, {}
    spec.trace, spec.capacity, spec.num_speculative_steps = None, 15, 15
    spec.policy = SimpleNamespace(log_rounds=False, draft_process=True)
    spec._deferred_step = None
    spec._draft_placeholders = torch.full((1, 15), -1)
    previous.cu_num_logits_np = [0, 16]
    output = Mock()

    def finish_copy():
        assert len(inputs.candidates) == 2
        spec.process.result.assert_not_called()
        output.num_sampled_tokens_np = [3]
        output.sampled_token_ids = np.array([[4, 5, anchor]])

    output.copy_event.synchronize.side_effect = finish_copy
    spec.observe_ssd_output(previous, output)
    spec.process.result.assert_called_once_with(1, timeout=0)
    if anchor == 10:
        assert not spec.outcomes
        miss = DraftStep("r", fresh_seq=2, anchor=anchor, position=17, defer=True)
        assert spec.finish_step(miss) is spec._draft_placeholders
        assert spec._deferred_step is miss and not inputs.candidates and inputs.selected is None
        return
    hit = spec.outcomes.pop("r")
    assert hit == Chain(9, 17, [2, 3])
    assert spec.finish_step(DraftStep("r", hit)).tolist() == [[2, 3] + [0] * 13]
    assert spec.scheduled_trees.draft_token_ids == [[2, 3]]
    assert spec.pending["r"] is hit
    assert inputs.consume(*schedule(hit)).input_ids.tolist() == [9, 2, 3]


@pytest.mark.parametrize("q", [15, 16, 17, 24, 32])
def test_repair_staging_preserves_attention_query_classification(q):
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder
    from vllm_ascend.worker.v2.spec_decode.dflash.ssd_verification import PreparedBatch

    builder = object.__new__(AscendAttentionMetadataBuilder)
    builder.kv_cache_spec = object.__new__(FullAttentionSpec)
    builder.pcp_enabled = False
    builder.decode_threshold = 16
    builder.speculative_config = SimpleNamespace(parallel_drafting=True)
    builder.attn_mask_builder = Mock()
    builder.model_config = SimpleNamespace(runner_type="generate")
    group = SimpleNamespace(get_metadata_builder=lambda i: builder, layer_names=["a", "b"])
    batch = SimpleNamespace(
        num_tokens=q, seq_lens_cpu_upper_bound=torch.tensor([128 + q]), seq_lens=torch.tensor([128 + q]),
        cu_num_logits=torch.tensor([0, q]), query_start_loc=torch.tensor([0, q]), attn_state=None,
        ssd_attention=None,
    )
    PreparedBatch.stage_attention(batch, [[group]])
    if q > 16:
        assert batch.ssd_attention is None
    PreparedBatch.stage_attention(batch, [[group]], repair=True)
    md = batch.ssd_attention.metadata
    assert md.num_prefills == int(q > 16)
    assert md.num_decodes == int(q <= 16)
    assert md.num_decode_tokens == (q if q <= 16 else 0)
    assert md.num_actual_tokens == md.max_query_len == q
    assert md.actual_seq_lengths_q == [q]
    assert md.seq_lens_list == [128 + q]
    batch.ssd_attention = None
    builder.pcp_enabled = True
    PreparedBatch.stage_attention(batch, [[group]], repair=True)
    assert batch.ssd_attention is None
