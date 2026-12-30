# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the two-device DFlex repair boundary."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.config.speculative import DFlexTreeConfig
from vllm.v1.spec_decode.dflex_repair import (
    DeferredCorrection,
    DeferredTail,
    Exit,
    chain,
    pack,
)

from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_speculator import DraftStep, TreeProposal, use_draft_graphs
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_worker import DraftSession
from vllm_ascend.worker.v2.spec_decode.dflash.repair_draft import (
    RepairDraft,
    _spine_indices,
    draft_vocabulary,
    pack_chains,
    pack_inputs,
    score_table,
)
from vllm_ascend.worker.v2.spec_decode.dflash.repair_speculator import (
    RepairGraphInputs,
    RepairSamplerGraph,
    RepairTreeSpeculator,
)
from vllm_ascend.worker.v2.spec_decode.dflash.tree_attention import PagedTreeMask, _TreeLength


def test_sampler_graph_refreshes_request_buffers_and_falls_back_on_changed_inputs():
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS

    def buffer(n):
        return SimpleNamespace(gpu=torch.tensor([n]), np=[n])

    state = SimpleNamespace(temperature=buffer(0), seeds=buffer(42), max_num_logprobs=Mock(return_value=NO_LOGPROBS))
    sampler = object.__new__(Sampler)
    sampler.sampling_states = state
    sampler.req_states = SimpleNamespace(prefill_len=buffer(17))
    sampler.compute_nans = False
    sampler.thinking_budget_state = SimpleNamespace(enabled=False)
    sampler.trace_replay_state = None
    sampler.needs_logits_processing = [False]
    rejection = Mock(
        sampler=sampler, watermark_key=None, synthetic_conditional_rates=None,
        use_block_verification=False, enable_adaptive_verification=False,
    )
    spec = SimpleNamespace(active=[1], _stage_commit=True, capacity=2, repair_stats=Counter())
    runner = RepairSamplerGraph(spec, rejection)
    batch = SimpleNamespace(num_tokens=3, num_reqs=1, idx_mapping_np=[0], repair_tables=())
    for key in (
        "input_ids", "positions", "logits_indices", "idx_mapping", "expanded_idx_mapping",
        "expanded_local_pos", "cu_num_logits", "seq_lens",
    ):
        setattr(batch, key, torch.arange(3))
    logits = torch.randn(3, 12)

    def capture(batch, logits, inputs):
        runner.graph = Mock()
        runner.inputs = [t.clone() for t in inputs]
        runner.logits = logits.clone()
        runner.result = object()

    runner._capture = capture
    assert runner(logits, batch, None) is runner.result
    sampler.req_states.prefill_len = buffer(39)
    state.seeds = buffer(120)
    assert runner(logits + 1, batch, None) is runner.result
    assert [x.item() for x in runner.inputs] == [0, 120, 39]
    assert torch.equal(runner.logits, logits + 1)
    rejection.assert_not_called()
    state.temperature = buffer(1)
    assert runner(logits, batch, None) is rejection.return_value
    state.temperature = buffer(0)
    state.max_num_logprobs.return_value = 5
    assert runner(logits, batch, None) is rejection.return_value
    state.max_num_logprobs.return_value = NO_LOGPROBS
    assert runner(logits, batch, logits) is rejection.return_value
    batch.positions = batch.positions.clone()
    assert runner(logits, batch, None) is rejection.return_value
    assert rejection.call_count == 4
    assert runner.graph.replay.call_count == spec.repair_stats["sample_replay"] == 2


def test_repair_reuses_only_unchanged_request_parameters(monkeypatch):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.spec_decode.dflash.ssd_verification import RepairVerificationInputs

    normal = Mock()
    monkeypatch.setattr(GPUModelRunner, "add_requests", normal)
    runner = object.__new__(NPUModelRunner)
    runner._ssd_inputs = object.__new__(RepairVerificationInputs)
    policy = DFlexTreeConfig(
        mode="repair", draft_process=True, draft_device_index=1, repair={"reuse_request_state": True}
    )
    spec = SimpleNamespace(policy=policy, requests={"r": ()}, repair_stats=Counter())
    runner._ssd_inputs.spec = spec
    runner.req_states = SimpleNamespace(req_id_to_index={"r": 0})
    runner.sampler = object.__new__(Sampler)
    runner.sampler.trace_replay_state = None
    runner.sampler.thinking_budget_state = SimpleNamespace(enabled=False)
    cached = SimpleNamespace(req_ids=["r"], resumed_req_ids=set())
    output = dict(scheduled_new_reqs=[], finished_req_ids=set(), preempted_req_ids=set(),
                  scheduled_cached_reqs=cached, has_structured_output_requests=False)
    runner.add_requests(SimpleNamespace(**output))
    normal.assert_not_called()
    assert spec.repair_stats["reused_request_state"] == 1
    for update in (
        dict(scheduled_new_reqs=["r"]), dict(finished_req_ids={"r"}), dict(preempted_req_ids={"r"}),
        dict(has_structured_output_requests=True),
        dict(scheduled_cached_reqs=SimpleNamespace(req_ids=["r"], resumed_req_ids={"r"})),
        dict(scheduled_cached_reqs=SimpleNamespace(req_ids=["other"], resumed_req_ids=set())),
    ):
        request = SimpleNamespace(**(output | update))
        runner.add_requests(request)
        normal.assert_called_once_with(request)
        normal.reset_mock()


def test_reordered_vocabulary_remaps_edges_and_excludes_unknown_tokens(tmp_path):
    path = tmp_path / "tokens.json"
    path.write_text("[5, 2, 0, 3]")
    vocab, inverse = draft_vocabulary(path, 3, 6, "cpu")
    logits = torch.tensor([[5.0, 3.0, 0.0], [1.0, 3.0, 2.0], [2.0, 3.0, 4.0]])
    ids = torch.tensor([3, 2, 5])
    parents = torch.tensor([0, 0, 1])
    scores = score_table(logits, ids, parents, 2, limited=True, vocab=vocab, inverse=inverse)
    assert scores[:, 3:].tolist() == [[5, 2], [2, 0], [0, 2]]
    probs = logits.softmax(dim=-1)
    assert scores[:, 0].tolist() == pytest.approx([0, probs[0, 1].item(), probs[1, 0].item()])
    for bad in ("[1,1,1]", "[1,2,6]", "[1,-1,3]", "[1,2]", "[true,2,3]"):
        path.write_text(bad)
        with pytest.raises(ValueError):
            draft_vocabulary(path, 3, 6, "cpu")


def test_repair_graph_uses_verification_width():
    tree = DFlexTreeConfig(mode="repair", draft_process=True, draft_device_index=1, repair={})
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        speculative_config=SimpleNamespace(dflex_tree=tree, num_speculative_tokens=15, enforce_eager=False),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, cudagraph_capture_sizes=[16]
        ),
    )
    with pytest.raises(ValueError, match="packed target width"):
        use_draft_graphs(config)
    config.compilation_config.cudagraph_capture_sizes = [32]
    assert use_draft_graphs(config)
    config.speculative_config.enforce_eager = True
    assert not use_draft_graphs(config)


def test_linked_branch_scores_restore_local_parent_rows_and_cross_bank_ancestry():
    draft = object.__new__(RepairDraft)
    draft.worker = SimpleNamespace(vocab_size=64)
    draft.tree_handoff = True
    draft._use_graph = lambda: True
    layout = pack_chains([1, 2], [[0, 3], [0, 5, 7]], 4, 8, 9, 0)
    # edge mass, two probabilities, two token IDs, chosen ID, global parent
    rows = [[1, .75, .25, 31, 32, i + 4, p] for i, p in enumerate([0, 0, 0, 2, 4, 4, 4, 5])]
    trees = []
    first, second = draft._scores(torch.tensor(rows), layout, 2, [4, 4], trees)
    assert first.top[0] == second.top[0] == [(31, .75), (32, .25)]
    assert trees[0].parents == [-1, 0, 0, 2]
    assert trees[1].parents == [-1, 0, 0, 1]
    assert layout.visible[3] == [0, 3, 9, 11, 12]
    assert layout.visible[7] == [0, 5, 7, 13, 14, 16]


def test_linked_scores_return_full_ids_without_anchors_or_padding():
    draft = object.__new__(RepairDraft)
    draft.worker = SimpleNamespace(vocab_size=16)
    layout = pack([chain(2, [7, 1], ()), chain(3, [5, 6], ())], 9)
    ids = torch.tensor(layout.tokens)
    parents = torch.tensor(layout.parents)
    vocab = torch.tensor([5, 1, 7])
    inverse = torch.full((16,), 3)
    inverse[vocab] = torch.arange(3)
    logits = torch.tensor([[0.3, 0.1, 0.5]] * 9)
    kwargs = dict(limited=True, vocab=vocab, inverse=inverse)
    plain = score_table(logits, ids, parents, 2, **kwargs)
    linked = score_table(logits, ids, parents, 2, include_ids=True, **kwargs)
    predictions = []
    scores = draft._scores(linked, layout, 2, [3, 3], predictions)
    assert predictions == [[7, 1], [5, 6]]
    assert scores == draft._scores(plain, layout, 2, [3, 3])
    assert scores[1].edge[2] == 0


def test_fixed_width_context_matches_capture_layout_even_in_eager_mode(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda data: data)
    draft = object.__new__(RepairDraft)
    model = SimpleNamespace(
        combine_hidden_states=lambda x: x.clone(),
        precompute_and_store_context_kv=Mock(),
    )
    draft.worker = SimpleNamespace(model=model, max_model_len=16)
    draft.context_width = 4
    draft.context_cols = 2
    draft.context_base = [8, 16]
    draft.context_data = torch.zeros(8 + 4 * 2 * 2, dtype=torch.uint8)
    draft.context_offsets = torch.arange(4)
    draft.context_update = None
    features = torch.tensor([[0.5, 1.5], [2, 3]], dtype=torch.bfloat16)
    raw = bytes(features.view(torch.uint8).flatten().tolist())
    assert draft.update_context(3, 5, 2, raw)
    hidden, pos, slots = model.precompute_and_store_context_kv.call_args.args
    assert hidden.shape == (4, 2) and torch.equal(hidden[:2], features)
    assert pos.tolist() == [3, 4, 5, 6]
    assert [s.tolist() for s in slots] == [[11, 12, 13, 14], [19, 20, 21, 22]]
    draft.context_update = Mock()
    assert draft.update_context(12, 14, 2, raw)
    assert not draft.update_context(13, 15, 2, raw)
    assert not draft.update_context(0, 5, 2, raw)
    assert not draft.update_context(2, 4, 3, raw)
    draft.context_update.run.assert_called_once_with(12)
    model.precompute_and_store_context_kv.assert_called_once()


def test_replay_stages_current_mask_prefix_slots_and_page_table():
    meta = SimpleNamespace(slot_mapping=torch.arange(3), block_tables=torch.tensor([[2, 3]]))
    inputs = RepairGraphInputs(3, meta, 256)
    capture = SimpleNamespace()
    inputs.attach({"layer": capture})
    inputs.attention.target_layers["layer"] = (None, None, capture.slot_mapping)
    for length in (30, 126, 3, 253):
        mask = torch.eye(3, dtype=torch.bool)
        mask[:, 0] = True
        segment = SimpleNamespace(context=length, start=0, end=3, visible=mask)
        meta.dflex_tree = SimpleNamespace(segments=[segment])
        meta.slot_mapping += 7
        meta.block_tables += 1
        assert inputs.stage({"layer": meta}) == length
        assert torch.equal(meta.dflex_tree.target_layers["layer"][2], meta.slot_mapping)
        assert torch.equal(capture.dflex_tree.block_tables["layer"], meta.block_tables)
        expected = torch.zeros((3, 256), dtype=torch.bool)
        expected[:, length : length + 3] = ~mask
        assert torch.equal(inputs.mask.mask[0, 0], expected)
        assert _TreeLength(inputs.mask.columns).resolve(length) == {"actual_seq_lengths_kv": [length + 3]}
    with pytest.raises(ValueError, match="logical KV"):
        inputs.mask.stage(254, mask)
    meta.dflex_tree = None
    assert inputs.stage({"layer": meta}) == 1
    assert capture.slot_mapping.tolist() == [-1, -1, -1]


def test_page_replay_resets_padding_without_exposing_a_future_or_another_page():
    mask = PagedTreeMask(3, 31, "cpu", page_replay=True)
    mask.page_size = 8
    visible = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 0, 1]], dtype=torch.bool)
    graph = SimpleNamespace(tasks=[SimpleNamespace(provider=_TreeLength(3))])
    for ctx, padded, cached in [(4, 8, False), (5, 8, True), (6, 16, False), (8, 16, True),
                                (26, 31, False), (2, 8, False)]:
        mask.stage(ctx, visible)
        length = mask.graph_context(ctx)
        assert length + 3 == padded
        assert mask.can_reuse(graph, length) == cached
        actual = mask.mask[0, 0, :, :padded]
        assert not actual[:, :ctx].any()
        assert torch.equal(actual[:, ctx : ctx + 3], ~visible)
        assert actual[:, ctx + 3 :].all()
    unrelated = SimpleNamespace(tasks=[SimpleNamespace(provider=object())])
    assert not mask.can_reuse(unrelated, length)
    assert not mask.can_reuse(unrelated, length)


@pytest.mark.parametrize("width", [1, 8, 15, 16, 20])
def test_packed_placeholders_match_generic_forest(width):
    tokens = [53, 76]
    histories = [[0, 1, 4], [0, 3, 7, 9]]
    trees = [chain(t, [101] * (width - 1), ()) for t in tokens]
    expected = pack(trees, width * 3, 12, histories)
    actual = pack_chains(tokens, histories, width, width * 3, 12, 101)
    assert actual == expected
    assert torch.equal(pack_inputs(actual, 97), pack_inputs(expected, 97))


@pytest.mark.parametrize("precompute", [False, True])
def test_linked_spines_scatter_around_anchors_and_ignore_padding(precompute):
    draft = object.__new__(RepairDraft)
    draft.worker = SimpleNamespace(parallel_drafting_token_id=101, vocab_size=128)
    draft.policy = SimpleNamespace(rescore_nodes=0, branches=6, tips=2)
    draft.spine_width = 5
    draft.ar_topk = 2
    draft.sizes = {"spines": 7, "secondary": 10}
    draft.spine_indices = _spine_indices(3, 7, 5, "cpu") if precompute else {}
    draft.buffers, draft.banks = {}, {}
    draft.tree_handoff = False
    draft._use_graph = lambda: True

    def stage(name, layout, **kwargs):
        draft.buffers[name] = pack_inputs(layout, 0)
        return SimpleNamespace(output=torch.tensor([1, 2, 3, 4, 5, 6, 7]))

    def replay(name, runner):
        if name == "secondary":
            size = draft.sizes[name]
            ids = draft.buffers[name][:8 * (1 + size)].view(torch.long)[1:]
            assert ids.tolist() == [11, 1, 2, 3, 4, 12, 5, 6, 7, 0]
            table = torch.zeros((10, 6))
            table[:, -1] = ids
            runner.output = table, {}, {}

    draft._stage = stage
    draft._replay = replay
    rows, scores, layout = draft.refill_and_score(
        pack([], 3), [[0], [0, 2]], [11, 12], {99}, widths=[4, 3]
    )
    assert rows == [[1, 2, 3, 4], [5, 6, 7]]
    assert [len(s.top) for s in scores] == [5, 4]
    assert layout.visible[8] == [0, 2, 8, 9, 10, 11]


def test_variable_refills_isolate_histories_and_drop_graph_padding():
    draft = object.__new__(RepairDraft)
    draft.worker = SimpleNamespace(parallel_drafting_token_id=101)
    draft.sizes = {"tails": 8}
    bank = pack([chain(1, [2], ())], 4, 3, [[0]])
    paths = [[0, 3, 4], [1, 2]]
    draft._run = Mock(return_value=torch.arange(8))
    rows = draft.refill(bank, paths, [53, 76], [2, 4])
    assert rows == [[0, 1], [2, 3, 4, 5]]
    expected = pack([chain(53, [101], ()), chain(76, [101] * 3, ())], 8, 7, paths)
    draft._run.assert_called_once_with("tails", expected)
    for invalid in ([2], [2, 0], [4, 5]):
        with pytest.raises(ValueError):
            draft.refill(bank, paths, [53, 76], invalid)
    assert draft._run.call_count == 1


def test_ancestor_and_parent_indices_survive_packing():
    tree = chain(0, [1], ())
    tree.append(0, 2)
    data = pack_inputs(pack([tree], 4, 3, [[0, 2]]), 123)
    header = data[: 13 * 8].view(torch.long)
    assert header.tolist() == [123, 0, 1, 2, 0, 2, 3, 3, 0, 0, 0, 0, 3]
    mask = data[13 * 8 :].reshape(4, 7)
    assert mask[2].tolist() == [1, 0, 1, 1, 0, 1, 0]
    assert mask[3].tolist() == [0, 0, 0, 0, 0, 0, 1]
    logits = torch.arange(12).reshape(4, 3).float()
    logits[1, 2] = -10
    table = score_table(logits, header[1:5], header[9:13], 1)
    assert table[2, 0] == logits[0].softmax(-1)[2]
    assert table[1, 2] == 1


def test_mask_shared_across_layers_has_independent_graph_tasks(monkeypatch):
    from vllm_ascend.compilation import updatable_graph

    mask = PagedTreeMask(3, 17, "cpu", previous=2)
    visible = torch.eye(3, 5, dtype=torch.bool)
    mask.stage(12, visible)
    assert not mask.mask[..., :12].any()
    assert torch.equal(mask.mask[0, 0, :, 12:17], ~visible)
    impl = SimpleNamespace(num_heads=2, num_kv_heads=1, scale=0.1)
    impl._get_kv_cache_view = lambda k, v: (k, v, 128)
    tasks = []
    monkeypatch.setattr(updatable_graph, "get_capture_resource", lambda *args: None)
    monkeypatch.setattr(updatable_graph, "register_task", lambda op, args, provider: tasks.append(provider))
    q = torch.empty(3, 2, 128)
    for _ in range(2):
        mask.attend(impl, q, (q, q), None, torch.tensor([12]), q)
    assert len(set(tasks)) == 2
    assert all(t.resolve(12) == {"actual_seq_lengths_kv": [17]} for t in tasks)


def test_fused_proposal_keeps_anchor_and_reuses_only_the_published_tree(worker):
    spec, _ = worker
    spec.policy.repair.fused_inputs = True
    hit = TreeProposal(9, chain(8, [11, 12], ()))
    tokens = spec.finish_step(DraftStep("r", hit))
    assert tokens.tolist() == [[11, 12, 0, 0, 0, 0, 0]]
    assert spec.published_ids(hit).tolist() == [8, 11, 12]
    assert spec.scheduled_trees.draft_token_ids == [[11, 12]]
    assert spec.published_ids(TreeProposal(9, hit.tree)) is None
    assert spec.published_ids(TreeProposal(9, chain(8, [11], ()))) is None
    spec.finish_step(DraftStep("r"))
    assert spec.published_ids(hit) is None


@pytest.fixture
def worker():
    spec = object.__new__(RepairTreeSpeculator)
    spec.policy = DFlexTreeConfig(mode="repair", draft_process=True, draft_device_index=1, repair={})
    spec.capacity, spec.vocab_size = 7, 100
    spec.repair_stats = Counter()
    spec.requests = {"r": (30, {99})}
    spec.terminal, spec.outcomes, spec.pending = set(), {}, {}
    tree = chain(0, [1, 2], ())
    tree.append(0, 3)
    spec.inflight = {"r": (tree, 7)}
    spec.process = Mock()
    spec.process.result.return_value = [
        [1, 5, [5, 17], [-1, 0]],
        [3, 5, [5, 19, 18, 20], [-1, 0, 1, 0]],
    ]
    spec.proposals = torch.zeros((1, 7), dtype=torch.long)
    spec._upload = lambda ids, dtype: torch.tensor(ids, dtype=dtype)
    return spec, SimpleNamespace(req_ids=["r"], num_computed_tokens_np=[8])


def test_queued_lookup_validates_key_and_reservation(worker):
    spec, batch = worker
    spec.policy.repair.overlap_lookup = True
    spec.policy.repair.fresh_topk = 4
    spec.fresh_width = spec.capacity
    spec._stage_commit = spec.defer_repair = True
    spec.requests["r"] = (30, set())
    spec.max_model_len = 64
    spec.process.peek.return_value = None
    spec._match_ssd_verification(batch, [[2, 3, 5]])
    spec.process.result.assert_not_called()
    assert spec._lookup_parent == 3
    assert spec.repair_stats["queued_lookups"] == 1
    session = object.__new__(DraftSession)
    forecasts = ("r", 8, spec.process.result.return_value)
    session._prior = forecasts
    assert session._lookup("r", 8, 3, 5, 2) == (([19, 18], [-1, 0, 1]), "hits")
    with pytest.raises(RuntimeError, match="Stale"):
        session._lookup("r", 8, 3, 5, 2)
    for row, token, reason in ((0, 5, "miss_row"), (3, 6, "miss_token"), (1, 5, "short_successor")):
        session._prior = forecasts
        assert session._lookup("r", 8, row, token, 2) == (None, reason)


@pytest.mark.parametrize("staged", [False, True])
def test_ready_lazy_score_still_queues_the_verified_parent(worker, staged):
    spec, batch = worker
    spec.policy.repair.overlap_lookup = spec.policy.repair.lazy_tail_trees = True
    spec.policy.repair.fresh_topk = 4
    spec.fresh_width = spec.capacity
    spec._stage_commit = staged
    spec.defer_repair = True
    spec.requests["r"] = (30, set())
    spec.max_model_len = 64
    spec.process.peek.return_value = []
    spec._match_ssd_verification(batch, [[2, 3, 5]])
    spec.process.result.assert_not_called()
    assert spec._lookup_parent == 3
    assert spec.repair_stats["queued_lookups"] == 1


def test_lazy_predictions_stay_local_and_expand_only_on_exact_lookup(monkeypatch):
    session = object.__new__(DraftSession)
    session.overlap_lookup = session.defer_tails = True
    session.request, session.length = "r", 8
    session.stops = set()
    wrong = DeferredTail(5, [], 7, 0)
    correct = DeferredTail(5, [[0.9, 0.1, 19, 18]], 7, 0)
    payload = ["r", 8, [0, 1, 2, 3], [-1, 0, 1, 0]]
    forecasts = [[1, 5, wrong, None], [3, 5, correct, None]]
    expand = Mock(side_effect=DeferredTail.expand)
    monkeypatch.setattr(DeferredTail, "expand", lambda tail: expand(tail))
    for parent, token, reason in [(0, 5, "miss_row"), (3, 6, "miss_token"), (3, 5, "hits")]:
        session._prepared = payload, forecasts
        assert session.score(payload, None) == []
        expand.assert_not_called()
        proposal, outcome = session._lookup("r", 8, parent, token, 2)
        assert outcome == reason
    expand.assert_called_once_with(correct)
    assert proposal == ([19, 18], [-1, 0, 0])
    session._prior = "r", 8, forecasts
    assert session._lookup("r", 8, 3, 5, 3) == (None, "short_successor")


def test_lazy_leader_lookup_excludes_stops_and_matches_exact_parent(worker):
    spec, batch = worker
    policy = spec.policy.repair
    policy.lazy_tail_trees = policy.lazy_repair_trees = policy.overlap_lookup = True
    policy.fresh_topk = 4
    spec.fresh_width = spec.capacity
    spec.defer_repair = True
    spec.num_speculative_steps = 2
    spec.max_model_len = 64
    spec.process.peek.return_value = []
    spec._match_ssd_verification(batch, [[2, 3, 5]])
    spec.process.result.assert_not_called()
    assert spec._lookup_parent == 3

    session = object.__new__(DraftSession)
    pending = DeferredCorrection(
        policy, 7, chain(5, [], ()), [1.0],
        [(Exit(0, 8, 0.8), [[0.6, 0.4, 99, 18]])], (99,), [],
    )
    session._prior = "r", 8, [[3, 5, pending, None]]
    proposal, outcome = session._lookup("r", 8, spec._lookup_parent, 5, 2)
    assert outcome == "hits"
    assert proposal == ([8, 18], [-1, 0, 1])


def test_lazy_policy_keeps_eager_stop_aware_reply(worker):
    spec, batch = worker
    spec.policy.repair.overlap_lookup = spec.policy.repair.lazy_tail_trees = True
    spec._match_ssd_verification(batch, [[2, 3, 5]])
    assert spec.outcomes["r"].tree.tokens == [5, 19, 18, 20]


def test_deferred_repair_can_exclude_stops_only_if_all_slots_fit(worker):
    spec, _ = worker
    spec.policy.repair.fresh_topk = 4
    spec.num_speculative_steps = 2
    spec.fresh_width = spec.capacity = 7
    spec.max_model_len = 64
    spec.defer_repair = True
    assert spec._deferred_width(5, 20, {50}, None) == 0
    spec.policy.repair.overlap_lookup = True
    assert spec._deferred_width(5, 20, {50}, None) == 7
    assert spec._deferred_width(5, 9, {50}, None) == 3
    # Two choices and two levels guarantee just 2 + 4 rows.
    assert spec._deferred_width(5, 20, {50, 51}, None) == 0
    spec.fresh_width = spec.capacity = 6
    assert spec._deferred_width(5, 20, {50, 51}, None) == 6
    assert spec._deferred_width(5, 20, {50, 51, 52}, None) == 0
    assert spec._deferred_width(63, 80, {50}, None) == 0


def test_full_width_keeps_model_and_stop_limits(worker):
    spec, _ = worker
    spec.defer_repair = True
    spec.policy.repair.fresh_topk = 4
    spec.policy.repair.overlap_lookup = True
    spec.fresh_width = spec.capacity
    spec.num_speculative_steps = 2
    spec.max_model_len = 64
    assert spec._deferred_width(5, 7, set(), None) == 1
    spec.policy.repair.full_verify_width = True
    assert spec._deferred_width(5, 7, set(), None) == 7
    assert spec._deferred_width(5, 7, {99}, None) == 1
    assert spec._deferred_width(60, 62, set(), None) == 3
    assert spec._deferred_width(5, 6, set(), None) == 0


def test_exact_tree_required_for_worker_lookahead():
    session = object.__new__(DraftSession)
    session.request, session.length = "r", 12
    session.overlap_lookup = True
    session.graphs = Mock()
    session.stops = set()
    payload = ["r", 9, 12, 1, True, 19, 30, [], True, True]
    proposal = ([2, 3], [-1, 0, 1])
    session.prime(payload, proposal)
    session.score(["r", 12, [19, 2, 3], [-1, 0, 1]], None)
    assert session.graphs.prepare.call_count == 1
    session.prime(payload, proposal)
    session.score(["r", 12, [19, 2], [-1, 0]], None)
    assert session.graphs.prepare.call_count == 3
    session.prime(payload, proposal)
    session.score(["r", 12, [19, 2, 3], [-1, 0, 0]], None)
    assert session.graphs.prepare.call_count == 5


def test_full_width_retains_siblings_for_a_ready_hit(worker):
    spec, batch = worker
    spec.policy.repair.full_verify_width = True
    spec.policy.repair.fresh_topk = 4
    spec.max_model_len = 64
    spec.requests["r"] = (13, set())
    spec._match_ssd_verification(batch, [[2, 3, 5]])
    assert spec.outcomes["r"].tree.tokens == [5, 19, 18, 20]


def test_same_depth_and_bonus_use_actual_parent_and_trim_budget(worker):
    spec, batch = worker
    spec.requests["r"] = (13, {99})
    spec._match_ssd_verification(batch, [[2, 3, 5]])
    hit = spec.outcomes.pop("r")
    assert hit.position == 10
    assert hit.tree.tokens == [5, 19, 18]
    result = spec.finish_step(DraftStep("r", hit))
    assert spec.pending["r"] == TreeProposal(10, hit.tree)
    assert result.tolist() == [[19, 18, 0, 0, 0, 0, 0]]
    assert spec.scheduled_trees.draft_token_ids == [[19, 18]]


@pytest.mark.parametrize("token,terminal", [(6, False), (99, True)])
def test_miss_and_terminal_drain_exactly_one_round(worker, token, terminal):
    spec, batch = worker
    spec.policy.repair.late = "chain"
    spec._match_ssd_verification(batch, [[2, 3, token]])
    spec.process.request.assert_called_once_with("cancel", 7)
    spec.process.result.assert_called_once_with(7)
    assert not spec.inflight and not spec.outcomes
    assert ("r" in spec.terminal) == terminal


def test_bad_worker_position_never_reuses_private_history():
    session = object.__new__(DraftSession)
    session.request = "r"
    session.length = 40
    with pytest.raises(RuntimeError, match="stale"):
        session.score(["r", 39, [4], [-1]], None)


def test_straight_proposal_is_already_in_rejection_sampler_order(worker):
    spec, batch = worker
    spec.active = [(0, 0, 3, chain(1, [2, 3], ()))]
    logits = Mock()
    spec.select_target_path(batch, logits)
    logits.argmax.assert_not_called()


@pytest.mark.parametrize("remaining", [1, 2, 3])
def test_full_width_caps_a_matching_path_before_rejection_sampling(worker, remaining):
    spec, batch = worker
    spec.policy.repair.full_verify_width = True
    spec.policy.repair.fresh_topk = 4
    spec.requests["r"] = (8 + 1 + remaining, set())
    spec.active = [(0, 0, 5, chain(0, [1, 2, 3, 4], ()))]
    spec.tree_profile, spec.gather = None, None
    batch.input_ids = torch.arange(5)
    batch.cu_num_logits_np = [0, 5]
    spec.select_target_path(batch, torch.eye(6)[[1, 2, 3, 4, 5]])
    assert batch.input_ids[:remaining].tolist() == list(range(remaining))
    assert batch.input_ids[remaining] != remaining


def test_terminal_chain_reserves_the_last_target_token(worker):
    spec, batch = worker
    spec.requests["r"] = (11, set())
    spec.active = [(0, 0, 3, chain(0, [1, 2], ()))]
    spec.tree_profile, spec.gather = None, None
    batch.input_ids = torch.tensor([0, 1, 2])
    batch.cu_num_logits_np = [0, 3]
    spec.select_target_path(batch, torch.eye(4)[[1, 2, 3]])
    assert batch.input_ids[2] != 2


@pytest.mark.parametrize("width,reuse", [(0, False), (1, False), (2, True)])
def test_early_score_reused_only_for_full_scheduled_proposal(worker, width, reuse):
    spec, _ = worker
    spec.prepared_score, spec.executor = None, Mock()
    spec.policy.repair.early_score = True
    spec.process.request.return_value = 27
    hit = TreeProposal(9, chain(0, [1, 2], ()))
    spec.finish_step(DraftStep("r", hit))
    spec.process.prefetch.assert_called_once_with(27, spec.executor)
    assert spec._take_score("r", hit, width) == (27 if reuse else None)
    assert spec.prepared_score is None
    if reuse:
        spec.process.result.assert_not_called()
    else:
        spec.process.request.assert_called_with("cancel", 27)
        spec.process.result.assert_called_once_with(27)


def test_same_width_can_mean_causal_or_branched(worker):
    spec, batch = worker
    spec.causal = torch.ones(8, 8, dtype=torch.bool).tril()
    spec._upload = lambda t, dtype: torch.as_tensor(t, dtype=dtype)
    linear = chain(0, [1, 2, 3], ())
    visible, positions = spec.verification_layout(linear, 8, torch.long)
    assert torch.equal(visible, spec.causal[:4, :4]) and positions is None
    tree = spec.inflight["r"][0]
    visible, positions = spec.verification_layout(tree, 8, torch.long)
    assert positions.tolist() == [8, 9, 10, 9]
    assert visible[3].tolist() == [True, False, False, True]
    assert visible[2].tolist() == [True, True, True, False]


@pytest.mark.parametrize("bonus", [2, 6])
def test_displaced_path_reorders_sampler_rows_and_rejects_sibling(worker, bonus):
    spec, batch = worker
    spec.tree_profile, spec.gather = None, None
    spec.target_attention = Mock()
    spec.active = [(0, 0, 4, spec.inflight["r"][0])]
    batch.input_ids = torch.tensor([0, 1, 2, 3])
    batch.positions = torch.tensor([8, 9, 10, 9])
    batch.cu_num_logits_np = [0, 4]
    logits = torch.eye(10)[[3, 8, 9, bonus]]
    spec.select_target_path(batch, logits)
    assert logits[:2].argmax(-1).tolist() == [3, bonus]
    assert batch.input_ids[:2].tolist() == [0, 3]
    assert batch.input_ids[2] != bonus
    assert batch.positions[:2].tolist() == [8, 9]
    assert [x.tolist() for x in spec.gather] == [[1], [3]]
    spec.target_attention.commit.assert_called_once()


@pytest.mark.parametrize("allocation", ["harmonic", "calibrated"])
def test_compact_draft_rejects_truncated_logits(allocation):
    draft = object.__new__(RepairDraft)
    draft.int8_head = draft.short_head = None
    draft.policy = SimpleNamespace(tail_allocation=allocation)
    draft.worker = SimpleNamespace(vocab_size=8, model=Mock())
    draft.worker.model.compute_logits.return_value = SimpleNamespace(shape=(2, 7))
    with pytest.raises(RuntimeError, match="full-vocabulary"):
        draft._logits(Mock())


def test_int8_draft_head_scales_each_hidden_row(monkeypatch):
    import torch_npu

    engine = object.__new__(RepairDraft)
    x = torch.randn(2, 6, dtype=torch.bfloat16)
    scales = torch.ones(13)
    engine.int8_head = torch.ones(13, 6, dtype=torch.int8).t(), scales
    activation, per_token = torch.ones_like(x, dtype=torch.int8), torch.ones(2)
    quant = Mock(return_value=(activation, per_token))
    matmul = Mock(return_value=torch.zeros(2, 13, dtype=x.dtype))
    monkeypatch.setattr(torch_npu, "npu_dynamic_quant", quant)
    monkeypatch.setattr(torch_npu, "npu_quant_matmul", matmul)
    assert engine._logits(x) is matmul.return_value
    quant.assert_called_once_with(x, dst_type=torch.int8)
    matmul.assert_called_once_with(
        activation, engine.int8_head[0], scales, pertoken_scale=per_token, output_dtype=torch.bfloat16
    )


def test_limited_draft_never_crosses_logit_rows_for_external_anchors():
    table = score_table(
        torch.tensor([[0.0, 3.0], [2.0, 0.0]]),
        torch.tensor([2, 500]),
        torch.tensor([0, 1]),
        1,
        limited=True,
    )
    assert table[:, 0].tolist() == [0.0, 0.0]
    assert table[:, 2].tolist() == [1.0, 0.0]


@pytest.mark.parametrize("width", [0, 2, 3])
def test_deferred_tree_respects_scheduled_width(worker, width):
    spec, batch = worker
    spec.fresh_width = 3
    step = DraftStep("r", fresh_seq=17, anchor=8, position=8, defer=True)
    spec._deferred_step = step
    spec.process.result.return_value = ([1, 2, 3], [-1, 0, 1, 0])
    batch.num_draft_tokens = width
    batch.query_start_loc_np = [0, width + 1]
    batch.input_ids = torch.tensor([8, -1, -1, -1])
    spec._complete_deferred_tree(step, batch)
    assert batch.input_ids.tolist() == [8, *[1, 2, 3][:width], *([-1] * (3 - width))]
    assert spec._deferred_step is None
    if width:
        assert spec.pending["r"].tree.parents == [-1, 0, 1, 0]


def test_fresh_fork_preserves_parents_and_rejects_duplicate_edges(worker):
    spec, _ = worker
    step = DraftStep("r", fresh_seq=17, anchor=8, position=11)
    spec.process.result.return_value = ([1, 2, 3], [-1, 0, 1, 0])
    spec.finish_step(step)
    assert spec.pending["r"].tree.path(3) == [0, 3]
    spec.process.result.return_value = ([1, 2, 1], [-1, 0, 1, 0])
    with pytest.raises(ValueError, match="Duplicate"):
        spec.finish_step(step)
