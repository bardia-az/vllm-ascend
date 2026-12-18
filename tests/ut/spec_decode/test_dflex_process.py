# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from multiprocessing import Pipe
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.config.speculative import DFlexTreeConfig
from vllm.v1.spec_decode.dflex_ssd import Successor, match_successor

from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_ipc import DraftProcess, PreparedScore, receive, send
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_speculator import (
    DraftStep,
    ProcessCandidates,
    ProcessDFlexSSDSpeculator,
    use_draft_graphs,
)
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_worker import DraftSession, prepare_matches
from vllm_ascend.worker.v2.spec_decode.dflash.ssd_graph import SSDDraftGraphs
from vllm_ascend.worker.v2.spec_decode.dflash.ssd_speculator import Chain


@pytest.fixture
def process_step():
    spec = object.__new__(ProcessDFlexSSDSpeculator)
    spec.process = Mock()
    spec.process.request.return_value = 7
    spec.requests = {"r": (64, {9})}
    spec.terminal, spec.outcomes, spec.pending = set(), {}, {}
    spec.sampled_rows = [[2, 2, 4, 5]]
    spec.num_speculative_steps = 3
    spec.max_model_len, spec.vocab_size = 64, 100
    spec._feature_buffer = spec._spare_features = None
    spec.draft_tokens = torch.full((1, 3), 99)
    spec._draft_placeholders = torch.full_like(spec.draft_tokens, -1)
    spec._deferred_step = None
    spec._proposal_buffer = torch.empty_like(spec.draft_tokens)
    spec._proposal_row = spec._proposal_buffer.numpy()[0]
    spec._proposal_copied = Mock()
    batch = SimpleNamespace(
        req_ids=["r"], query_start_loc_np=[0, 4], num_computed_tokens_np=[8], prefill_len_np=[8]
    )
    features = torch.arange(8).reshape(4, 2).to(torch.bfloat16)
    return spec, batch, features


@pytest.mark.parametrize("width", range(1, 16))
def test_async_output_matches_device_rows_at_every_rejection_and_bonus(process_step, width):
    spec, batch, _ = process_step
    batch.cu_num_logits_np = np.array([0, width + 1], dtype=np.int32)
    spec.inflight = {"r": object()}
    spec._match_ssd_verification = Mock()
    for count in range(1, width + 2):
        # The event makes the host arrays visible. Padding is not a committed ID.
        output = SimpleNamespace(copy_event=Mock())
        ids = np.arange(16, dtype=np.int32).reshape(1, -1)
        ids[0, count:] = -1

        def complete_copy():
            output.num_sampled_tokens_np = np.array([count], dtype=np.int32)
            output.sampled_token_ids = ids

        output.copy_event.synchronize.side_effect = complete_copy
        spec.observe_ssd_output(batch, output)
        output.copy_event.synchronize.assert_called_once_with()
        row = [count, *range(count)]
        spec._match_ssd_verification.assert_called_once_with(batch, [row])
        spec._match_ssd_verification.reset_mock()
        assert spec.sampled_rows == [[width + 1 - count, *row]]
        assert np.all(ids[0, count:] == -1)


def test_ineligible_request_does_not_wait_for_output_copy(process_step):
    spec, batch, _ = process_step
    spec.requests.clear()
    output = Mock()
    spec.observe_ssd_output(batch, output)
    assert not spec.sampled_rows
    output.copy_event.synchronize.assert_not_called()


@pytest.mark.parametrize("count", [0, 5])
def test_invalid_decode_count_never_reaches_matching(process_step, count):
    spec, batch, _ = process_step
    batch.cu_num_logits_np = [0, 4]
    output = SimpleNamespace(copy_event=Mock(), num_sampled_tokens_np=[count])
    with pytest.raises(RuntimeError, match="Invalid DFlex decode count"):
        spec.observe_ssd_output(batch, output)
    spec.process.request.assert_not_called()


@pytest.mark.parametrize("auxiliary", [False, True])
def test_staged_decode_sends_only_current_prefix_after_output_event(process_step, monkeypatch, auxiliary):
    spec, batch, features = process_step
    spec.inflight = {}
    stream = Mock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: "producer")
    monkeypatch.setattr(torch.npu, "stream", lambda s: nullcontext())
    # Use CPU storage here. Simulate delayed visibility at the output event.
    spec._feature_buffer = torch.empty((4, 4 if auxiliary else 2), dtype=torch.bfloat16)
    for width, count in [(4, 4), (2, 1), (3, 2)]:
        batch.query_start_loc_np = [4 - width, 4]
        batch.cu_num_logits_np = [0, width]
        source = features + width
        aux = [source, source + 10] if auxiliary else None
        staged = spec.stage_ssd_features(batch, source, aux, stream)
        stream.wait_stream.assert_called_once_with("producer")
        stream.reset_mock()
        assert staged.data_ptr() == spec._feature_buffer.data_ptr() and len(staged) == width
        ready = staged.clone()
        staged.zero_()
        source.zero_()
        output = SimpleNamespace(
            copy_event=Mock(), num_sampled_tokens_np=[count], sampled_token_ids=np.array([[1, 2, 3, 4]])
        )
        output.copy_event.synchronize.side_effect = lambda: staged.copy_(ready)
        spec.observe_ssd_output(batch, output)
        spec.submit_step(batch, source, aux, staged)
        expected = (features + width)[4 - width : 4 - width + count]
        if auxiliary:
            expected = torch.cat([expected, expected + 10], dim=1)
        _, payload, raw = spec.process.request.call_args.args
        assert payload[2:5] == [8 + count, expected.shape[1], auxiliary]
        assert bytes(raw) == expected.view(torch.uint8).numpy().tobytes()


@pytest.mark.parametrize("case", ["ineligible", "terminal", "oversize"])
def test_skip_staging_outside_ordinary_decode(process_step, case):
    spec, batch, features = process_step
    if case == "ineligible":
        spec.requests.clear()
    elif case == "terminal":
        spec.terminal.add("r")
    else:
        batch.query_start_loc_np = [0, 5]
    stream = Mock()
    assert spec.stage_ssd_features(batch, features, None, stream) is None
    stream.wait_stream.assert_not_called()


@pytest.mark.parametrize("case", ["miss", "hit", "wrong_anchor", "wrong_position"])
def test_submit_sends_only_committed_features_and_finish_publishes_once(process_step, case):
    spec, batch, features = process_step
    if case != "miss":
        spec.outcomes["r"] = Chain(4 if case == "wrong_anchor" else 5, 9 if case == "wrong_position" else 10, [6])
    spec.process.result.return_value = ([7, 9], None)
    step = spec.submit_step(batch, None, [features, features])
    spec.process.result.assert_not_called()
    assert not spec.pending and spec.draft_tokens.tolist() == [[99, 99, 99]]
    op, payload, raw = spec.process.request.call_args.args
    assert op == "step" and payload == ["r", 8, 10, 4, True, 5, 64, [9], case != "hit", False]
    assert bytes(raw) == torch.cat([features[:2]] * 2, dim=1).view(torch.uint8).numpy().tobytes()
    path = [6] if case == "hit" else [7, 9]
    assert spec.finish_step(step).tolist() == [path + [0] * (3 - len(path))]
    assert spec.scheduled_trees.draft_token_ids == [path]
    assert spec.pending == {"r": Chain(5, 10, path)}
    spec.process.request.assert_called_once()
    if case == "hit":
        spec.process.result.assert_not_called()
    else:
        spec.process.result.assert_called_once_with(7)


@pytest.fixture
def deferred_miss(process_step):
    spec, batch, features = process_step
    spec.policy = SimpleNamespace(profile_ssd_rounds=False, draft_process=True, log_rounds=False)
    spec.pending_update = spec.handoff_profile = spec.trace = None
    spec.inflight, spec.deadlines, spec.repair_coverage = {}, {}, {}
    spec.submissions, spec.cached_proposals = [], set()
    spec.capacity = 3
    spec._submit_successors = Mock()
    step = spec.submit_step(batch, features, None, features)
    assert spec.process.request.call_args.args[1][-2:] == [True, True]
    assert spec.finish_step(step).tolist() == [[-1, -1, -1]]
    assert spec.scheduled_trees.draft_token_ids == [[-1, -1, -1]]
    spec.process.result.assert_not_called()
    batch.num_computed_tokens_np = [10]
    batch.num_draft_tokens, batch.num_draft_tokens_per_req = 3, [3]
    batch.input_ids = torch.tensor([5, -1, -1, -1, 88], dtype=torch.int32)
    spec.process.result.return_value = ([7, 9, 0], None)
    return spec, batch


@pytest.mark.parametrize("width", range(4))
def test_fill_only_scheduled_draft_slots_before_verification(deferred_miss, width):
    spec, batch = deferred_miss
    batch.num_draft_tokens, batch.num_draft_tokens_per_req = width, [width]
    batch.query_start_loc_np = [0, width + 1]
    reserved = spec.scheduled_trees
    spec.prepare_tree_verification(batch, None)
    spec.process.result.assert_called_once_with(7)
    assert reserved.draft_token_ids == [[-1, -1, -1]]
    assert spec._deferred_step is None
    path = [7, 9, 0][:width]
    assert batch.input_ids.tolist() == [5, *path, *([-1] * (3 - width)), 88]
    if width:
        assert spec.inflight["r"][0] == Chain(5, 10, path)
        assert spec._submit_successors.call_args.args[2] == Chain(5, 10, path)
    else:
        spec._submit_successors.assert_not_called()
        assert not spec.pending


@pytest.mark.parametrize("committed, ends", [([7, 9, 0], True), ([7, 8], False), ([6], False)])
def test_only_verified_stop_finishes_a_deferred_miss(deferred_miss, committed, ends):
    spec, batch = deferred_miss
    spec.prepare_tree_verification(batch, None)
    spec.inflight["r"][1].ready.query.return_value = False
    spec._match_ssd_verification(batch, [[len(committed), *committed]])
    assert ("r" in spec.terminal) == ends
    assert not spec.inflight


@pytest.mark.parametrize("case", ["request", "position", "width", "short", "placeholder", "worker"])
def test_deferred_miss_fails_before_using_invalid_ids(deferred_miss, case):
    spec, batch = deferred_miss
    if case == "request":
        batch.req_ids = ["other"]
    elif case == "position":
        batch.num_computed_tokens_np = [11]
    elif case == "width":
        batch.query_start_loc_np = [0, 3]
    elif case == "worker":
        spec.process.result.side_effect = RuntimeError("DFlex worker failed")
    else:
        spec.process.result.return_value = ([7, 9] if case == "short" else [7, -1, 8], None)
    with pytest.raises(RuntimeError, match="DFlex"):
        spec.prepare_tree_verification(batch, None)
    assert batch.input_ids.tolist() == [5, -1, -1, -1, 88]
    spec._submit_successors.assert_not_called()


def test_discard_drains_pending_miss_once(deferred_miss):
    spec, _ = deferred_miss
    spec.discard_request("other")
    spec.process.result.assert_not_called()
    spec.discard_request("r")
    spec.discard_request("r")
    spec.process.result.assert_called_once_with(7)
    assert spec._deferred_step is None and not spec.pending


def test_staged_miss_at_model_boundary_keeps_short_publication(process_step):
    spec, batch, features = process_step
    spec.max_model_len = 13
    spec.requests["r"] = (13, {9})
    spec.process.result.return_value = ([7, 9], None)
    step = spec.submit_step(batch, features, None, features)
    assert not step.defer
    assert spec.finish_step(step).tolist() == [[7, 9, 0]]
    assert spec.scheduled_trees.draft_token_ids == [[7, 9]]


def test_publish_reuses_storage_only_after_previous_upload(process_step, monkeypatch):
    spec, _, _ = process_step
    spec._proposal_copied = None
    copied = Mock()
    monkeypatch.setattr(torch.npu, "Event", Mock(return_value=copied))
    previous = []
    copied.synchronize.side_effect = lambda: previous.append(spec._proposal_buffer.tolist())
    host = spec._proposal_buffer
    device = spec.draft_tokens
    scheduled = []
    for req, path in [("r", [0, 4, 5]), ("r", [6]), ("r", []), ("s", [7, 0])]:
        step = DraftStep(req, Chain(1, 8, path) if path else None)
        tokens = spec.finish_step(step)
        assert spec._proposal_buffer is host and tokens is device
        assert tokens.tolist() == [path + [0] * (3 - len(path))]
        scheduled.append(spec.scheduled_trees)
    assert previous == [[[0, 4, 5]], [[6, 0, 0]], [[0, 0, 0]]]
    assert copied.record.call_count == 4
    assert [s.req_ids for s in scheduled] == [["r"], ["r"], ["r"], ["s"]]
    assert [s.draft_token_ids for s in scheduled] == [[[0, 4, 5]], [[6]], [[]], [[7, 0]]]


def test_oversized_proposal_does_not_overwrite_published_tokens(process_step):
    spec, _, _ = process_step
    spec.finish_step(DraftStep("r", Chain(1, 8, [3])))
    previous = spec.scheduled_trees
    with pytest.raises(ValueError, match="draft width"):
        spec._publish_paths(["r"], [[1, 2, 3, 4]])
    assert spec.scheduled_trees is previous
    assert spec.draft_tokens.tolist() == [[3, 0, 0]]


@pytest.mark.parametrize("case", ["terminal", "ineligible", "stop", "budget"])
def test_completed_or_ineligible_request_sends_no_step(process_step, case):
    spec, batch, features = process_step
    if case == "terminal":
        spec.terminal.add("r")
    elif case == "ineligible":
        spec.requests.clear()
    else:
        spec.requests["r"] = (11, set()) if case == "budget" else (64, {5})
    step = spec.submit_step(batch, features, None)
    assert spec.finish_step(step).tolist() == [[0, 0, 0]]
    assert spec.scheduled_trees.draft_token_ids == [[]] and not spec.pending
    spec.process.request.assert_not_called()
    spec.process.result.assert_not_called()


def test_chunked_prefill_still_updates_worker_synchronously_without_drafting(process_step):
    spec, batch, features = process_step
    spec.sampled_rows = [[0, 0]]
    batch.prefill_len_np = [24]
    assert spec.propose(batch, None, None, features, None).tolist() == [[0, 0, 0]]
    assert spec.process.request.call_args.args[1] == ["r", 8, 12, 2, False, None, 64, [9], False, False]
    spec.process.result.assert_not_called()


def test_failed_worker_reply_never_publishes_stale_tokens(process_step):
    spec, batch, features = process_step
    spec.process.result.side_effect = RuntimeError("worker failed")
    step = spec.submit_step(batch, features, None)
    with pytest.raises(RuntimeError, match="worker failed"):
        spec.finish_step(step)
    assert not spec.pending and spec.draft_tokens.tolist() == [[99, 99, 99]]


@pytest.mark.parametrize("width", range(1, 16))
def test_prepared_matches_equal_serial_ranking_for_every_greedy_boundary(width):
    proposal = list(range(1, width + 1))
    for cut in range(width + 1):
        # The first branch agrees through the entire proposal. Two others
        # converge on the same suffix, with the higher score arriving last.
        suffix = proposal[1:] + [40, 41]
        branches = [
            Successor(0, 1, suffix, [0.8] * len(suffix)),
            Successor(cut, 40, [41, 42], [0.4, 0.5], [1.0, 2.0]),
            Successor(cut, 40, [43, 44], [0.8, 0.5]),
            Successor(cut, 40, [41, 42], [0.8, 0.5], [3.0, 4.0]),
            Successor(cut, 50, [], []),
            Successor(0, 1, proposal[1:cut] + [40, 45], [0.5] * (max(0, cut - 1) + 2)),
        ]
        for remaining, stops in ((64, set()), (64, {41}), (cut + 3, set())):
            candidates = ProcessCandidates(None, 1)
            candidates.rows = prepare_matches(proposal, branches, 15, remaining, stops)
            for accepted in range(width + 1):
                limit = min(15, remaining - accepted - 2)
                if limit <= 0:
                    continue  # The target handles terminal rounds before lookup.
                for token in (40, 50, 60):
                    committed = [*proposal[:accepted], token]
                    match, cuts = candidates.lookup(proposal, committed)
                    assert cuts == sorted({0, cut})
                    assert match == match_successor(proposal, committed, branches, limit, stops)


@pytest.fixture
def draft_pipe():
    target, worker = Pipe()
    with ThreadPoolExecutor(max_workers=1) as executor, target, worker:
        process = object.__new__(DraftProcess)
        process.sequence = 0
        process.connection = target
        process._prefetched = process._sending = None
        with ThreadPoolExecutor(max_workers=1) as process._sender:
            yield process, worker, executor


def test_hit_send_releases_runner_and_orders_frames(process_step, draft_pipe):
    spec, batch, features = process_step
    process, worker, _ = draft_pipe
    spec.process = process
    spec.verification_inputs = Mock()
    spec.outcomes["r"] = Chain(5, 10, [6])
    spec._feature_buffer = features
    spare = spec._spare_features = torch.empty_like(features)
    gate = Event()
    process._sender.submit(gate.wait, 2)
    try:
        step = spec.submit_step(batch, features, None, features)
        assert step.hit.tokens == [6] and not worker.poll()
        assert spec._feature_buffer is spare
        spare.zero_()
    finally:
        gate.set()
    assert process.request("score", PreparedScore("r", step.hit)) == 2
    assert receive(worker) == [1, "step", ["r", 8, 10, 2, False, 5, 64, [9], False, False]]
    assert worker.recv_bytes() == features[:2].view(torch.uint8).numpy().tobytes()
    assert receive(worker) == [2, "score", ["r", vars(step.hit)]]


def test_failed_send_stops_next_command(draft_pipe):
    process, worker, _ = draft_pipe
    process._write = Mock(side_effect=BrokenPipeError("feature frame"))
    process.send_context([], b"features")
    with pytest.raises(BrokenPipeError, match="feature frame"):
        process.request("score")
    assert not worker.poll() and process.sequence == 1


def test_score_reply_is_decoded_before_matching_and_preserves_offset_odds(process_step, draft_pipe):
    spec, batch, _ = process_step
    spec.process, worker, spec.executor = draft_pipe
    spec.policy = SimpleNamespace(draft_process=True, log_rounds=True)
    spec.capacity, spec.trace, spec.deadlines = 3, None, {}
    chain = Chain(3, 8, [4, 7])
    candidates = spec._submit_successors(batch, 0, chain, 0, 3, Event())
    spec.inflight = {"r": (chain, candidates)}
    seq, op, payload = receive(worker)
    assert op == "score"
    session = object.__new__(DraftSession)
    session.request, session.length, session.stop_at, session.stops = "r", 8, 64, {9}
    session.fixed_width = False
    session.worker = SimpleNamespace(capacity=3)
    session.graphs = Mock()
    session.graphs.successors.return_value.candidates.return_value = [
        Successor(0, 4, [5, 6, 9, 8], [0.5] * 4, [1.0, 2.0, 3.0, 4.0])
    ]
    send(worker, [seq, "ok", session.score(payload, Event())])
    # A barrier on the same executor proves the pipe was drained before verification.
    spec.executor.submit(lambda: None).result(timeout=2)
    assert not spec.process.connection.poll()
    assert spec.process.peek(seq + 1) is None
    assert spec.process.peek(seq)[1]["1:5"][0] == [6, 9]
    spec._match_ssd_verification(batch, [[2, 4, 5]])
    assert spec.process.peek(seq) is None
    assert spec.outcomes == {"r": Chain(5, 10, [6, 9], [2.0, 3.0])}


def test_expired_candidates_do_not_consume_next_blind_proposal(draft_pipe):
    process, worker, executor = draft_pipe
    process.sequence = 1
    process.prefetch(1, executor)
    assert process.peek(1) is None
    assert not worker.poll()
    assert not ProcessCandidates(process, 1).query()
    assert receive(worker) == [2, "cancel", 1]
    seq = process.request("step", ["request"], b"features")
    assert receive(worker) == [seq, "step", ["request"]]
    assert worker.recv_bytes() == b"features"
    send(worker, [1, "ok", None])
    send(worker, [seq, "ok", [[13, 42], None]])
    assert process.result(seq, timeout=1) == [[13, 42], None]


def test_terminal_score_cannot_supply_the_next_request(draft_pipe):
    process, worker, executor = draft_pipe
    process.prefetch(1, executor)
    send(worker, [1, "ok", "expired"])
    process.prefetch(2, executor)
    send(worker, [2, "ok", "current"])
    assert process.result(2, timeout=1) == "current"


@pytest.mark.parametrize("prefetch", [True, False])
def test_failure_in_async_context_update_reaches_target(draft_pipe, prefetch):
    process, worker, executor = draft_pipe
    if prefetch:
        process.prefetch(2, executor)
    send(worker, [1, "error", "invalid context"])
    with pytest.raises(RuntimeError, match="invalid context"):
        process.result(3, timeout=1)


def test_draft_session_rejects_stale_prefix_before_writing_kv():
    session = object.__new__(DraftSession)
    session.worker = SimpleNamespace(max_model_len=64)
    session.request, session.length = "current", 8
    with pytest.raises(RuntimeError, match="committed prefix"):
        session.step(["other", 8, 9, 1, False, 4, 64, [], False, False], b"xx")
    with pytest.raises(ValueError, match="feature matrix size"):
        session.step(["current", 8, 9, 1, False, 4, 64, [], False, False], b"x")


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("limit, expected", [(64, [7, 9]), (12, [7])])
def test_only_successor_scoring_trims_a_fixed_width_draft(graphs, limit, expected):
    session = object.__new__(DraftSession)
    worker = session.worker = Mock(device="cpu", max_model_len=64, num_speculative_steps=3)
    session.request, session.length = "r", 8
    session.layers, session.offsets, session.pages = [], {}, object()
    session.graphs = Mock() if graphs else None
    reply = ([7, 9, 0], [1, 2, 3])
    if graphs:
        session.graphs.fresh.return_value = reply
        score = session.graphs.successors
    else:
        worker._draft_misses.return_value = [reply]
        score = worker._draft_successors
    score.return_value = None
    payload = ["r", 8, 10, 1, False, 5, limit, [9], True, True]
    assert session.step(payload, b"abcd") == reply
    if graphs:
        session.graphs.fresh.assert_called_once_with(5, 10, 14, set())
    else:
        worker._draft_misses.assert_called_once_with([(0, 5, 10, session.pages, 14, set())])
    session.score(["r", dict(anchor=5, position=10, tokens=reply[0], log_odds=reply[1])], Event())
    assert score.call_args.args[0 if graphs else 1] == Chain(5, 10, expected, reply[1][: len(expected)])


def test_process_graph_modes_require_compatible_capture_and_refill():
    tree = DFlexTreeConfig(mode="ssd", draft_process=True)
    spec = SimpleNamespace(dflex_tree=tree, enforce_eager=False, num_speculative_tokens=15)
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        speculative_config=spec,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, cudagraph_capture_sizes=[16]
        ),
    )
    assert use_draft_graphs(config)
    tree.successor_length = 10
    with pytest.raises(ValueError, match="full-width packed refill"):
        use_draft_graphs(config)
    spec.enforce_eager = True
    assert not use_draft_graphs(config)
    config.compilation_config.cudagraph_capture_sizes = [15]
    with pytest.raises(ValueError, match="full-width target"):
        use_draft_graphs(config)
    config.model_config.enforce_eager = True
    assert not use_draft_graphs(config)


def test_short_and_full_chains_replay_and_eager_mode_remains_available():
    session = object.__new__(DraftSession)
    session.fixed_width = False
    session.worker = Mock(num_speculative_steps=3)
    session.worker._draft_successors.return_value = None
    session.graphs = Mock()
    session.graphs.successors.return_value = None
    session.request, session.length, session.pages = "req", 7, object()
    deadline = Event()
    for tokens in ([1, 2], [1, 2, 3]):
        session.score(["req", dict(anchor=4, position=7, tokens=tokens)], deadline)
    session.worker._draft_successors.assert_not_called()
    assert [args[0][0] for args in session.graphs.successors.call_args_list] == [
        Chain(4, 7, [1, 2]), Chain(4, 7, [1, 2, 3])
    ]
    session.graphs = None
    session.score(["req", dict(anchor=4, position=7, tokens=[1])], deadline)
    session.worker._draft_successors.assert_called_once_with(session.pages, Chain(4, 7, [1]), deadline)


def test_replay_updates_inputs_and_honors_stop_limits_and_cancellation():
    graphs = object.__new__(SSDDraftGraphs)
    graphs.worker = Mock(num_speculative_steps=3)
    graphs.worker._upload.side_effect = lambda values, dtype: torch.tensor(values, dtype=dtype)
    graphs.inputs = torch.zeros(5, dtype=torch.long)
    graphs.masked = torch.full((3,), 99, dtype=torch.int32)
    graphs.blind = Mock(output=torch.tensor([7, 8, 9]))
    assert graphs.fresh(6, 15, 30, {8}) == ([7, 8], None)
    assert graphs.fresh(3, 17, 19, set()) == ([7], None)
    assert graphs.masked.tolist() == [3, 99, 99]
    assert graphs.inputs[:2].tolist() == [17, 3]
    deadline = Event()
    graphs.ar, graphs.rank, graphs.refill = Mock(), Mock(), Mock()
    graphs.by_width = {3: (graphs.ar, graphs.rank, graphs.refill, None)}
    graphs.rank.run.side_effect = lambda pos: deadline.set()
    assert graphs.successors(Chain(5, 26, [4, 3, 2]), deadline) is None
    graphs.ar.run.assert_called_once_with(26)
    assert graphs.inputs.tolist() == [26, 5, 4, 3, 2]
    graphs.refill.run.assert_not_called()


@pytest.mark.parametrize("width", list(range(1, 16)))
def test_exact_replay_selects_the_same_width_for_all_stages(width):
    g = object.__new__(SSDDraftGraphs)
    g.worker = Mock(num_speculative_steps=15)
    g.worker._upload.side_effect = lambda values, dtype: torch.tensor(values, dtype=dtype)
    g.inputs = torch.full((17,), -1, dtype=torch.long)
    g.by_width = {n: (Mock(), Mock(), Mock(output=(n,)), None) for n in range(1, 16)}
    for count in (15, width, 1, width):
        g.successors(Chain(42, 19, [8] * count), Event())
        assert g.inputs[:count + 2].tolist() == [19, 42] + [8] * count
        g.worker._publish_candidates.assert_called_with(count)
    for n, stages in g.by_width.items():
        for stage in stages[:3]:
            assert stage.run.call_count == (15, width, 1, width).count(n)
    for count in (0, 16):
        with pytest.raises(ValueError):
            g.successors(Chain(42, 19, [8] * count), Event())


@pytest.mark.parametrize("mode", ["native", "ar_fusion", "ar_fusion_shared"])
def test_graph_init_builds_each_width_with_the_expected_anchor(monkeypatch, mode):
    from vllm_ascend.worker.v2.spec_decode.dflash import ssd_graph as module

    class Stage:
        def __init__(self, forward, stream, update, pool):
            assert pool is handle
            self.output = forward()

    handle = object()
    monkeypatch.setattr(module, "current_platform", SimpleNamespace(graph_pool_handle=lambda: handle))
    monkeypatch.setattr(module, "_DraftStage", Stage)
    monkeypatch.setattr(module.torch.npu, "Stream", Mock(return_value=None))
    worker = Mock(num_speculative_steps=15, device="cpu", max_model_len=32768,
                  layer_groups={}, parallel_drafting_token_id=99)
    worker.policy = DFlexTreeConfig(mode="ssd", draft_process=True)
    def forward(ids, positions, attention, *args, **kwargs):
        states = torch.ones(len(ids), 32)
        if kwargs.get("fuse_ar"):
            assert not attention.capture_ar
            return states, positions.clone()
        if attention.capture_ar:
            attention.saved["native"] = positions
        return states

    worker.model.model.dflex_prefix_mode = mode
    worker.model.model.project_ar_prefix.side_effect = lambda x, pos: {"fused": x}
    worker._draft_forward.side_effect = forward
    worker.model.compute_logits.side_effect = lambda hidden: hidden
    worker._refill_tensors.side_effect = lambda pos, plan, meta: (len(plan.ids), len(plan.cuts))
    graphs = SSDDraftGraphs(worker, Mock())
    assert graphs.masked.tolist() == [1] + [99] * 14
    assert set(graphs.by_width) == set(range(1, 16))
    assert worker.model.model.project_ar_prefix.call_count == (0 if mode == "native" else 15)
    for w, (ar, rank, refill, causal) in graphs.by_width.items():
        key = "native" if mode == "native" else "fused"
        assert set(ar.output[1]) == {key}
        assert ar.output[1][key].tolist() == list(range(1, w + 2))
        assert ar.output[0].shape == (w + 1, 32)
        assert causal.shape == (w + 1, w + 1)
        assert refill.output == (w + 1, min(2, w + 1) * worker.policy.num_correction_candidates)
