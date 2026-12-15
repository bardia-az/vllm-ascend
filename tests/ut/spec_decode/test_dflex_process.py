# SPDX-License-Identifier: Apache-2.0
from multiprocessing import Pipe
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.config.speculative import DFlexTreeConfig

from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_ipc import DraftProcess, receive, send
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_speculator import ProcessCandidates, use_draft_graphs
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_worker import DraftSession
from vllm_ascend.worker.v2.spec_decode.dflash.ssd_graph import SSDDraftGraphs
from vllm_ascend.worker.v2.spec_decode.dflash.ssd_speculator import Chain


def test_expired_candidates_do_not_consume_next_blind_proposal():
    target, worker = Pipe()
    with target, worker:
        process = object.__new__(DraftProcess)
        process.sequence = 1
        process.connection = target
        assert not ProcessCandidates(process, 1).query()
        assert receive(worker) == [2, "cancel", 1]
        seq = process.request("step", ["request"], b"features")
        assert receive(worker) == [seq, "step", ["request"]]
        assert worker.recv_bytes() == b"features"
        send(worker, [1, "ok", []])
        send(worker, [seq, "ok", [[13, 42], None]])
        assert process.result(seq, timeout=1) == [[13, 42], None]


def test_failure_in_async_context_update_reaches_target():
    target, worker = Pipe()
    with target, worker:
        process = object.__new__(DraftProcess)
        process.connection = target
        send(worker, [1, "error", "invalid context"])
        with pytest.raises(RuntimeError, match="invalid context"):
            process.result(2, timeout=1)


def test_draft_session_rejects_stale_prefix_before_writing_kv():
    session = object.__new__(DraftSession)
    session.worker = SimpleNamespace(max_model_len=64)
    session.request, session.length = "current", 8
    with pytest.raises(RuntimeError, match="committed prefix"):
        session.step(["other", 8, 9, 1, False, 4, 64, [], False], b"xx")
    with pytest.raises(ValueError, match="feature matrix size"):
        session.step(["current", 8, 9, 1, False, 4, 64, [], False], b"x")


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


def test_short_chain_uses_eager_scoring_and_full_chain_replays():
    session = object.__new__(DraftSession)
    session.worker = Mock(num_speculative_steps=3)
    session.worker._draft_successors.return_value = None
    session.graphs = Mock()
    session.graphs.successors.return_value = None
    session.request, session.length, session.pages = "req", 7, object()
    deadline = Event()
    for tokens in ([1, 2], [1, 2, 3]):
        session.score(["req", dict(anchor=4, position=7, tokens=tokens)], deadline)
    session.worker._draft_successors.assert_called_once_with(session.pages, Chain(4, 7, [1, 2]), deadline)
    session.graphs.successors.assert_called_once_with(Chain(4, 7, [1, 2, 3]), deadline)


def test_replay_updates_inputs_and_honors_stop_limits_and_cancellation():
    graphs = object.__new__(SSDDraftGraphs)
    graphs.worker = Mock()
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
    graphs.rank.run.side_effect = lambda pos: deadline.set()
    assert graphs.successors(Chain(5, 26, [4, 3, 2]), deadline) is None
    graphs.ar.run.assert_called_once_with(26)
    assert graphs.inputs.tolist() == [26, 5, 4, 3, 2]
    graphs.refill.run.assert_not_called()
