# SPDX-License-Identifier: Apache-2.0
from multiprocessing import Pipe
from types import SimpleNamespace

import pytest

from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_ipc import DraftProcess, receive, send
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_speculator import ProcessCandidates
from vllm_ascend.worker.v2.spec_decode.dflash.process_ssd_worker import DraftSession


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
