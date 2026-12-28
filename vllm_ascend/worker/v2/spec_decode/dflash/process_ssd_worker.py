# SPDX-License-Identifier: Apache-2.0
"""Persistent DFlex draft process for single-sequence SSD serving."""

import os
import sys
from multiprocessing.connection import Connection
from threading import Event
from types import SimpleNamespace

import torch
from vllm.forward_context import isolated_forward_context
from vllm.v1.spec_decode.dflex_ssd import match_successor
from vllm.v1.spec_decode.dflex_tree import truncate_at_stop
from vllm.v1.worker.workspace import use_workspace_lane

from .process_ssd_ipc import receive, send
from .split_ssd_speculator import DraftPages
from .ssd_speculator import Chain


def prepare_matches(proposal, branches, capacity, remaining, stops):
    """Rank branches for each reachable greedy rejection or full-block bonus."""
    groups = {}
    cuts = set()
    for branch in branches:
        cuts.add(branch.cut)
        # The correction can repeat the original token. Walk through any
        # additional accepted tokens to find the actual verifier boundary.
        for accepted, token in enumerate((branch.correction, *branch.tokens), branch.cut):
            if accepted == len(proposal) or token != proposal[accepted]:
                groups.setdefault((accepted, token), []).append(branch)
                break

    matches = {}
    for (accepted, token), rows in groups.items():
        committed = [*proposal[:accepted], token]
        limit = min(capacity, remaining - len(committed) - 1)
        match = match_successor(proposal, committed, rows, limit, stops)
        # JSON object keys must be strings. Keep the scores on this worker.
        matches[f"{accepted}:{token}"] = [match.tokens, match.hits, match.reason, match.cut, match.log_odds]
    return sorted(cuts), matches


class DraftSession:
    repair_width: int | None = None

    def __init__(self, worker, *, draft_graphs=False, repair=None):
        self.worker = worker
        self.graphs = None
        self.fixed_width = False
        self.request = None
        self.length = 0
        self.pages = DraftPages({})
        self.layers = worker.model.get_draft_kv_cache_layer_names()
        self.offsets = {}
        worker._blind_metadata = {name: SimpleNamespace() for name in worker.layer_groups}
        worker.private_rope_cache = worker.model.model.layers[0].self_attn.rotary_emb.cos_sin_cache.to(worker.device)
        for layer in worker.model.model._attn_layers:
            gid = worker.layer_groups[layer.layer_name]
            blocks = worker._num_kernel_pages(gid, worker.max_model_len)
            if any(cache.shape[0] <= blocks for cache in layer.kv_cache):
                raise ValueError("Insufficient SSD draft KV pages for max_model_len; increase kv_cache_memory_bytes")
            if gid not in self.pages.device:
                # Page 0 is reserved. No other live sequence uses these private pages.
                self.pages.device[gid] = torch.arange(1, blocks + 1, device=worker.device, dtype=torch.int32)[None, :]
                self.offsets[gid] = worker.block_tables.kernel_block_sizes[gid]
        worker.side.wait_stream(torch.npu.current_stream(worker.device))
        if repair is not None:
            from vllm.config.speculative import DFlexTreeConfig

            from .repair_draft import RepairDraft

            with torch.inference_mode(), torch.npu.device(worker.device), torch.npu.stream(worker.side):
                with isolated_forward_context(), use_workspace_lane(1):
                    self.graphs = RepairDraft(worker, self.pages, DFlexTreeConfig(**repair), draft_graphs)
                    self.repair_width = self.graphs.fresh_width
        elif draft_graphs:
            from .ssd_graph import SSDDraftGraphs

            with torch.inference_mode(), torch.npu.device(worker.device), torch.npu.stream(worker.side):
                with isolated_forward_context(), use_workspace_lane(1):
                    self.graphs = SSDDraftGraphs(worker, self.pages)

    def step(self, payload, raw):
        req, old, end, cols, combine, anchor, stop_at, stops, blind, fixed_width = payload
        if old == 0:
            self.request, self.length = req, 0
        if req != self.request or old != self.length or not old < end <= self.worker.max_model_len:
            raise RuntimeError("DFlex draft context does not match the target's committed prefix")
        if len(raw) != (end - old) * cols * 2:
            raise ValueError("Invalid BF16 SSD feature matrix size")
        w = self.worker
        if not (self.repair_width and combine and self.graphs.update_context(old, end, cols, raw)):
            features = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(end - old, cols).to(w.device)
            pos = torch.arange(old, end, dtype=torch.long, device=w.device)
            slots = {gid: (pos + offset).int() for gid, offset in self.offsets.items()}
            layer_slots = [slots[w.layer_groups[name]] for name in self.layers]
            hidden = w.model.combine_hidden_states(features) if combine else features
            w.model.precompute_and_store_context_kv(hidden, pos, layer_slots)
        self.length = end
        self.stop_at, self.stops = stop_at, set(stops)
        self.fixed_width = fixed_width
        if blind:
            # A predicted stop is tentative. Return the entire block for the
            # target to verify, retaining the actual limits for SSD scoring.
            width = self.repair_width or w.num_speculative_steps
            draft_end = end + 1 + width if fixed_width else stop_at
            if self.repair_width:
                draft_end = min(draft_end, stop_at, w.max_model_len)
            draft_stops = set() if fixed_width else self.stops
            if self.graphs is not None:
                return self.graphs.fresh(anchor, end, draft_end, draft_stops)
            (proposal,) = w._draft_misses([(0, anchor, end, self.pages, draft_end, draft_stops)])
            return proposal
        return None

    def score(self, payload, deadline):
        if len(payload) == 4:
            req, position, tokens, parents = payload
            if req != self.request or position != self.length:
                raise RuntimeError("DFlex tree scoring received stale draft context")
            return self.graphs.prepare(position, tokens, parents, self.stops, deadline)
        req, values = payload
        chain = Chain(**values)
        if req != self.request or chain.position != self.length:
            raise RuntimeError("DFlex successor scoring received stale draft context")
        if self.fixed_width:
            # Preserve the original branch ranking if the target rejects a
            # predicted stop or an earlier token. A committed stop terminates.
            chain.tokens = truncate_at_stop(chain.tokens[: self.stop_at - chain.position - 1], self.stops)
            if chain.log_odds is not None:
                chain.log_odds = chain.log_odds[: len(chain.tokens)]
        if self.graphs is not None:
            batch = self.graphs.successors(chain, deadline)
        else:
            batch = self.worker._draft_successors(self.pages, chain, deadline)
        if batch is None:
            return None
        batch.ready.synchronize()
        if deadline.is_set():
            return None
        return prepare_matches(
            chain.tokens, batch.candidates(), self.worker.capacity, self.stop_at - chain.position, self.stops
        )


def serve(wrapper, connection, draft_graphs, repair=None):
    worker = wrapper.model_runner.speculator
    session = DraftSession(worker, draft_graphs=draft_graphs, repair=repair)
    send(
        connection,
        [0, "ok", dict(pid=os.getpid(), device=torch.npu.current_device(), cpus=sorted(os.sched_getaffinity(0)))],
    )
    pending = {}

    def execute(seq, op, payload, extra):
        try:
            if op == "score":
                send(connection, [seq, "ok", session.score(payload, extra)])
            else:
                proposal = session.step(payload, extra)
                if proposal is not None:
                    send(connection, [seq, "ok", proposal])
        except Exception as exc:
            send(connection, [seq, "error", repr(exc)])
            raise

    try:
        while True:
            seq, op, payload = receive(connection)
            if op == "shutdown":
                return seq
            if op == "cancel":
                if payload in pending:
                    pending[payload][0].set()
                continue
            for key in list(pending):
                if pending[key][1].done():
                    pending.pop(key)[1].result()
            if op == "step":
                extra = connection.recv_bytes()
            elif op == "score":
                extra = Event()
            else:
                raise ValueError(f"Unknown SSD draft command {op}")
            future = worker._submit(execute, seq, op, payload, extra)
            if op == "score":
                pending[seq] = extra, future
    finally:
        for deadline, _ in pending.values():
            deadline.set()
        for future in worker.submissions:
            future.result()


def main():
    from vllm import LLM

    with Connection(int(sys.argv[1])) as connection:
        args, draft_graphs, repair = receive(connection)
        try:
            engine = LLM(**args)
            try:
                # UniProcExecutor calls serve in this process with its initialized worker.
                with torch.inference_mode():
                    (seq,) = engine.collective_rpc(serve, args=(connection, draft_graphs, repair))
            finally:
                engine.llm_engine.engine_core.shutdown()
                del engine
            send(connection, [seq, "ok", None])
        except (EOFError, BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            send(connection, [0, "error", repr(exc)])
            raise


if __name__ == "__main__":
    main()
