# SPDX-License-Identifier: Apache-2.0
"""Exact-width DFlex graph capture in the dedicated Ascend SSD process."""

import torch
import torch_npu
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.model_executor.offloader.base import get_offloader
from vllm.v1.spec_decode.dflex_tree import truncate_at_stop

from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph, get_capture_resource, register_task

from .ssd_speculator import RefillPlan, score_boundaries
from .tree_attention import TreeAttention, TreeSegment


class _PrefixLength:
    def resolve(self, position: int) -> dict:
        return {"actual_seq_lengths_kv": [position]}


def capture_prefix_attention(query, key, value, **kwargs):
    """Bind the full private page table once and update its valid length per replay."""
    args = dict(query=query, key=key, value=value, actual_seq_lengths_kv=[1], **kwargs)
    workspace = get_capture_resource(
        ("ssd_prefix", query.shape, key.shape, query.dtype),
        lambda: torch_npu._npu_fused_infer_attention_score_get_max_workspace(**args),
    )
    output = torch.empty_like(query)
    lse = torch.empty((*query.shape[:2], 1), device=query.device, dtype=torch.float32)
    register_task(
        torch_npu.npu_fused_infer_attention_score.out,
        dict(**args, workspace=workspace, out=[output, lse]),
        _PrefixLength(),
    )
    return output, lse


class _DraftStage:
    """Capture one stage, retaining its outputs as inputs to later stages."""

    def __init__(self, forward, stream, update_stream, pool):
        self.graph = UpdatableGraph()
        self.stream = stream
        self.update_stream = update_stream
        forward()
        stream.synchronize()
        get_offloader().sync_prev_onload()
        with torch.npu.graph(self.graph, stream=stream, pool=pool):
            self.output = forward()
            get_offloader().join_after_forward()
        # Capture itself does not populate the buffers for the next stage.
        self.run(1)
        stream.synchronize()

    def run(self, position: int) -> None:
        if not self.graph.tasks:
            self.graph.replay()
            return
        tasks = self.graph.resolve_tasks(ContextSource(position))
        self.update_stream.wait_stream(self.stream)
        self.graph.replay()
        self.graph.update(self.update_stream, tasks)


class SSDDraftGraphs:
    """Replay a single request on the session's ordered draft stream."""

    def __init__(self, worker, pages):
        self.worker = worker
        width = worker.num_speculative_steps
        device = worker.device
        update_stream = torch.npu.Stream(device=device)
        # One stable allocation holds the committed length, anchor and proposals.
        # Host-side attention metadata receives the same length via ContextSource.
        self.inputs = torch.ones(width + 2, dtype=torch.long, device=device)
        position = self.inputs[:1]
        tables = {name: pages.device[gid] for name, gid in worker.layer_groups.items()}
        metadata = worker._blind_metadata
        self.masked = torch.full((width,), worker.parallel_drafting_token_id, dtype=torch.int32, device=device)
        self.masked[:1].copy_(self.inputs[1:2])
        # These tensors are allocated outside the graph pools. Keep their
        # storage alive even after the capture closures go out of scope.
        self.offsets = torch.arange(width + 1, device=device)
        self.causal = torch.ones((width, width), device=device, dtype=torch.bool).tril()

        def fresh():
            positions = (self.offsets[:width] + position).clamp_max(worker.max_model_len - 1)
            attention = TreeAttention([TreeSegment(0, 0, width, position, self.causal)], block_tables=tables)
            hidden = worker._draft_forward(self.masked, positions, attention, metadata, private_rope=True)
            return worker.model.compute_logits(hidden).argmax(-1)

        # All stages execute on one ordered draft stream. Keep the outputs
        # alive and reuse transient workspace instead of reserving 46 pools.
        self.pool = current_platform.graph_pool_handle()
        self.blind = _DraftStage(fresh, worker.side, update_stream, self.pool)
        self.by_width = {}
        for count in range(width, 0, -1):
            self.by_width[count] = self._capture_chain(count, tables, metadata, update_stream)
        logger.info("Captured DFlex SSD fresh graph and exact AR, rank and refill graphs for widths 1..%d", width)

    def _capture_chain(self, width, tables, metadata, update_stream):
        # No padded rows. Match the eager AR length, bonus row, rank fan-out
        # and packed attention shape even for a one-token suffix.
        worker = self.worker
        position = self.inputs[:1]
        ids = self.inputs[1 : width + 2]
        offsets = self.offsets[: width + 1]
        causal = torch.ones((width + 1, width + 1), device=worker.device, dtype=torch.bool).tril()

        def score():
            attention = TreeAttention(
                [TreeSegment(0, 0, width + 1, position, causal)], capture_ar=True, block_tables=tables
            )
            hidden = worker._draft_forward(ids, offsets + position, attention, metadata, private_rope=True)
            return worker.model.compute_logits(hidden), attention.saved

        def rank():
            return score_boundaries(ar.output[0], ids[1:], worker.policy, None)

        def refill():
            plan = RefillPlan(*ranked.output, ids, ar.output[1], tables)
            return worker._refill_tensors(position, plan, metadata)

        ar = _DraftStage(score, worker.side, update_stream, self.pool)
        ranked = _DraftStage(rank, worker.side, update_stream, self.pool)
        packed = _DraftStage(refill, worker.side, update_stream, self.pool)
        # Keep the captured mask allocation alive alongside the three graphs.
        return ar, ranked, packed, causal

    def fresh(self, anchor, position, stop_at, stops):
        self.inputs[:2].copy_(self.worker._upload([position, anchor], torch.long))
        self.masked[:1].copy_(self.inputs[1:2])
        self.blind.run(position)
        row = self.blind.output.tolist()
        return truncate_at_stop(row[:stop_at - position - 1], stops), None

    def successors(self, chain, deadline):
        if not self.worker._wait_for_refill_slot(deadline):
            return None
        width = len(chain.tokens)
        if width not in self.by_width:
            raise ValueError("SSD graph requires a nonempty chain within the captured range")
        ar, ranked, packed, _ = self.by_width[width]
        data = self.worker._upload([chain.position, chain.anchor, *chain.tokens], torch.long)
        self.inputs[: width + 2].copy_(data)
        ar.run(chain.position)
        ranked.run(chain.position)
        if deadline.is_set():
            return None
        packed.run(chain.position)
        return self.worker._publish_candidates(*packed.output)
