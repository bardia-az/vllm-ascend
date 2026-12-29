# SPDX-License-Identifier: Apache-2.0
"""Verify a packed tree while the SSD worker prepares the next trees."""

from array import array
from collections import Counter

import torch
from vllm.logger import logger
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.spec_decode.dflex_repair import RequestHistory, chain, committed_exit, unpack_tree

from .process_ssd_speculator import ProcessDFlexSSDSpeculator, TreeProposal
from .tree_attention import PagedTreeMask, TreeAttention, TreeSegment
from .tree_speculator import DFlexTreeSpeculator


class RepairSamplerGraph:
    """Replay the ordinary greedy rejection sampler on one prepared tree.

    Only full-width batches with stable input buffers can replay. Feature
    staging waits for the sampled output copy before another step starts,
    so graph outputs cannot be overwritten while the host reads them.
    """

    def __init__(self, spec, rejection):
        self.spec = spec
        self.rejection = rejection
        self.graph = None

    def eligible(self, batch, logits, drafts):
        from vllm.v1.worker.gpu.sample.sampler import Sampler
        from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS

        spec = self.spec
        sampler = self.rejection.sampler
        return (
            bool(spec.active) and spec._stage_commit
            and getattr(batch, "repair_tables", None) is not None
            and batch.num_tokens == spec.capacity + 1 == logits.shape[0]
            and batch.num_reqs == 1 and batch.idx_mapping_np[0] == 0
            and drafts is None
            and type(sampler) is Sampler and not sampler.compute_nans
            and sampler.trace_replay_state is None and not sampler.thinking_budget_state.enabled
            and not sampler.needs_logits_processing[0]
            and sampler.sampling_states.temperature.np[0] == 0
            and sampler.sampling_states.max_num_logprobs(batch.idx_mapping_np) == NO_LOGPROBS
            and self.rejection.watermark_key is None and self.rejection.synthetic_conditional_rates is None
            and not self.rejection.use_block_verification and not self.rejection.enable_adaptive_verification
        )

    def _capture(self, batch, logits, inputs):
        # The runner rotates UVA buffers across requests. Point a private
        # sampler view at fixed allocations and refresh them each replay.
        from copy import copy

        self.logits = torch.empty_like(logits)
        self.logits.copy_(logits)
        self.inputs = [src.clone() for src in inputs]
        run = copy(self.rejection)
        sampler = run.sampler = copy(self.rejection.sampler)
        state = sampler.sampling_states = copy(sampler.sampling_states)
        sampler.req_states = copy(sampler.req_states)
        state.temperature = copy(state.temperature)
        state.seeds = copy(state.seeds)
        sampler.req_states.prefill_len = copy(sampler.req_states.prefill_len)
        state.temperature.gpu, state.seeds.gpu, sampler.req_states.prefill_len.gpu = self.inputs

        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream(device=self.spec.device)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            run(self.logits, batch, None)
        stream.synchronize()
        with torch.npu.graph(graph, stream=stream):
            self.result = run(self.logits, batch, None)
        self.graph = graph

    def __call__(self, logits, batch, drafts):
        if not self.eligible(batch, logits, drafts):
            return self.rejection(logits, batch, drafts)

        fields = (
            batch.input_ids, batch.positions, batch.logits_indices, batch.idx_mapping,
            batch.expanded_idx_mapping, batch.expanded_local_pos, batch.cu_num_logits, batch.seq_lens,
        )
        key = (logits.shape, logits.dtype, tuple(t.data_ptr() for t in fields))
        sampler = self.rejection.sampler
        state = sampler.sampling_states
        inputs = (state.temperature.gpu, state.seeds.gpu, sampler.req_states.prefill_len.gpu)
        if self.graph is None:
            self.fields = fields  # Keep every captured input address alive.
            self.key = key
            self._capture(batch, logits, inputs)
        elif self.key != key:
            return self.rejection(logits, batch, drafts)
        else:
            self.logits.copy_(logits)
            for dst, src in zip(self.inputs, inputs, strict=True):
                dst.copy_(src, non_blocking=True)
        self.graph.replay()
        self.spec.repair_stats["sample_replay"] += 1
        return self.result


class RepairGraphInputs:
    """Stable mask, slots and page table for a single exact-width target graph."""

    def __init__(self, rows, meta, max_length, *, page_replay=False, fused=False):
        self.rows = rows
        self.replays = 0
        self.slots = torch.full_like(meta.slot_mapping[:rows], -1)
        self.table = torch.zeros_like(meta.block_tables[:1])
        self.mask = PagedTreeMask(rows, max_length, self.slots.device, page_replay=page_replay, fused=fused)
        segment = TreeSegment(0, 0, rows, self.slots[:1])
        self.attention = TreeAttention([segment], write_target=True, block_tables={})
        self.attention.paged_mask = self.mask
        self.commit_plan = []

    def attach(self, metadata):
        # A new capture may bind different live caches to this width.
        self.commit_plan.clear()
        self.mask.last_update = None
        for name, meta in metadata.items():
            self.attention.block_tables[name] = self.table
            meta.slot_mapping = self.slots
            meta.dflex_tree = self.attention

    def stage(self, metadata):
        meta = next(iter(metadata.values()))
        tree = meta.dflex_tree
        if tree is None:
            # A dummy replay never commits KV.
            self.slots.fill_(-1)
            return 1
        (segment,) = tree.segments
        if segment.end - segment.start != self.rows or segment.context <= 0:
            raise RuntimeError("Unexpected DFlex repair replay layout")
        self.mask.stage(segment.context, segment.visible)
        self.slots.copy_(meta.slot_mapping[: self.rows])
        self.table.copy_(meta.block_tables[:1])
        # Python attention does not execute during replay. The commit must
        # operate on the layers and exact slot map that the graph wrote.
        tree.target_layers = self.attention.target_layers
        tree.graph_plan = self.commit_plan
        self.replays += 1
        return self.mask.graph_context(segment.context)


class RepairTreeSpeculator(ProcessDFlexSSDSpeculator):
    paged_verification = True
    _stage_commit = False
    _pending_commit = False
    _path_parents = None
    _device_selection = False
    _published = None

    def stage_ssd_features(self, batch, last_hidden_states, aux_hidden_states, copy_stream):
        staged = super().stage_ssd_features(batch, last_hidden_states, aux_hidden_states, copy_stream)
        self._stage_commit = staged is not None and self.policy.repair.overlap_commit
        return staged

    def _enqueue_commit(self):
        # Only the single-request, dedicated-process path stages features.
        # All target KV writes and indices precede this fork. Sampling reads
        # logits, token IDs and positions, never the compacted KV.
        self.side.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.side):
            self._pending_commit = True
            for t in self.gather:
                t.record_stream(self.side)
            self.target_attention.commit(*self.gather)
        self.repair_stats["overlapped_commits"] += 1

    def _join_commit(self):
        if self._pending_commit:
            torch.npu.current_stream().wait_stream(self.side)
            self._pending_commit = False

    def fence_cache_access(self):
        self._join_commit()
        super().fence_cache_access()

    def observe_ssd_output(self, batch, output):
        try:
            super().observe_ssd_output(batch, output)
        finally:
            self._stage_commit = False
            self._join_commit()

    def select_target_path(self, batch, logits):
        if not self.active:
            return
        (_, start, count, tree), = self.active
        end, stops = self.requests[batch.req_ids[0]]
        if (
            self._stage_commit and self._path_parents is not None and not stops
            and int(batch.num_computed_tokens_np[0]) + count < end
            and start == int(batch.cu_num_logits_np[0]) == 0
            and count == logits.shape[0] == batch.input_ids.numel() == batch.positions.numel()
            and batch.input_ids.is_contiguous() and batch.positions.is_contiguous()
        ):
            from vllm_ascend.ops.triton.dflex_tree_commit import select_path

            (segment,) = self.target_attention.segments
            source, ids, positions = select_path(
                logits.argmax(-1), self._path_parents, segment.visible,
                batch.input_ids, batch.positions, logits.shape[-1],
            )
            # Scratch in commit() makes the gather safe even when a source
            # is also a destination. Rows after the path keep their places.
            self.gather = self._row_numbers, source
            self._enqueue_commit()
            logits.copy_(logits.index_select(0, source))
            batch.input_ids.copy_(ids)
            batch.positions.copy_(positions)
            self._device_selection = True
            self.repair_stats["device_paths"] += 1
            return
        # A straight chain is already in sampler order. Keep terminal
        # handling when an accepted last slot would add an unused bonus.
        if int(batch.num_computed_tokens_np[0]) + count >= end or tree.depths[-1] != count - 1:
            DFlexTreeSpeculator.select_target_path(self, batch, logits)

    def __init__(self, config, device):
        super().__init__(config, device)
        if self.capacity + 1 > min(self.max_num_tokens, self.max_model_len):
            raise ValueError("DFlex repair tree exceeds the target token or context budget")
        self.repair_graphs = {}
        self.repair_stats = Counter()
        self.feature_capacity = self.capacity
        self.histories = {}
        self.committed_path = None
        self.prepared_score = None
        k = min(self.policy.repair.fresh_topk, self.vocab_size)
        self.fresh_width = self.capacity if k > 1 else self.num_speculative_steps
        # A stop-free marginal tree can fill every scheduled slot, even
        # when a softmax underflows. Keep the synchronous path otherwise.
        self.defer_repair = not self.policy.repair.fresh_repairs and (
            k == 1 or self.capacity <= sum(k**i for i in range(1, self.num_speculative_steps + 1))
        )
        self.proposals = self.draft_tokens.new_zeros((1, self.capacity))
        self._row_numbers = torch.arange(self.capacity + 1, device=device)
        self._draft_placeholders = torch.full_like(self.proposals, -1)
        self.causal = torch.ones(
            (self.capacity + 1, self.capacity + 1), device=device, dtype=torch.bool
        ).tril()

    def verification_layout(self, tree, context, dtype):
        rows = len(tree.tokens)
        if tree.depths[-1] == rows - 1:
            # A path to the final row at depth rows-1 visits every node.
            return self.causal[:rows, :rows], None
        # Copy one packed header and ancestor matrix, without a separate
        # blocking host-to-device transfer for each small tensor.
        data = bytearray(array("q", (context + d for d in tree.depths)).tobytes())
        split = len(data)
        device_path = getattr(self.policy.repair, "device_path", False) and rows == self.capacity + 1 and rows <= 64
        if device_path:
            data.extend(array("q", [0, *tree.parents[1:]]).tobytes())
        offset = len(data)
        data.extend(bytes(rows * rows))
        for i in range(rows):
            for j in tree.path(i):
                data[offset + rows * i + j] = 1
        buf = self._upload(torch.frombuffer(data, dtype=torch.uint8), torch.uint8)
        if device_path:
            self._path_parents = buf[split:offset].view(torch.long)
        return buf[offset:].view(torch.bool).view(rows, rows), buf[:split].view(torch.long).to(dtype)

    def set_attn(self, *args, **kwargs):
        super().set_attn(*args, **kwargs)
        if len(self.kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("DFlex repair requires a single full-attention KV group")

    def capture_repair_attention(self, metadata, rows):
        if rows not in self.repair_graphs:
            self.repair_graphs[rows] = RepairGraphInputs(
                rows, next(iter(metadata.values())), self.max_model_len,
                page_replay=self.policy.repair.page_replay, fused=self.policy.repair.fused_inputs,
            )
        self.repair_graphs[rows].attach(metadata)

    def _score(self, req, position, tree):
        seq = self.process.request("score", [req, position, tree.tokens, tree.parents])
        self.process.prefetch(seq, self.executor)
        return seq

    def _take_score(self, req, proposal, width):
        prepared = self.prepared_score
        if prepared is None:
            return None
        self.prepared_score = None
        owner, original, seq = prepared
        if req == owner and original is proposal and width + 1 == len(original.tree.tokens):
            return seq
        # A partial schedule changes the set of missing edges. Drain the
        # ordered reply before submitting the actual tree or another request.
        self.process.request("cancel", seq)
        self.process.result(seq)
        return None

    def register_request(self, request):
        super().register_request(request)
        policy = self.policy.repair
        if policy.lookup_tokens and request.req_id in self.requests and request.prompt_token_ids is not None:
            self.histories[request.req_id] = RequestHistory(request.prompt_token_ids, policy.lookup_min)

    def discard_request(self, req_id):
        self._published = None
        if self.policy.repair.lookup_tokens:
            self.histories.pop(req_id, None)
        if self.prepared_score is not None and self.prepared_score[0] == req_id:
            self._take_score(req_id, None, 0)
        super().discard_request(req_id)

    def _extend_tree(self, req, proposal):
        if not self.policy.repair.lookup_tokens or req not in self.histories:
            return proposal
        end, stops = self.requests[req]
        capacity = min(self.capacity, end - proposal.position - 1)
        tree = self.histories[req].graft(
            proposal.tree, proposal.position, capacity, self.policy.repair.lookup_tokens, stops
        )
        if tree is not proposal.tree:
            self.repair_stats["history_grafts"] += 1
        return TreeProposal(proposal.position, tree)

    def _deferred_width(self, position, stop_at, stops, staged_features):
        if not self.defer_repair:
            return 0
        if stops:
            # No placeholder can shrink after scheduling. Bound the number
            # of legal edges assuming every stop is in every marginal.
            policy = self.policy.repair
            choices = min(policy.fresh_topk, self.vocab_size) - len(stops)
            if not policy.overlap_lookup or choices < 2:
                return 0
            if self.capacity > sum(choices**i for i in range(1, self.num_speculative_steps + 1)):
                return 0
        if position + 1 >= min(stop_at, self.max_model_len):
            return 0
        # Siblings need KV slots, but only a single path spends output tokens.
        limit = self.max_model_len if self.policy.repair.full_verify_width and not stops else stop_at
        available = min(limit, self.max_model_len) - position - 1
        if self.policy.repair.fresh_topk > 1:
            return min(self.fresh_width, max(0, available))
        return self.fresh_width if available >= self.fresh_width else 0

    def _complete_deferred_tree(self, step, batch):
        width = batch.num_draft_tokens
        reserved = step.reserved or self.fresh_width
        start, end = map(int, batch.query_start_loc_np[:2])
        if (
            batch.req_ids != [step.req]
            or int(batch.num_computed_tokens_np[0]) != step.position
            or not 0 <= width <= reserved
            or end - start != width + 1
        ):
            raise RuntimeError("Deferred repair tree does not match the scheduled prefix")
        self._deferred_step = None
        reply = self.process.result(step.fresh_seq)
        # DraftProcess.result drains the preceding prefetched score and
        # propagates its errors before consuming the ordered step reply.
        if len(reply) == 3:
            tokens, parents, outcome = reply
            if not self.policy.repair.overlap_lookup or outcome not in (
                "hits", "miss_row", "miss_token", "short_successor",
            ):
                raise RuntimeError("Unexpected deferred DFlex outcome")
            self.repair_stats[outcome] += 1
        else:
            tokens, parents = reply
        if len(tokens) != reserved or parents is None:
            raise RuntimeError("Invalid deferred repair tree size")
        tree = unpack_tree([step.anchor, *tokens], parents, self.capacity, self.vocab_size)
        if width:
            proposal = self._extend_tree(step.req, TreeProposal(step.position, tree))
            ids = proposal.tree.tokens[1 : width + 1]
            batch.input_ids[start + 1 : end].copy_(self._upload(ids, batch.input_ids.dtype))
            self.pending[step.req] = proposal

    def prepare_tree_verification(self, batch, metadata):
        (req,) = batch.req_ids
        self.committed_path = None
        self._device_selection = False
        self._path_parents = None
        if self._deferred_step is not None and self.policy.repair.fresh_topk > 1:
            self._complete_deferred_tree(self._deferred_step, batch)
        elif self._deferred_step is not None:
            # Fill scheduled slots on the target stream, before both the
            # model and rejection sampler consume batch.input_ids.
            self._complete_deferred_step(self._deferred_step, batch)
            if batch.num_draft_tokens:
                fresh = self.pending[req]
                self.pending[req] = TreeProposal(fresh.position, chain(fresh.anchor, fresh.tokens, ()))
        proposal = self.pending.pop(req, None)
        width = batch.num_draft_tokens
        seq = self._take_score(req, proposal, width)
        if width:
            position = int(batch.num_computed_tokens_np[0])
            if proposal is None or position != proposal.position or width >= len(proposal.tree.tokens):
                raise RuntimeError("DFlex repair schedule disagrees with pending tree")
            # Scheduling may trim a suffix. Rank only actually verified edges.
            rows = width + 1
            tree = proposal.tree
            if rows != len(tree.tokens):
                tree = unpack_tree(tree.tokens[:rows], tree.parents[:rows], self.capacity, self.vocab_size)
            if seq is None:
                seq = self._score(req, position, tree)
            self.inflight[req] = tree, seq
            self.pending[req] = tree
            self.repair_stats["verifications"] += 1
            self.repair_stats["branching_trees"] += int(any(len(c) > 1 for c in tree.children))
            self.repair_stats["proposed_rows"] += width
        DFlexTreeSpeculator.prepare_tree_verification(self, batch, metadata)
        if width and not self.repair_graphs:
            (segment,) = self.target_attention.segments
            mask = PagedTreeMask(rows, segment.context + rows, self.device)
            mask.stage(segment.context, segment.visible)
            self.target_attention.paged_mask = mask

    def _match_ssd_verification(self, batch, rows):
        (req,) = batch.req_ids
        (row,) = rows
        count = row[0]
        tree, seq = self.inflight.pop(req)
        if not 1 <= count <= len(tree.tokens):
            raise RuntimeError("Invalid DFlex tree acceptance count")
        emitted = row[1 : count + 1]
        position = int(batch.num_computed_tokens_np[0]) + count
        end, stops = self.requests[req]
        terminal = position + 1 >= end or emitted[-1] in stops
        if terminal or self.policy.repair.late == "chain":
            # A cancellation is a stage-boundary deadline, never a kernel abort.
            self.process.request("cancel", seq)
        # Stop-free deferred tails live only in the worker, even for a ready
        # score. The committed features can also travel via the blocking copy.
        lazy = self.policy.repair.lazy_tail_trees and not stops
        if (
            self.policy.repair.overlap_lookup and not terminal and (self._stage_commit or lazy)
            and self._deferred_width(position, end, stops, None)
            and (lazy or self.process.peek(seq) is None)
        ):
            # The target has already accepted this exact path. The next
            # scheduler step only needs its proposal width. Let the worker
            # resolve the key and draft on a miss while the target prepares
            # that step. Eager ready scores keep the short-proposal path.
            last, _ = committed_exit(tree, emitted)
            if self._device_selection:
                self.committed_path = tree.path(last)
            self._lookup_parent = last
            self.repair_stats["lookups"] += 1
            self.repair_stats["queued_lookups"] += 1
            return
        candidates = self.process.result(seq)
        if terminal:
            self.terminal.add(req)
            return
        last, token = committed_exit(tree, emitted)
        if self._device_selection:
            self.committed_path = tree.path(last)
        self.repair_stats["lookups"] += 1
        limit = self.max_model_len if self.policy.repair.full_verify_width and not stops else end
        budget = min(self.capacity, limit - position - 1)
        matched = False
        for parent, predicted, tokens, parents in candidates:
            if (parent, predicted) != (last, token):
                continue
            matched = True
            successor = unpack_tree(tokens, parents, self.capacity, self.vocab_size)
            if successor.tokens[0] != token:
                raise RuntimeError("DFlex successor does not start at the verified exit")
            if len(tokens) > 1:
                if len(tokens) > budget + 1:
                    successor = unpack_tree(tokens[: budget + 1], parents[: budget + 1], budget, self.vocab_size)
                self.outcomes[req] = TreeProposal(position, successor)
                self.repair_stats["hits"] += 1
            break
        if matched and req not in self.outcomes:
            self.repair_stats["empty_successor"] += 1
        elif not matched:
            reason = "miss_token" if any(c[0] == last for c in candidates) else "miss_row"
            self.repair_stats[reason] += 1
        if self.policy.log_rounds:
            logger.info(
                "DFlex repair request=%s row=%d committed=%d futures=%d hit=%s",
                req, last, count, len(candidates), req in self.outcomes,
            )

    def submit_step(self, input_batch, last_hidden_states, aux_hidden_states, staged_features=None):
        if self.policy.repair.lookup_tokens and self.sampled_rows:
            history = self.histories.get(input_batch.req_ids[0])
            if history is not None:
                (row,) = self.sampled_rows
                history.extend(row[2 : 2 + row[1]])
        if staged_features is not None:
            # observe_ssd_output has synchronized the copy stream. No target
            # tensors are mutated while the pinned buffer is being filled.
            if self.gather is not None:
                if not self.committed_path or len(self.committed_path) != self.sampled_rows[0][1]:
                    raise RuntimeError("DFlex sampled length disagrees with the verified feature path")
                rows = torch.tensor(self.committed_path, dtype=torch.long, device="cpu")
                staged_features = staged_features.index_select(0, rows)
                self.repair_stats["host_compactions"] += 1
            self.repair_stats["staged_features"] += 1
            self.committed_path = None
            self.gather = None
            self.active = []
            self.target_attention = None
        return super().submit_step(input_batch, last_hidden_states, aux_hidden_states, staged_features)

    def published_ids(self, proposal):
        """Only an identical, untrimmed proposal owns the staged target IDs."""
        if self._published is not None and self._published[0] is proposal:
            return self._published[1][: len(proposal.tree.tokens)]
        return None

    def finish_step(self, step):
        self._published = None
        if step.defer:
            return super().finish_step(step)
        proposal = step.hit
        if step.fresh_seq is not None:
            tokens, parents = self.process.result(step.fresh_seq)
            if tokens:
                fresh = (
                    chain(step.anchor, tokens, ())
                    if parents is None
                    else unpack_tree([step.anchor, *tokens], parents, self.capacity, self.vocab_size)
                )
                proposal = TreeProposal(step.position, fresh)
        path = []
        if proposal is not None:
            proposal = self._extend_tree(step.req, proposal)
            self.pending[step.req] = proposal
            path = proposal.tree.tokens[1:]
        self.scheduled_trees = DraftTokenIds([step.req], [path])
        if path:
            if self.policy.repair.early_score:
                # The committed feature update is already on this worker's
                # ordered channel. No unverified features enter the prefix.
                if self.prepared_score is not None:
                    raise RuntimeError("Outstanding DFlex repair score")
                seq = self._score(step.req, proposal.position, proposal.tree)
                self.prepared_score = step.req, proposal, seq
            if self.policy.repair.fused_inputs:
                # Publish the anchor and padded proposal in one transfer. The
                # scheduler sees only the proposal, while the validated runner
                # can reuse all IDs, including the anchor, in packed order.
                tokens = [*proposal.tree.tokens, *([0] * (self.capacity - len(path)))]
                ids = self._upload(tokens, self.proposals.dtype)
                self._published = proposal, ids
                return ids[1:].view_as(self.proposals)
            self.proposals[0, : len(path)].copy_(self._upload(path, self.proposals.dtype))
        self.proposals[0, len(path) :].zero_()
        return self.proposals
