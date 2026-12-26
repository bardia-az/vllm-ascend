# SPDX-License-Identifier: Apache-2.0
"""One-chain verification with one round of speculative DFlex successors."""

from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event

import torch
from vllm.forward_context import isolated_forward_context
from vllm.logger import logger
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.spec_decode.dflex_ssd import Successor, match_successor
from vllm.v1.spec_decode.dflex_tree import rank_event_tensor, rejection_log_odds, truncate_at_stop
from vllm.v1.worker.workspace import use_workspace_lane

from .speculator import AscendDFlashSpeculator
from .tree_attention import TreeAttention, TreeSegment
from .tree_speculator import DFlexTreeSpeculator


@dataclass
class Chain:
    anchor: int
    position: int
    tokens: list[int]
    log_odds: list[float] | None = None


@dataclass
class RefillPlan:
    cuts: torch.Tensor
    first: torch.Tensor | None
    ids: torch.Tensor
    ar_cache: dict | None
    block_tables: dict


@dataclass
class CandidateBatch:
    # Pinned CPU tensors, populated on the drafting stream.
    ids: torch.Tensor
    probabilities: torch.Tensor
    ready: torch.npu.Event
    log_odds: torch.Tensor | None = None

    def candidates(self):
        odds = [None] * len(self.ids) if self.log_odds is None else self.log_odds.tolist()
        return [Successor(cut, correction, tokens, probs, delta)
                for (cut, correction, *tokens), probs, delta in zip(
                    self.ids.tolist(), self.probabilities.tolist(), odds, strict=True)]


def branch_profile(branches, boundary, match):
    # Refill rows are cut-major, in descending event and correction rank.
    return dict(cuts=list(dict.fromkeys(b.cut for b in branches)), branches=len(branches),
                matching_rows=match.matching_rows, exact_tokens=[b.correction for b in branches if b.cut == boundary])


@dataclass
class RoundProfile:
    requests: tuple
    events: dict = field(default_factory=dict)
    outcomes: dict = field(default_factory=dict)
    late: dict = field(default_factory=dict)
    host_start: float = field(default_factory=time.perf_counter)
    host_ms: float = 0.0

    submissions: list[Future] = field(default_factory=list)

    def mark(self, name):
        event = torch.npu.Event(enable_timing=True)
        event.record()  # Current stream, including the private drafting stream.
        self.events[name] = event

    def emit(self):
        # Active requests only emit completed events. At request retirement
        # the last trace may still need its final device timestamp.
        for submission in self.submissions:
            submission.result()
        for event in self.events.values():
            if not event.query():
                event.synchronize()
        origin = self.events["start"]
        stamps = {k: round(origin.elapsed_time(e), 4) for k, e in self.events.items() if k != "start"}
        for req, row in self.outcomes.items():
            if req in self.late:
                candidates, chain, committed, limit, stops = self.late[req]
                if isinstance(candidates, Future):
                    candidates = candidates.result()
                if candidates is not None:
                    branches = candidates.candidates()
                    match = match_successor(chain.tokens, committed, branches, limit, stops, audit=True)
                    row["late_result"] = match.reason
                    row.update(branch_profile(branches, len(committed)-1, match))
            record = dict(row, request=req, batch_size=len(self.requests), t_ms=stamps,
                          host_start=self.host_start, host_ms=self.host_ms)
            logger.info("DFlex SSD profile %s", json.dumps(record, separators=(",", ":")))


def host_copy(tensor):
    result = torch.empty_like(tensor, device="cpu", pin_memory=True)
    return result.copy_(tensor, non_blocking=True)


def score_boundaries(logits, tokens, policy, diffusion_odds):
    """The last AR row predicts the full-acceptance bonus, outside the chain."""
    events = rank_event_tensor(
        logits[:-1] if logits is not None else None, tokens, policy.num_rejection_points,
        policy.num_correction_candidates if policy.redraft_method == "ar-correction" else 0,
        rank_full=policy.rank_full_block, skip_original=policy.skip_original_correction,
        blind_log_odds=diffusion_odds,
    )
    if policy.redraft_method == "suffix":
        cuts = events[:, 0]
        return cuts, logits[cuts].argmax(-1) if logits is not None else None
    cuts, corrections = events[:, :1], events[:, 1:]
    if policy.rank_full_block:
        # Apply the same deterministic tie order as rejection corrections.
        bonus_logits = logits[-1:].clone()
        bonus = []
        for _ in range(corrections.shape[1]):
            token = bonus_logits.argmax(-1, keepdim=True)
            bonus.append(token)
            bonus_logits.scatter_(1, token, -torch.inf)
        corrections = torch.where(cuts == len(tokens), torch.cat(bonus, 1), corrections)
    return cuts.expand_as(corrections).reshape(-1), corrections.reshape(-1)


def score_chain(worker, ids, positions, segment, block_tables, metadata):
    """Score the chain once and return the private memory for every cut."""
    decoder = getattr(worker.model, "model", None)
    fuse = getattr(decoder, "dflex_prefix_mode", "native") in ("ar_fusion", "ar_fusion_shared")
    attention = TreeAttention([segment], capture_ar=not fuse, block_tables=block_tables)
    if fuse:
        hidden, features = worker._draft_forward(
            ids, positions, attention, metadata, private_rope=True, fuse_ar=True
        )
        cache = decoder.project_ar_prefix(features, positions)
    else:
        hidden = worker._draft_forward(ids, positions, attention, metadata, private_rope=True)
        cache = attention.saved
    return worker.model.compute_logits(hidden), cache


class DFlexSSDSpeculator(DFlexTreeSpeculator):
    def __init__(self, config, device):
        super().__init__(config, device)
        self.side = torch.npu.Stream(device=device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dflex-ssd")
        # Order reads of live draft pages and incremental KV appends on one
        # stream. Target verification is submitted independently by the runner.
        self.submissions = deque()
        self.pending_update = None
        self.deadlines = {}
        self.inflight = {}
        self.outcomes = {}
        self.terminal = set()
        self._dummy_ssd = True
        self.successor_length = self.policy.successor_length or self.num_speculative_steps
        self.trace = None
        self.retired_profiles = []
        self.cached_proposals = set()
        self.handoff_profile = None
        self.verifying_handoff = None

    def profile_mark(self, name):
        if self.trace is not None:
            self.trace.mark(name)
        if name == "target_start" and self.verifying_handoff is not None:
            self.verifying_handoff.mark("next_target_start")
            self.verifying_handoff = None

    def _submit(self, fn, *args):
        producer = self._submission_event()

        def run():
            with torch.inference_mode(), torch.npu.device(self.device), torch.npu.stream(self.side):
                if producer is not None:
                    self.side.wait_event(producer)
                with isolated_forward_context(), use_workspace_lane(1):
                    return fn(*args)

        while self.submissions and self.submissions[0].done():
            self.submissions.popleft().result()
        future = self.executor.submit(run)
        self.submissions.append(future)
        return future

    def _submission_event(self):
        return self._event()

    @staticmethod
    def _event():
        event = torch.npu.Event()
        event.record()
        return event

    def fence_cache_access(self):
        # The executor can still be submitting kernels even after lookup has
        # discarded a late result. Record the stream dependency after submission.
        self._submit_context_update()
        if self.submissions:
            while self.submissions:
                self.submissions.popleft().result()
            torch.npu.current_stream().wait_stream(self.side)

    def shutdown_pipeline(self):
        for deadline in self.deadlines.values():
            deadline.set()
        try:
            self._submit_context_update()
        finally:
            self.executor.shutdown(wait=True)
            self.side.synchronize()
        for future in self.submissions:
            future.result()
        for profile in self.retired_profiles:
            profile.emit()
        self.retired_profiles.clear()

    def set_attn(self, *args, **kwargs):
        super().set_attn(*args, **kwargs)
        self.layer_groups = {
            name: gid for gid, group in enumerate(self.kv_cache_config.kv_cache_groups)
            for name in group.layer_names if name in self.draft_attn_layer_names
        }

    def discard_request(self, req_id):
        super().discard_request(req_id)
        self.inflight.pop(req_id, None)
        self.outcomes.pop(req_id, None)
        self.terminal.discard(req_id)
        self.cached_proposals.discard(req_id)
        deadline = self.deadlines.pop(req_id, None)
        if deadline is not None:
            deadline.set()
        self.fence_cache_access()
        if self.handoff_profile and self.handoff_profile[0] == req_id:
            self.handoff_profile = None
        if self.policy.profile_ssd_rounds:
            keep = []
            for profile in self.retired_profiles:
                if req_id in profile.requests:
                    profile.emit()
                else:
                    keep.append(profile)
            self.retired_profiles = keep

    def _score(self, chain, ids, block_tables, metadata=None, trace=None):
        diffusion = self.policy.scoring_method == "diffusion-prefix"
        odds = torch.tensor(chain.log_odds, device=self.device, dtype=torch.float32) if diffusion else None
        logits = ar_cache = None
        # In diffusion/suffix the refill can process its real prefix and mask
        # rows together. Split only when even one branch exceeds the row budget.
        if not diffusion or self.policy.redraft_method == "ar-correction" or len(ids) + self.successor_length > self.max_num_tokens:
            positions = torch.arange(len(ids), device=self.device) + chain.position
            segment = TreeSegment(0, 0, len(ids), chain.position)
            if trace:
                trace.mark("ar_start")
            logits, ar_cache = score_chain(self, ids, positions, segment, block_tables, metadata)
            if trace:
                trace.mark("ar_end")
        if trace:
            trace.mark("rank_start")
        cuts, first = score_boundaries(logits, ids[1:], self.policy, odds)
        if trace:
            trace.mark("rank_end")
        return RefillPlan(cuts, first, ids, ar_cache, block_tables)

    def _refill(self, chain, plan, metadata=None, trace=None):
        if trace:
            trace.mark("refill_start")
        result = self._publish_candidates(*self._refill_tensors(chain.position, plan, metadata))
        if trace:
            trace.mark("refill_end")
        return result

    def _refill_tensors(self, position, plan, metadata):
        """Keep refill on device so a graph can replay it before the host copy."""
        length = self.successor_length
        steps = torch.arange(len(plan.ids), device=self.device)
        offsets = torch.arange(length, device=self.device)
        # Split only if the configured fan-out exceeds the worker's token budget.
        prefix_rows = len(steps) if plan.ar_cache is None else 0
        per_pass = (self.max_num_tokens - prefix_rows) // length
        results, probabilities, odds = [], [], []
        for start in range(0, len(plan.cuts), per_pass):
            boundaries = plan.cuts[start : start + per_pass]
            first = None if plan.first is None else plan.first[start : start + per_pass]
            query = boundaries.new_full((len(boundaries), length), self.parallel_drafting_token_id)
            if self.policy.redraft_method == "ar-correction":
                query[:, 0] = first
            positions = position + boundaries[:, None] + 1 + offsets
            # Past-limit padding is discarded at lookup. Keep its RoPE lookup in bounds.
            positions = positions.clamp_max(self.max_model_len - 1)
            ids, pos = query.flatten(), positions.flatten()
            if self.policy.pack_ssd_refill or prefix_rows:
                rows = torch.arange(len(ids), device=self.device)
                branch = rows // length
                prefix_visible = steps[None, :] <= boundaries[branch, None]
                same_branch = branch[:, None] == branch[None, :]
                visible = torch.cat((prefix_visible, same_branch & (rows[None, :] <= rows[:, None])), dim=1)
                if prefix_rows:
                    ids = torch.cat((plan.ids, ids))
                    pos = torch.cat((position + steps, pos))
                    prefix_mask = torch.nn.functional.pad(steps[:, None] >= steps[None, :], (0, len(rows)))
                    visible = torch.cat((prefix_mask, visible))
                segments = [TreeSegment(0, 0, len(ids), position, visible, [] if prefix_rows else slice(None))]
            else:
                segments = []
                causal = offsets[None, :] <= offsets[:, None]
                for i, cut in enumerate(boundaries.unbind()):
                    visible = torch.cat(((steps <= cut).expand(length, -1), causal), dim=1)
                    segments.append(TreeSegment(0, i * length, (i + 1) * length, position, visible, slice(None)))
            attention = TreeAttention(segments, ar_cache=plan.ar_cache, block_tables=plan.block_tables)
            refill = self._draft_forward(ids, pos, attention, metadata, private_rope=True)
            if prefix_rows:
                first = self.model.compute_logits(refill[boundaries]).argmax(-1)
            logits = self.model.compute_logits(refill[prefix_rows:]).float()
            best, predicted = logits.max(dim=-1)
            confidence = (best - logits.logsumexp(dim=-1)).exp().view(-1, length)
            results.append(torch.cat((boundaries[:, None], first[:, None], predicted.view(-1, length)), 1))
            probabilities.append(confidence)
            if self.policy.scoring_method == "diffusion-prefix":
                odds.append(rejection_log_odds(logits, predicted).view(-1, length))
        return torch.cat(results), torch.cat(probabilities), torch.cat(odds) if odds else None

    def _publish_candidates(self, results, probabilities, odds):
        tokens = host_copy(results)
        probs = host_copy(probabilities)
        deltas = host_copy(odds) if odds is not None else None
        event = torch.npu.Event()
        event.record(self.side)
        return CandidateBatch(tokens, probs, event, deltas)

    def _upload(self, values, dtype):
        return torch.as_tensor(values, dtype=dtype).pin_memory().to(self.device, non_blocking=True)

    def _page_views(self, pages, position):
        return {
            gid: row[:, :self._num_kernel_pages(gid, position)]
            for gid, row in pages.device.items()
        }

    def _num_kernel_pages(self, gid, position):
        size = self.block_tables.kernel_block_sizes[gid]
        return (position + size - 1) // size

    def _draft_successors(self, pages, chain, deadline):
        if not self._wait_for_refill_slot(deadline):
            return None
        # The scheduler's chain is already on the host. The target has no
        # device-side tokens or block tables to copy for this forward.
        ids = self._upload([chain.anchor, *chain.tokens], torch.long)
        tables = self._page_views(pages, chain.position)
        by_layer = {name: tables[gid] for name, gid in self.layer_groups.items()}
        return self._score_and_refill(chain, ids, self._blind_metadata, by_layer, deadline, None)

    def _draft_misses(self, misses):
        width = self.num_speculative_steps
        ids, positions, segments = [], [], []
        views = []
        for j, (_, anchor, position, pages, _, _) in enumerate(misses):
            ids.extend([anchor, *([self.parallel_drafting_token_id] * (width - 1))])
            positions.extend(min(position + k, self.max_model_len - 1) for k in range(width))
            segments.append(TreeSegment(j, j * width, (j + 1) * width, position))
            views.append(self._page_views(pages, position))
        by_layer = {name: tuple(view[gid] for view in views) for name, gid in self.layer_groups.items()}
        hidden = self._draft_forward(
            self._upload(ids, torch.int32),
            self._upload(positions, torch.long),
            TreeAttention(segments, block_tables=by_layer),
            self._blind_metadata,
            private_rope=True,
        )
        logits = self.model.compute_logits(hidden)
        predicted = logits.argmax(-1).view(-1, width)
        if self.policy.scoring_method == "diffusion-prefix":
            scores = rejection_log_odds(logits, predicted.flatten()).view(-1, width).tolist()
        else:
            scores = [None] * len(misses)
        result = []
        for (_, _, position, _, stop_at, stops), row, odds in zip(misses, predicted.tolist(), scores, strict=True):
            path = truncate_at_stop(row[:stop_at - position - 1], stops)
            result.append((path, None if odds is None else odds[:len(path)]))
        return result

    def _build_candidates(self, chain, ids, metadata, block_tables, deadline, trace):
        if not self._wait_for_refill_slot(deadline):
            return None
        return self._score_and_refill(chain, ids, metadata, block_tables, deadline, trace)

    def _wait_for_refill_slot(self, deadline):
        # Bound queued device work to one refill. Only the submission thread
        # waits here. A queued round that already missed lookup can be dropped.
        if deadline.is_set():
            return False
        self.side.synchronize()
        return not deadline.is_set()

    def _score_and_refill(self, chain, ids, metadata, block_tables, deadline, trace):
        plan = self._score(chain, ids, block_tables, metadata, trace)
        if deadline.is_set():
            return None
        return self._refill(chain, plan, metadata, trace)

    def prepare_tree_verification(self, batch, metadata):
        # The ordinary linear verifier owns target attention, positions and persistent KV.
        self._submit_context_update()
        if not batch.num_draft_tokens:
            for req in batch.req_ids:
                self.pending.pop(req, None)
            return
        if self.policy.profile_ssd_rounds:
            # One timing series belongs to one request. Do not misattribute
            # shared/overwritten stream marks in larger batches.
            if len(batch.req_ids) != 1:
                raise ValueError("SSD round profiling requires one request per batch")
            remaining = []
            for profile in self.retired_profiles:
                awaiting_target = self.handoff_profile and self.handoff_profile[2] is profile
                if (not awaiting_target and all(f.done() for f in profile.submissions)
                        and all(e.query() for e in profile.events.values())):
                    profile.emit()
                else:
                    remaining.append(profile)
            self.retired_profiles = remaining
            self.trace = RoundProfile(tuple(batch.req_ids))
            self.trace.mark("start")
        for i, req in enumerate(batch.req_ids):
            chain = self.pending.pop(req, None)
            width = int(batch.num_draft_tokens_per_req[i])
            if not width or chain is None:
                continue
            if width > len(chain.tokens) or chain.position != int(batch.num_computed_tokens_np[i]):
                raise RuntimeError("scheduled SSD proposals disagree with request position or width")
            chain = Chain(chain.anchor, chain.position, chain.tokens[:width],
                          None if chain.log_odds is None else chain.log_odds[:width])
            if self.handoff_profile and self.handoff_profile[:2] == (req, chain.position):
                self.verifying_handoff = self.handoff_profile[2]
            start, end = map(int, batch.query_start_loc_np[i : i + 2])
            if end - start != width + 1:
                raise RuntimeError("SSD target inputs must contain one anchor followed by the scheduled chain")
            deadline = self.deadlines[req] = Event()
            candidates = self._submit_successors(batch, i, chain, start, end, deadline)
            if self.trace:
                self.trace.submissions.append(candidates)
            self.inflight[req] = chain, candidates
        self.handoff_profile = None

    def _submit_successors(self, batch, index, chain, start, end, deadline):
        ids = batch.input_ids[start:end].to(dtype=torch.long, copy=True)
        ids.record_stream(self.side)
        tables = {}
        for gid in set(self.layer_groups.values()):
            table = self.block_tables.input_block_tables[gid][index]
            size = self.block_tables.kernel_block_sizes[gid]
            # The runner reuses its input block tables on the next step.
            tables[gid] = table[:(chain.position + size - 1) // size].clone().unsqueeze(0)
            tables[gid].record_stream(self.side)
        block_tables = {name: tables[gid] for name, gid in self.layer_groups.items()}
        return self._submit(self._build_candidates, chain, ids, self._blind_metadata,
                            block_tables, deadline, self.trace)

    def select_target_path(self, batch, logits):
        self.profile_mark("logits_end")

    def observe_ssd_verification(self, batch, sampled, num_sampled, num_rejected=None):
        if not self.inflight:
            return
        self.profile_mark("verify_end")
        # Read the actual sampler output, including correction/bonus. This also
        # establishes that verification completed before probing draft readiness.
        rows = torch.cat((num_sampled[:, None], sampled), dim=1).tolist()
        self._match_ssd_verification(batch, rows)

    def _match_ssd_verification(self, batch, rows):
        for req, (count, *tokens) in zip(batch.req_ids, rows, strict=True):
            deadline = self.deadlines.pop(req, None)
            if deadline is not None:
                deadline.set()
            entry = self.inflight.pop(req, None)
            if entry is None or count == 0:
                continue
            chain, candidates = entry
            committed = tokens[:count]
            end, stops = self.requests[req]
            limit = min(self.capacity, end - chain.position - count - 1)
            row = None
            if self.trace:
                row = dict(position=chain.position, proposed=len(chain.tokens), accepted=count-1,
                           committed=committed, full=count == len(chain.tokens)+1,
                           origin="cache" if req in self.cached_proposals else "blind",
                           lookup="terminal", hits=0, forwarded=False)
                if limit <= 0 or any(token in stops for token in committed):
                    first_stop = next((i for i, t in enumerate(committed) if t in stops), None)
                    row["terminal_reason"] = "stop" if first_stop is not None else "budget"
                    if first_stop is not None:
                        row["committed"] = committed[:first_stop + 1]
                self.trace.outcomes[req] = row
            if limit <= 0 or any(token in stops for token in committed):
                self.terminal.add(req)
                continue
            hits, reason = 0, "busy" if candidates is None else "late"
            winner_cut, cuts = None, ()
            completed = candidates
            if isinstance(candidates, Future):
                completed = candidates.result() if candidates.done() else None
            if completed is not None and completed.ready.query():
                if self.policy.draft_process:
                    match, cuts = completed.lookup(chain.tokens, committed)
                else:
                    branches = completed.candidates()
                    match = match_successor(chain.tokens, committed, branches, limit, stops, audit=row is not None)
                    if self.policy.log_rounds:
                        cuts = sorted({branch.cut for branch in branches})
                    if row is not None:
                        row.update(branch_profile(branches, count-1, match), winner_cut=match.cut,
                                   winner=match.tokens, alternatives=match.alternatives)
                hits, reason, winner_cut = match.hits, match.reason, match.cut
                if match.tokens:
                    self.outcomes[req] = Chain(committed[-1], chain.position + count, match.tokens, match.log_odds)
                    self.profile_mark("hit_lookup")
            elif row is not None and candidates is not None:
                self.trace.late[req] = candidates, chain, committed, limit, stops
            if row is not None:
                row.update(lookup=reason, hits=hits)
            if self.policy.log_rounds:
                logger.info("DFlex SSD request=%s lookup=%s distinct_hits=%d full=%d accepted=%d proposed=%d "
                            "cuts=%s winner_cut=%s", req, reason, hits, int(count == len(chain.tokens) + 1),
                            count - 1, len(chain.tokens), cuts, winner_cut)

    def _store_committed(self, features, combine, positions, slots, trace):
        if trace:
            trace.mark("context_update_start")
        hidden = self.model.combine_hidden_states(torch.cat(features, dim=-1)) if combine else features[0]
        self.model.precompute_and_store_context_kv(hidden, positions, slots)
        if trace:
            trace.mark("context_ready")

    def _submit_context_update(self):
        if self.pending_update is None:
            return
        features, combine, positions, slots, trace = self.pending_update
        future = self._submit(self._store_committed, features, combine, positions, slots, trace)
        if trace:
            trace.submissions.append(future)
        self.pending_update = None

    def _forward_hits(self, batch, slot_mappings, last_hidden, aux_hidden):
        paths, rows = [], []
        for i, req in enumerate(batch.req_ids):
            chain = self.outcomes.pop(req)
            start = int(batch.query_start_loc_np[i])
            count = chain.position - int(batch.num_computed_tokens_np[i])
            if not 0 < count <= int(batch.query_start_loc_np[i + 1]) - start:
                raise RuntimeError("SSD committed feature range outside target input")
            # Target input rows are anchor + verified draft prefix. The sampled
            # correction/bonus is the next anchor and has no target features yet.
            rows.extend(range(start, start + count))
            paths.append(chain.tokens)
            self.pending[req] = chain
            if self.trace:
                self.cached_proposals.add(req)
                self.trace.outcomes[req]["forwarded"] = True
                self.handoff_profile = (req, chain.position, self.trace)

        # A one-request batch is always a contiguous prefix. Avoid transferring
        # a host gather index before releasing its cached proposal.
        indices = None if len(paths) == 1 else torch.tensor(rows, dtype=torch.long, device=self.device)

        def committed(tensor):
            return tensor[:len(rows)].clone() if indices is None else tensor.index_select(0, indices)

        def retain(tensor):
            owned = committed(tensor)
            owned.record_stream(self.side)
            return owned

        features = [retain(h) for h in (aux_hidden or [last_hidden])]
        positions = retain(batch.positions)
        by_group = {}
        slots = []
        for name in self.model.get_draft_kv_cache_layer_names():
            gid = self.layer_groups[name]
            if gid not in by_group:
                # Match prepare_dflash_inputs' null-block handling. A target
                # mapping can encode block zero as an ordinary token offset.
                mapping = committed(slot_mappings[name]).int()
                mapping.masked_fill_(mapping < self.block_tables.kernel_block_sizes[gid], -1)
                mapping.record_stream(self.side)
                by_group[gid] = mapping
            slots.append(by_group[gid])
        # Launch as the next target starts verification. A page copy/zero, blind
        # fallback or shutdown can also consume this update before that point.
        assert self.pending_update is None
        self.pending_update = features, bool(aux_hidden), positions, slots, self.trace
        return self._publish_paths(batch.req_ids, paths)

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                *args, dummy_run=False, **kwargs):
        self._dummy_ssd = dummy_run
        self.profile_mark("propose_start")
        if not dummy_run and all(req in self.outcomes for req in input_batch.req_ids) and input_batch.num_reqs:
            result = self._forward_hits(input_batch, slot_mappings, last_hidden_states, aux_hidden_states)
        else:
            # Blind preparation writes draft pages on the runner stream, even
            # if a previous background proposal missed its publication deadline.
            self.fence_cache_access()
            result = AscendDFlashSpeculator.propose(
                self, input_batch, attn_metadata, slot_mappings, last_hidden_states,
                aux_hidden_states, *args, dummy_run=dummy_run, **kwargs
            )
        if self.trace:
            self.trace.mark("end")
            self.trace.host_ms = (time.perf_counter() - self.trace.host_start) * 1000
            self.retired_profiles.append(self.trace)
            self.trace = None
        return result

    def _generate_draft(self, num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs):
        if self._dummy_ssd:
            return AscendDFlashSpeculator._generate_draft(
                self, num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs
            )
        self._blind_metadata = attn_metadata
        self.profile_mark("context_ready")
        reqs = self.input_batch.req_ids
        width = self.num_speculative_steps
        anchors = self.input_buffers.input_ids[: num_reqs * width : width]
        positions = self.input_buffers.positions[: num_reqs * width : width]
        starts = torch.stack((anchors, positions), dim=1).tolist()
        paths = [[] for _ in reqs]
        path_odds = [None for _ in reqs]
        diffusion = self.policy.scoring_method == "diffusion-prefix"
        misses = []
        for i, (req, (anchor, position)) in enumerate(zip(reqs, starts, strict=True)):
            hit = self.outcomes.pop(req, None)
            if self.trace:
                self.cached_proposals.discard(req)
            if req not in self.requests or req in self.terminal:
                continue
            end, stops = self.requests[req]
            if position < self.input_batch.prefill_len_np[i] or position + 1 >= end or anchor in stops:
                continue
            if hit is not None and (hit.anchor, hit.position) == (anchor, position):
                paths[i] = hit.tokens
                path_odds[i] = hit.log_odds
                if self.trace:
                    self.cached_proposals.add(req)
                    self.trace.outcomes[req]["forwarded"] = True
            else:
                misses.append(i)
        if misses:
            self.profile_mark("blind_start")
        if len(misses) == num_reqs:
            AscendDFlashSpeculator._generate_draft(self, num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs)
            blind = self.draft_tokens[:num_reqs].tolist()
            if diffusion:
                blind_odds = self._blind_log_odds.tolist()
        elif misses:
            # A mixed batch drafts only its missing requests, with each segment
            # attending to its own refreshed context and anchor/mask rows.
            segments = [TreeSegment(i, j * width, (j + 1) * width, starts[i][1]) for j, i in enumerate(misses)]
            ids = self.input_buffers.input_ids[: num_reqs * width].view(-1, width)[misses]
            pos = self.input_buffers.positions[: num_reqs * width].view(-1, width)[misses]
            hidden = self._draft_forward(ids.flatten(), pos.flatten(), TreeAttention(segments), attn_metadata)
            logits = self.model.compute_logits(hidden)
            predicted = logits.argmax(-1)
            blind = predicted.view(-1, width).tolist()
            if diffusion:
                blind_odds = [rejection_log_odds(rows, ids).tolist() for rows, ids in
                              zip(logits.split(width), predicted.split(width), strict=True)]
        if misses:
            self.profile_mark("blind_end")
        for j, i in enumerate(misses):
            end, stops = self.requests[reqs[i]]
            paths[i] = truncate_at_stop(blind[j][: end - starts[i][1] - 1], stops)
            if diffusion:
                path_odds[i] = blind_odds[j][:len(paths[i])]
        for req, (anchor, position), path, odds in zip(reqs, starts, paths, path_odds, strict=True):
            if path:
                self.pending[req] = Chain(anchor, position, path, odds)
        self._publish_paths(reqs, paths)

    def _publish_paths(self, reqs, paths):
        width = self.num_speculative_steps
        self.scheduled_trees = DraftTokenIds(list(reqs), paths)
        tokens = self.draft_tokens[:len(reqs)]
        tokens.copy_(tokens.new_tensor([p + [0] * (width - len(p)) for p in paths]))
        return tokens
