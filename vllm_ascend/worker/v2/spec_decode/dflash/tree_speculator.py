# SPDX-License-Identifier: Apache-2.0
"""Revealed-prefix DFlex for the single-device eager V2 runner."""

import copy
import json
import time
from contextlib import contextmanager, nullcontext

import torch
from vllm.config import get_layers_from_vllm_config
from vllm.forward_context import set_forward_context
from vllm.logger import logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.spec_decode.dflex_tree import (
    rank_events,
    refill_tree,
    rejection_log_odds,
    truncate_at_stop,
    verification_tree,
)

from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
from vllm_ascend.ops.rotary_embedding import update_cos_sin
from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator
from vllm_ascend.worker.v2.spec_decode.dflash.tree_attention import TreeAttention, TreeSegment, ancestor_mask


def eligible(params):
    """The tree walker uses raw target argmax. Other requests use the target sampler."""
    return (
        params is not None
        and params.temperature == 0
        and params.min_tokens == 0
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and not any(
            (
                params.structured_outputs,
                params.logit_bias,
                params.allowed_token_ids,
                params.bad_words,
                params.extra_args,
                params.thinking_token_budget,
                params.trace_decode_token_ids,
                params.logprob_token_ids,
                params.stop,
                params.repetition_detection,
            )
        )
    )


class TreeVerificationProfile:
    """One eager batch, from completed target forward through feature compaction."""

    def __init__(self):
        self.rounds = []
        self.stage_ms = {}

    def start(self):
        torch.npu.synchronize()
        self.last = time.perf_counter()

    def mark(self, name, *, device=True):
        if device:
            torch.npu.synchronize()
        now = time.perf_counter()
        self.stage_ms[name] = self.stage_ms.get(name, 0.0) + (now - self.last) * 1000
        self.last = now


class DFlexTreeSpeculator(AscendDFlashSpeculator):
    paged_verification = False

    def __init__(self, config, device):
        super().__init__(config, device)
        self.policy = self.speculative_config.dflex_tree
        self.capacity = self.policy.node_capacity(self.num_speculative_steps)
        process_target = self.policy.mode in ("ssd", "repair") and self.policy.draft_process
        if not config.model_config.enforce_eager and not process_target:
            raise ValueError("DFlex trees require eager execution unless using SSD with draft_process")
        if self.requires_non_causal:
            raise ValueError("DFlex trees require a causal revealed-prefix checkpoint")
        parallel = config.parallel_config
        if max(parallel.world_size, parallel.data_parallel_size, parallel.prefill_context_parallel_size) != 1:
            raise ValueError("DFlex trees require a single-rank target")
        if config.model_config.hf_config.model_type != "qwen3" or config.lora_config or config.kv_transfer_config:
            raise ValueError("DFlex trees support local text-only Qwen3 serving without adapters")
        if config.watermark_config or config.model_config.logits_processors:
            raise ValueError("DFlex trees require the standard target logit processors")
        if (
            lmhead_tp_enable()
            or parallel.enable_batch_sharded_sampling
            or config.speculative_config.use_local_argmax_reduction
        ):
            raise ValueError("DFlex trees require full local target and draft logits")
        if (
            self.policy.redraft_method == "ar-correction"
            and self.policy.num_correction_candidates > self.vocab_size - int(self.policy.skip_original_correction)
        ):
            raise ValueError("DFlex correction count exceeds the available vocabulary")
        self.requests = {}
        self.pending = {}
        self.repair_coverage = {}
        self.scheduled_trees = None
        self.active = []
        self.gather = None
        self.target_attention = None
        self.tree_profile = None

    def set_attn(self, *args, **kwargs):
        super().set_attn(*args, **kwargs)
        layers = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase)
        for layer in layers.values():
            impl = layer.impl
            if (
                type(impl) is not AscendAttentionBackendImpl
                or impl.sliding_window
                or impl.sinks is not None
                or impl.alibi_slopes is not None
                or impl.enable_c8_quant
                or impl.kv_sharing_target_layer_name
            ):
                raise ValueError("DFlex trees require full-attention Ascend GQA and unquantized private KV")
        if self.model.draft_id_to_target_id is not None:
            raise ValueError("DFlex trees require a full-vocabulary drafter")

    def register_request(self, request):
        params = request.sampling_params
        if eligible(params):
            stops = set(params.stop_token_ids or ())
            if not params.ignore_eos:
                stops.update(params.all_stop_token_ids)
            self.requests[request.req_id] = (min(self.max_model_len, request.prompt_len + params.max_tokens), stops)
        elif self.policy.log_rounds:
            logger.info("DFlex target-only request=%s", request.req_id)

    def discard_request(self, req_id):
        self.requests.pop(req_id, None)
        self.pending.pop(req_id, None)
        self.repair_coverage.pop(req_id, None)

    @contextmanager
    def _stage(self, name):
        if not self.policy.log_rounds:
            yield
            return
        # Synchronized diagnostics are opt-in so they do not affect timing runs.
        torch.npu.synchronize()
        start = time.perf_counter()
        yield
        torch.npu.synchronize()
        logger.info("DFlex stage=%s ms=%.3f", name, (time.perf_counter() - start) * 1000)

    def _draft_forward(self, ids, positions, attention, base_metadata, *, private_rope=False, fuse_ar=False):
        if len(ids) > self.max_num_tokens:
            raise ValueError(
                f"Packed DFlex refill needs {len(ids)} query rows, exceeding max_num_batched_tokens="
                f"{self.max_num_tokens}. Increase the batch budget or reduce the branch count/depth."
            )
        device = self.device
        positions = torch.as_tensor(positions, device=device, dtype=torch.long)
        ids = torch.as_tensor(ids, device=device, dtype=torch.int32)
        # The private repair worker may reuse uncommitted slots as scratch.
        # No draft query may modify the prefix precomputed by DFlash.
        metadata = None
        if base_metadata is not None:
            metadata = {}
            for name in self.draft_attn_layer_names:
                meta = copy.copy(base_metadata[name])
                meta.dflex_tree = attention
                meta.num_actual_tokens = len(ids)
                metadata[name] = meta
        if private_rope:
            from vllm_ascend.ops.rotary_embedding import private_cos_sin

            rope = private_cos_sin(positions, getattr(self, "private_rope_cache", None))
        else:
            update_cos_sin(positions)
            rope = nullcontext()
        with rope, set_forward_context(metadata, self.vllm_config, num_tokens=len(ids), slot_mapping={}):
            if fuse_ar:
                return self.model.model.forward_ar(ids, positions)
            return self.model(input_ids=ids, positions=positions, inputs_embeds=None)

    def _make_tree(self, req, anchor, position, blind_ids, depth, stops, base_metadata):
        block = self.num_speculative_steps
        blind = truncate_at_stop(blind_ids[:depth].tolist(), stops)
        width = len(blind)
        diffusion = self.policy.scoring_method == "diffusion-prefix"
        corrections = self.policy.num_correction_candidates if self.policy.redraft_method == "ar-correction" else 0
        ar_ids = []
        ar_hidden = None
        ar_cache = {}
        logits = None
        with self._stage("diffusion_rank" if diffusion else "ar_score"):
            if not diffusion or corrections:
                ar_ids = [anchor, *blind[:-1]]
                ar_attention = TreeAttention([TreeSegment(req, 0, width, position)], capture_ar=True)
                ar_hidden = self._draft_forward(ar_ids, range(position, position + width), ar_attention, base_metadata)
                logits = self.model.compute_logits(ar_hidden)
                ar_cache = ar_attention.saved
            events = rank_events(
                logits,
                blind_ids[:width],
                self.policy.num_rejection_points,
                corrections,
                rank_full=self.policy.rank_full_block
                and (not self.policy.always_verify_original or (depth > width and blind[-1] not in stops)),
                skip_original=self.policy.skip_original_correction,
                blind_log_odds=self._blind_log_odds[req, :width] if diffusion else None,
            )
            del logits
        tree, plans = refill_tree(anchor, blind, events, self.parallel_drafting_token_id, block, depth, stops)
        # The AR forward already computed the anchor and every retained real
        # row through blind[-2]. Reuse its K/V at every layer and its output
        # logits for refill predictions that start directly on the shared path.
        cached = [0] if ar_ids else []
        for token in ar_ids[1:]:
            child = tree.children[cached[-1]].get(token)
            if child is None:
                break
            cached.append(child)
        cached_set = set(cached)
        needed = sorted({row for plan in plans for row in plan.rows})
        fresh = [i for i in range(len(tree.tokens)) if i not in cached_set] if needed else []
        with self._stage("refill"):
            columns = cached + fresh
            parts = [ar_hidden[: len(cached)]] if ar_hidden is not None else []
            if fresh:
                mask = ancestor_mask(tree, fresh, columns, self.device)
                seg = TreeSegment(req, 0, len(fresh), position, mask, list(range(len(cached))))
                attention = TreeAttention([seg], ar_cache=ar_cache)
                parts.append(
                    self._draft_forward(
                        [tree.tokens[i] for i in fresh],
                        [position + tree.depths[i] for i in fresh],
                        attention,
                        base_metadata,
                    )
                )
            offsets = {node: i for i, node in enumerate(columns)}
            predictions = {}
            if needed:
                hidden = torch.cat(parts)[[offsets[row] for row in needed]]
                predictions = dict(zip(needed, self.model.compute_logits(hidden).argmax(-1).tolist()))
            paths = [truncate_at_stop(plan.prefix + [predictions[i] for i in plan.rows], stops) for plan in plans]
        original = blind if self.policy.always_verify_original else []
        verify = verification_tree(anchor, paths, self.capacity, original)
        if self.policy.log_rounds:
            repairs = verification_tree(anchor, paths, sum(map(len, paths)))
            extra = len(blind) - repairs.matching_depth(blind)
            pruned = len(repairs.tokens) + (extra if original else 0) - len(verify.tokens)
            repair_budget = verification_tree(anchor, paths, self.capacity)
            displaced = sum(
                verify.matching_depth(repair_budget.tokens[j] for j in repair_budget.path(i)[1:]) < depth_i
                for i, depth_i in enumerate(repair_budget.depths)
            )
            self.repair_coverage[self.input_batch.req_ids[req]] = repairs
            logger.info(
                "DFlex events=%s paths=%d ar_rows=%d refill_rows=%d reused_rows=%d "
                "verify_nodes=%d depth=%d original_extra_nodes=%d pruned=%d displaced_repair_nodes=%d",
                events,
                len(paths),
                len(ar_ids),
                len(fresh),
                len(cached),
                len(verify.tokens) - 1,
                max(verify.depths),
                extra,
                pruned,
                displaced,
            )
        return verify

    def sample_draft(self, hidden_states, positions, idx_mapping, temperature, seeds, draft_step, draft_logits):
        if self.policy.scoring_method == "ar-prefix":
            return super().sample_draft(
                hidden_states, positions, idx_mapping, temperature, seeds, draft_step, draft_logits
            )
        # The tree config requires greedy sampling with full local logits.
        logits = self.model.compute_logits(hidden_states)
        sampled = logits.argmax(-1)
        self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
        # Rows are request-major, as in the shared proposer's draft_tokens buffer.
        # Bound the temporary FP32 vocabulary workspace to one blind block.
        width = self.num_speculative_steps
        self._blind_log_odds = torch.stack(
            [rejection_log_odds(rows, ids) for rows, ids in zip(logits.split(width), sampled.split(width))]
        )
        return sampled

    def _generate_draft(self, num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs):
        with self._stage("blind"):
            super()._generate_draft(num_reqs, num_tokens_padded, attn_metadata, *args, **kwargs)
        # The shared proposer prepares context KV and the blind query metadata.
        self._blind_metadata = attn_metadata

    def propose(self, input_batch, *args, dummy_run=False, **kwargs):
        self._blind_metadata = None
        if not dummy_run and not any(req in self.requests for req in input_batch.req_ids):
            self.scheduled_trees = DraftTokenIds(list(input_batch.req_ids), [[] for _ in input_batch.req_ids])
            return self.draft_tokens.new_zeros((input_batch.num_reqs, self.capacity))
        blind_ids = super().propose(input_batch, *args, dummy_run=dummy_run, **kwargs)
        output = blind_ids.new_zeros((input_batch.num_reqs, self.capacity))
        if dummy_run:
            return output
        anchors = self.input_buffers.input_ids[: input_batch.num_reqs * self.num_query_per_req : self.num_query_per_req]
        positions = self.input_buffers.positions[
            : input_batch.num_reqs * self.num_query_per_req : self.num_query_per_req
        ]
        starts = torch.stack((anchors, positions), 1).tolist()
        scheduled = []
        for i, (req_id, (anchor, position)) in enumerate(zip(input_batch.req_ids, starts)):
            self.pending.pop(req_id, None)
            path_ids = []
            settings = self.requests.get(req_id)
            if settings is not None:
                end, stops = settings
                depth = min(
                    self.policy.max_verify_depth or self.num_speculative_steps,
                    self.max_model_len - position - 1,
                    end - position - 1,
                )
                if depth > 0 and position >= input_batch.prefill_len_np[i] and anchor not in stops:
                    tree = self._make_tree(i, anchor, position, blind_ids[i], depth, stops, self._blind_metadata)
                    path_ids = tree.tokens[1:]
                    self.pending[req_id] = tree
                    output[i, : len(path_ids)] = output.new_tensor(path_ids)
            scheduled.append(path_ids)
        self.scheduled_trees = DraftTokenIds(list(input_batch.req_ids), scheduled)
        return output

    def prepare_tree_verification(self, batch, metadata):
        self.active = []
        self.gather = None
        self.target_attention = None
        self.tree_profile = None
        if not batch.num_draft_tokens:
            return
        segments = []
        changed_positions = False
        for i, req in enumerate(batch.req_ids):
            start, end = map(int, batch.query_start_loc_np[i : i + 2])
            context = int(batch.num_computed_tokens_np[i])
            seg = TreeSegment(i, start, end, context)
            n = int(batch.num_draft_tokens_per_req[i])
            if n:
                tree = self.pending.pop(req)
                if end - start != n + 1 or n >= len(tree.tokens):
                    raise RuntimeError("scheduled DFlex tree and worker layout disagree")
                rows = range(n + 1)
                if self.paged_verification:
                    # A single repair request owns the whole decode batch.
                    # Its chain positions and RoPE buffers are already correct.
                    seg.visible, positions = self.verification_layout(tree, context, batch.positions.dtype)
                    if positions is not None:
                        batch.positions[start:end].copy_(positions)
                        changed_positions = True
                else:
                    seg.visible = ancestor_mask(tree, rows, rows, self.device)
                    batch.positions[start:end] = batch.positions.new_tensor(tree.depths[: n + 1]) + context
                    changed_positions = True
                self.active.append((i, start, n + 1, tree))
            segments.append(seg)
        # Only the prepared FULL graph path can postpone RoPE until replay.
        if changed_positions and getattr(batch, "repair_tables", None) is None:
            update_cos_sin(batch.positions)
        self.target_attention = TreeAttention(segments, write_target=True)
        if self.paged_verification:
            self.target_attention.block_tables = {name: meta.block_tables for name, meta in metadata.items()}
        if self.active and self.policy.profile_tree_rounds:
            self.tree_profile = TreeVerificationProfile()
        for meta in metadata.values():
            meta.dflex_tree = self.target_attention
        if self.policy.log_rounds:
            torch.npu.synchronize()
            self.verify_start = time.perf_counter()
            logger.info("DFlex target_batch rows=%d padded=%d", batch.num_tokens, batch.num_tokens_after_padding)

    def select_target_path(self, batch, logits):
        if not self.active:
            return
        profile = self.tree_profile
        predictions_device = logits.argmax(-1)
        if profile:
            profile.mark("target_argmax")
        winners = predictions_device.tolist()
        if profile:
            profile.mark("predictions_to_host", device=False)
        dest, source = [], []
        queued_commit = False
        for idx, start, count, tree in self.active:
            offset = int(batch.cu_num_logits_np[idx])
            prediction = winners[offset : offset + count]
            path = tree.accept(prediction, count)
            original_gain = None
            if self.policy.log_rounds and not self.paged_verification:
                repairs = self.repair_coverage.pop(batch.req_ids[idx])
                original_gain = len(path) - 1 - repairs.matching_depth(tree.tokens[j] for j in path[1:])
            end, stops = self.requests[batch.req_ids[idx]]
            if self.paged_verification and self.policy.repair.full_verify_width and not stops:
                # Reserve the last output for the sampler's prediction from
                # its parent. The sentinel below stops any further matches.
                remaining = end - int(batch.num_computed_tokens_np[idx]) - 1
                if remaining <= 0:
                    raise RuntimeError("DFlex verification has no remaining output tokens")
                if len(path) > remaining:
                    path = path[:remaining]
            if len(path) > 1 and (
                tree.tokens[path[-1]] in stops or batch.num_computed_tokens_np[idx] + len(path) >= end
            ):
                # Emit the terminal match directly from its parent. No bonus
                # and no persistent KV entry are needed after a terminal token.
                path.pop()
            length = len(path)
            # Parents precede children in packed storage. Once a path skips a
            # sibling, only the suffix from that point needs to move.
            first = next((i for i, node in enumerate(path) if node != i), length)
            if first < length:
                moved = path[first:]
                if self.paged_verification:
                    self.committed_path = path
                src = [start + j for j in moved]
                dest.extend(range(start + first, start + length))
                source.extend(src)
            if profile:
                profile.mark("cpu_path_and_indices", device=False)
            if first < length:
                logit_rows = [offset + j for j in moved]
                if self.paged_verification and start == offset:
                    # Reuse the same device indices for the logits, inputs,
                    # positions, KV and hidden states of this one request.
                    self.gather = self._upload([dest, source], torch.long).unbind()
                    src = logit_rows = self.gather[1]
                    if getattr(self, "_stage_commit", False):
                        self._enqueue_commit()
                        queued_commit = True
                logits[offset + first : offset + length] = logits[logit_rows]
                if profile:
                    profile.mark("logits_reorder")
                batch.input_ids[start + first : start + length] = batch.input_ids[src]
                if profile:
                    profile.mark("input_ids_reorder")
                batch.positions[start + first : start + length] = batch.positions[src]
                if profile:
                    profile.mark("positions_reorder")
            if length < count and (not self.paged_verification or tree.tokens[length] == prediction[path[-1]]):
                # The next slot represents a missing child. Force a mismatch
                # with this parent's actual argmax, even when a sibling has it.
                batch.input_ids[start + length] = (prediction[path[-1]] + 1) % logits.shape[-1]
                if profile:
                    profile.mark("rejection_sentinel")
            if profile:
                profile.rounds.append(dict(
                    request=batch.req_ids[idx], committed_rows=length, moved_rows=length - first,
                ))
            if self.policy.log_rounds:
                logger.info(
                    "DFlex request=%s scheduled_nodes=%d accepted=%d committed=%d target_rows=%d "
                    "original_gain=%s moved_rows=%d",
                    batch.req_ids[idx],
                    count - 1,
                    length - 1,
                    length,
                    count,
                    original_gain,
                    length - first,
                )
            if profile:
                profile.mark("round_bookkeeping", device=False)
        if source and not queued_commit:
            if self.gather is None:
                self.gather = (torch.tensor(dest, device=self.device), torch.tensor(source, device=self.device))
            if profile:
                profile.mark("move_indices_to_device")
            self.target_attention.commit(*self.gather)
            if profile:
                profile.mark("kv_commit")
        if self.policy.log_rounds:
            torch.npu.synchronize()
            logger.info("DFlex stage=verify ms=%.3f", (time.perf_counter() - self.verify_start) * 1000)
            if profile:
                profile.mark("verify_logging", device=False)

    def compact_features(self, hidden, aux):
        profile = self.tree_profile
        if profile:
            profile.mark("sampler_return")
        if self.gather is not None:
            dest, source = self.gather
            seen = set()
            for h in (hidden, *(aux or ())):
                if h.data_ptr() in seen:
                    continue
                seen.add(h.data_ptr())
                h[dest] = h[source]
            if profile:
                profile.mark("feature_compaction")
        if profile:
            logger.info("DFlex tree profile %s", json.dumps({"rounds": profile.rounds, "stage_ms": profile.stage_ms}))
        self.tree_profile = None
        self.gather = None
        self.active = []
        self.target_attention = None
