# SPDX-License-Identifier: Apache-2.0
"""Stage the next exact-width split SSD decode while the target verifies."""

from typing import NamedTuple

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.triton_utils import HAS_TRITON
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_v1 import AscendAttentionMetadataBuilder, AscendAttentionState, AscendMetadata
from vllm_ascend.ops.triton.v2.spec_decode.activate_ssd import activate_ssd
from vllm_ascend.worker.v2.input_batch import AscendInputBatch

from .process_ssd_ipc import PreparedScore
from .ssd_speculator import Chain


class StagedAttention(NamedTuple):
    group: AttentionGroup
    builder: AscendAttentionMetadataBuilder
    metadata: AscendMetadata
    layers: dict[str, AscendMetadata]


class PreparedBatch(AscendInputBatch):
    """The graph's slot mapping has already been populated for this batch."""

    ssd_attention = None
    ssd_score: PreparedScore | None = None
    successors_submitted = False
    repair_tables = None

    def stage_attention(self, groups, *, repair=False):
        # Only the base FIA builder has this exact single-request layout.
        # Specialized backends, mixed groups and padding keep their builders.
        if not groups or len(groups) != 1 or len(groups[0]) != 1:
            return
        group = groups[0][0]
        builder = group.get_metadata_builder(0)
        q = self.num_tokens
        if (
            type(builder) is not AscendAttentionMetadataBuilder
            or type(builder.kv_cache_spec) is not FullAttentionSpec
            or builder.metadata_cls is not AscendMetadata
            or builder.pcp_enabled
            or (not repair and q > builder.decode_threshold)
            or builder.speculative_config is None
            or not builder.speculative_config.parallel_drafting
        ):
            return
        # As in AscendAttentionMetadataBuilder.build, parallel drafting uses
        # the device length tensor. The exact host lengths are already known.
        # These views are not read or written until the schedule is validated.
        # The ordinary builder classifies the one long query as one
        # prefill. Preserve its counters without copying seq_lens to CPU.
        wide = q > builder.decode_threshold
        metadata = AscendMetadata(
            num_actual_tokens=q,
            num_decode_tokens=0 if wide else q,
            num_decodes=int(not wide),
            num_prefills=int(wide),
            max_query_len=q,
            actual_seq_lengths_q=[q],
            seq_lens_list=self.seq_lens_cpu_upper_bound.tolist(),
            seq_lens=self.seq_lens,
            seq_lens_cpu=self.seq_lens,
            seq_lens_gpu=self.seq_lens,
            query_start_loc=self.cu_num_logits,
            query_start_loc_gpu=self.query_start_loc,
            attn_state=self.attn_state,
            attn_mask=builder.attn_mask_builder.get_attention_mask(True, builder.model_config),
            model_runner_type=builder.model_config.runner_type,
        )
        self.ssd_attention = StagedAttention(group, builder, metadata, dict.fromkeys(group.layer_names, metadata))


class Candidate(NamedTuple):
    batch: PreparedBatch
    score: PreparedScore
    row: int
    offset: int


class SSDVerificationInputs:
    """One staging area for a synchronous, single-request process SSD runner."""

    def __init__(self, buffers, tables, width, branches, max_model_len, side, attn_groups=None):
        self.attn_groups = attn_groups
        self.buffers = buffers
        self.tables = tables
        self.side = side
        self.width = width
        self.clear()

        device = buffers.input_ids.device
        # The next anchor starts at P+1 through P+width+1. The longest
        # continuation ends at P+2*width+1, inclusive.
        self.window = 2 * width + 1
        self.positions = torch.arange(max_model_len, device=device, dtype=buffers.positions.dtype)
        self.lengths = torch.arange(max_model_len + 1, device=device, dtype=torch.int32)
        self.slots = tables.slot_mappings.new_empty((tables.num_kv_cache_groups, self.window))
        self.ids = torch.empty((branches, width + 1), dtype=torch.int64, device=device)
        self.fused = (
            HAS_TRITON
            and device.type == "npu"
            and buffers.query_start_loc.numel() == 3
            and buffers.seq_lens.numel() == 1
            and all(t.is_contiguous() for t in (buffers.input_ids, buffers.positions, buffers.query_start_loc))
            and tables.slot_mappings.stride(1) == 1
        )
        self.host = torch.empty_like(self.ids, device="cpu", pin_memory=True)
        self.rows = self.host.numpy()
        self.uploaded = None

        # Each query contains a single anchor and w proposals. Ascend keeps
        # an extra boundary for FIA padding even when replay is exact.
        ends = np.arange(self.window + 1, dtype=np.int32)
        locations = np.stack((np.zeros_like(ends), ends, ends), axis=1)
        self.locations = torch.from_numpy(locations).to(device)
        indices = torch.arange(width + 1, device=device, dtype=torch.int64)
        mapping = torch.zeros_like(indices)
        local = indices.int()
        self.templates = {}
        for q in range(2, width + 2):
            self.templates[q] = dict(
                num_reqs=1,
                num_reqs_after_padding=1,
                idx_mapping=mapping[:1],
                expanded_idx_mapping=mapping[:q],
                expanded_local_pos=local[:q],
                num_scheduled_tokens=np.array([q], dtype=np.int32),
                num_tokens=q,
                num_tokens_after_padding=q,
                num_draft_tokens=q - 1,
                num_draft_tokens_per_req=np.array([q - 1], dtype=np.int32),
                query_start_loc=buffers.query_start_loc[:2],
                query_start_loc_np=locations[q, :2],
                seq_lens=buffers.seq_lens,
                seq_lens_np=buffers.seq_lens_np,
                dcp_local_seq_lens=None,
                has_prefill=False,
                input_ids=buffers.input_ids[:q],
                positions=buffers.positions[:q],
                is_padding=buffers.is_padding[:q],
                logits_indices=indices[:q],
                cu_num_logits=self.locations[q, :2],
                cu_num_logits_np=locations[q, :2],
                has_structured_output_reqs=False,
                prompt_lens=None,
            )

    def clear(self):
        self.candidates = {}
        self.selected = None
        self.retry_batch = None

    def stage(self, batch, reply):
        """Use only the committed block table and private storage until selection."""
        self.clear()
        if (
            len(batch.req_ids) != 1
            or batch.has_prefill
            or batch.has_structured_output_reqs
            or batch.idx_mapping_np[0] != 0
        ):
            return
        if not reply or not self._can_upload():
            # Retry only for a verified winner. Do not poll or delay the ordinary lookup.
            self.retry_batch = batch
            return
        _, matches = reply
        if len(matches) > len(self.rows):
            return
        rows = []
        for key, match in matches.items():
            accepted, anchor = map(int, key.split(":"))
            rows.append((accepted, anchor, match[0], match[4] if len(match) > 4 else None))
        self._stage_rows(batch, rows)

    def _can_upload(self):
        return self.uploaded is None or self.uploaded.query()

    def _stage_rows(self, batch, rows):
        first = int(batch.num_computed_tokens_np[0]) + 1
        tables = self.tables
        self.block_counts = tuple(map(int, tables.num_blocks.np[:, 0]))
        blocks = zip(self.block_counts, tables.kernel_block_sizes, strict=True)
        mapped = min(n * size for n, size in blocks)
        span = min(first + self.window, mapped, len(self.positions)) - first
        layouts = {}
        for accepted, anchor, tokens, odds in rows:
            q = len(tokens) + 1
            if (
                not tokens
                or q > self.width + 1
                or q > self.buffers.input_ids.numel()
                or q > self.buffers.positions.numel()
                or q > tables.slot_mappings.shape[1]
                or not 0 <= accepted <= batch.num_draft_tokens
                or accepted + q > span
            ):
                continue
            position = first + accepted
            shape = position, q
            if shape not in layouts:
                layouts[shape] = PreparedBatch(
                    **self.templates[q],
                    req_ids=batch.req_ids,
                    idx_mapping_np=batch.idx_mapping_np,
                    num_computed_tokens_np=np.array([position], dtype=np.int32),
                    seq_lens_cpu_upper_bound=torch.tensor([position + q], dtype=torch.int32, device="cpu"),
                    prefill_len_np=batch.prefill_len_np,
                    num_computed_prefill_tokens_np=batch.num_computed_prefill_tokens_np,
                    is_prefilling_np=batch.is_prefilling_np,
                    attn_state=batch.attn_state,
                )
                layouts[shape].stage_attention(self.attn_groups)
            row = len(self.candidates)
            self.rows[row, :q] = [anchor, *tokens]
            self.rows[row, q:] = 0
            chain = Chain(anchor, position, tokens.copy(), None if odds is None else odds.copy())
            score = PreparedScore(batch.req_ids[0], chain)
            self.candidates[position, anchor] = Candidate(layouts[shape], score, row, accepted)

        count = len(self.candidates)
        if not count:
            return
        # The side stream was ordered after the table writes before replay.
        # Join it even on a miss so the next scheduler step can reuse pages.
        with torch.npu.stream(self.side):
            self.ids[:count].copy_(self.host[:count], non_blocking=True)
            if self.uploaded is None:
                self.uploaded = torch.npu.Event()
            self.uploaded.record()
            tables.compute_slot_mappings(
                batch.idx_mapping, self.locations[span, :2], self.positions[first : first + span], span, out=self.slots
            )
        torch.npu.current_stream().wait_stream(self.side)

    def select(self, req, hit):
        """Only the normal greedy lookup may promote a staged candidate."""
        batch = self.retry_batch
        if hit is not None and batch is not None and batch.req_ids == [req] and self._can_upload():
            # The normal lookup has already consumed the reply. Stage just its winning row.
            accepted = hit.position - int(batch.num_computed_tokens_np[0]) - 1
            self._stage_rows(batch, [(accepted, hit.anchor, hit.tokens, hit.log_odds)])
        plan = self.candidates.get((hit.position, hit.anchor)) if hit is not None else None
        self.clear()
        if plan is None or plan.score.req != req or plan.score.chain != hit:
            return None
        self.selected = plan
        return self.ids[plan.row : plan.row + 1, 1:]

    def _same_prefix(self, appended):
        # update_requests has already appended these IDs with overwrite=False.
        # stage() bounded every slot by the old extent. Rewrites and resumes
        # are rejected separately, and prepare_attn gathers the updated tables.
        if appended is not None and len(appended) != len(self.block_counts):
            return False
        for i, expected in enumerate(self.block_counts):
            if appended is not None:
                expected += len(appended[i]) * self.tables.blocks_per_kv_block[i]
            if self.tables.num_blocks.np[i, 0] != expected:
                return False
        return True

    def consume(self, output, state, desc):
        """Validate the actual schedule before writing any capture-time buffer."""
        plan = self.selected
        self.selected = None
        if plan is None:
            return None
        batch = plan.batch
        req = batch.req_ids[0]
        q = batch.num_tokens
        position = int(batch.num_computed_tokens_np[0])
        cached = output.scheduled_cached_reqs
        if (
            state.has_prefill
            or state.req_ids != batch.req_ids
            or state.idx_mapping_np[0] != 0
            or state.num_tokens != q
            or desc.cg_mode != CUDAGraphMode.FULL
            or desc.num_reqs != 1
            or desc.num_tokens != q
            or desc.uniform_token_count != q
            or output.has_structured_output_requests
            or cached.req_ids != [req]
            or cached.num_computed_tokens[0] != position
            or cached.resumed_req_ids
            or output.block_table_updates
            or output.new_block_ids_to_zero
            or output.kv_cache_block_copies
            or not self._same_prefix(cached.new_block_ids[0])
            or req != plan.score.req
            or output.scheduled_spec_decode_tokens.get(req) != plan.score.chain.tokens
        ):
            return None

        # FULL graphs retain the addresses used at capture. Copy the selected
        # slices on the target stream, never redirect those buffers to views.
        batch.ssd_score = plan.score
        end = position + q
        batch.seq_lens_np[0] = end
        if self.fused:
            activate_ssd(
                self.ids, self.slots, self.buffers, self.tables.slot_mappings, plan.row, plan.offset, position, q
            )
            return batch
        self.buffers.query_start_loc.copy_(self.locations[q])
        batch.seq_lens.copy_(self.lengths[end : end + 1])
        batch.positions.copy_(self.positions[position:end])
        batch.input_ids.copy_(self.ids[plan.row, :q])
        self.tables.slot_mappings[:, :q].copy_(self.slots[:, plan.offset : plan.offset + q])
        return batch


class RepairVerificationInputs(SSDVerificationInputs):
    """Prepare a single scheduled tree from host state and exact-width templates."""

    def __init__(self, buffers, tables, spec, max_model_len, attn_groups):
        super().__init__(buffers, tables, spec.capacity, 1, max_model_len, spec.side, attn_groups)
        self.spec = spec
        self.activate = (
            self.fused and spec.policy.repair.fused_inputs
            and tables.num_kv_cache_groups == tables.cp_size == tables.max_num_reqs == 1
            and tables._slot_mapping_enabled == [True]
            and tables.kernel_block_sizes == tables.block_sizes
            and tables.block_tables[0].gpu.shape == tables.input_block_tables[0].shape
            and tables.block_tables[0].gpu.shape[1] <= 1024
            and tables.block_tables[0].gpu.is_contiguous()
            and tables.input_block_tables[0].is_contiguous()
            and spec.capacity < 128
        )

    def consume(self, output, state, desc):
        q = state.num_tokens
        if (
            q not in self.templates
            or state.has_prefill
            or len(state.req_ids) != 1
            or state.idx_mapping_np[0] != 0
            or desc.cg_mode != CUDAGraphMode.FULL
            or desc.num_reqs != 1
            or desc.num_tokens != q
            or desc.uniform_token_count != q
            or output.has_structured_output_requests
            or output.block_table_updates
            or output.new_block_ids_to_zero
            or output.kv_cache_block_copies
        ):
            return None
        req = state.req_ids[0]
        cached = output.scheduled_cached_reqs
        if cached.req_ids != [req] or cached.resumed_req_ids:
            return None
        position = cached.num_computed_tokens[0]
        end = position + q
        tokens = output.scheduled_spec_decode_tokens.get(req)
        if (
            not tokens
            or len(tokens) != q - 1
            or position <= 0
            or position < state.prefill_len_np[0]
            or end > len(self.positions)
            or q > self.buffers.input_ids.numel()
            or q > self.tables.slot_mappings.shape[1]
        ):
            return None
        spec = self.spec
        overlap = spec.policy.repair.overlap_lookup
        step = spec._deferred_step
        if step is not None:
            if step.req != req or step.position != position or tokens != [-1] * (q - 1):
                return None
            # Only this anchor is consumed before the deferred reply fills
            # the remaining positions in prepare_tree_verification().
            ids = [step.anchor]
        else:
            proposal = spec.pending.get(req)
            if proposal is None or proposal.position != position or proposal.tree.tokens[1:] != tokens:
                return None
            ids = proposal.tree.tokens
        batch = PreparedBatch(
            **self.templates[q],
            req_ids=state.req_ids,
            idx_mapping_np=state.idx_mapping_np,
            num_computed_tokens_np=np.array([position], dtype=np.int32),
            seq_lens_cpu_upper_bound=torch.tensor([end], dtype=torch.int32, device="cpu"),
            prefill_len_np=state.prefill_len_np,
            num_computed_prefill_tokens_np=state.num_computed_prefill_tokens_np,
            is_prefilling_np=state.is_prefilling_np,
            attn_state=AscendAttentionState.ChunkedPrefill,
        )
        batch.stage_attention(self.attn_groups, repair=overlap)
        if batch.ssd_attention is not None and batch.ssd_attention.metadata.num_prefills:
            spec.repair_stats["wide_meta"] += 1
        batch.seq_lens_np[0] = end
        if self.activate:
            from vllm_ascend.ops.triton.v2.spec_decode.activate_ssd import activate_repair

            pages = int(self.tables.num_blocks.np[0, 0])
            if (end - 1) // self.tables.kernel_block_sizes[0] < pages <= self.tables.input_block_tables[0].shape[1]:
                staged = spec.published_ids(proposal) if step is None else None
                anchor = step.anchor if step is not None and overlap else None
                if anchor is not None:
                    spec.repair_stats["scalar_anchor"] += 1
                elif staged is None:
                    staged = spec._upload(ids, batch.input_ids.dtype)
                else:
                    spec.repair_stats["reused_proposals"] += 1
                activate_repair(staged, self.buffers, self.tables, position, q, pages, anchor=anchor)
                batch.repair_tables = tuple(self.tables.input_block_tables)
                spec.repair_stats["fused_inputs"] += 1
                return batch
        self.buffers.query_start_loc.copy_(self.locations[q])
        batch.seq_lens.copy_(self.lengths[end : end + 1])
        batch.positions.copy_(self.positions[position:end])
        batch.input_ids[:len(ids)].copy_(spec._upload(ids, batch.input_ids.dtype))
        # Physical slots always follow packed storage order. Logical RoPE
        # depths are applied later, after computing slots from the live table.
        self.tables.compute_slot_mappings(batch.idx_mapping, batch.query_start_loc, batch.positions, q)
        spec.repair_stats["prepared"] += 1
        return batch
