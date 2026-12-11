# SPDX-License-Identifier: Apache-2.0
"""DFlex SSD with the target and draft models on separate Ascend devices."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.spec_decode.dflex_tree import rejection_log_odds, truncate_at_stop
from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model

from vllm_ascend.worker.v2.spec_decode.pcp_utils import disable_profiling_chunk_for_draft

from .ssd_speculator import Chain, DFlexSSDSpeculator
from .tree_attention import TreeAttention, TreeSegment

logger = init_logger(__name__)


@dataclass
class DraftPages:
    host: dict[int, np.ndarray]
    ends: dict[int, int] = field(default_factory=dict)
    device: dict[int, torch.Tensor] = field(default_factory=dict)


class SplitDFlexSSDSpeculator(DFlexSSDSpeculator):
    def __init__(self, config, target_device):
        policy = config.speculative_config.dflex_tree
        index = policy.draft_device_index
        if index >= torch.npu.device_count():
            raise ValueError(f"DFlex SSD draft_device_index={index} is outside the visible NPU list")
        device = torch.device("npu", index)
        if device == target_device:
            raise ValueError("DFlex SSD draft_device_index must select a different NPU")
        if not (
            torch.npu.can_device_access_peer(target_device, device)
            and torch.npu.can_device_access_peer(device, target_device)
        ):
            raise ValueError(f"Two-card DFlex SSD requires NPU peer access between {target_device} and {device}")
        if config.cache_config.enable_prefix_caching:
            raise ValueError("Two-card DFlex SSD requires --no-enable-prefix-caching")
        if config.model_config.enable_sleep_mode or policy.profile_ssd_rounds:
            raise ValueError("Two-card DFlex SSD requires sleep mode and single-device round profiling to be disabled")
        if config.model_config.quantization or config.speculative_config.draft_model_config.quantization:
            raise ValueError("Two-card DFlex SSD requires unquantized model weights")
        with torch.npu.device(device):
            super().__init__(config, device)
        self.target_device = target_device
        self.target_copy_stream = torch.npu.Stream(device=target_device)
        self.target_draft_tokens = torch.empty_like(self.draft_tokens, device=target_device)
        self.pages: dict[str, DraftPages] = {}
        self.row_capacity: dict[int, int] = {}
        self.sampled_rows = []
        logger.info("DFlex SSD target device %s, dedicated draft device %s", target_device, device)

    def load_draft_model(self, target_model, target_attn_layer_names):
        with torch.npu.device(self.device), disable_profiling_chunk_for_draft(self.vllm_config):
            model = load_dflash_model(target_model, self.vllm_config, self.device)
            self.private_rope_cache = model.model.layers[0].self_attn.rotary_emb.cos_sin_cache.to(self.device)
            self.side.wait_stream(torch.npu.current_stream(self.device))
        return model

    def set_attn(self, *args, **kwargs):
        with torch.npu.device(self.device):
            super().set_attn(*args, **kwargs)
        self.row_capacity = {
            gid: self.block_tables.input_block_tables[gid].shape[1]
            // self.block_tables.blocks_per_kv_block[gid]
            for gid in sorted(set(self.layer_groups.values()))
        }
        self._blind_metadata = {name: SimpleNamespace() for name in self.layer_groups}

    def _submission_event(self):
        # The draft executor consumes only its own stream or owned copies.
        return None

    def fence_cache_access(self):
        # Draft pages and target pages are on different devices. The draft
        # executor orders draft writes and page reuse on its own stream.
        pass

    def discard_request(self, req_id):
        super().discard_request(req_id)
        self.pages.pop(req_id, None)

    def update_draft_pages(self, scheduler_output):
        if scheduler_output.kv_cache_block_copies:
            raise RuntimeError("Two-card DFlex SSD does not support KV cache block copies")
        if scheduler_output.new_block_ids_to_zero:
            self._submit(self.cache_zeroer.zero_block_ids, scheduler_output.new_block_ids_to_zero)
        replacements = scheduler_output.block_table_updates or {}
        for req in scheduler_output.scheduled_new_reqs:
            self._stage_pages(req.req_id, req.block_ids, overwrite=True)
        for req_id, blocks in replacements.items():
            self._stage_pages(req_id, blocks, overwrite=True)
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, blocks in zip(cached.req_ids, cached.new_block_ids, strict=True):
            if blocks is not None and req_id not in replacements:
                self._stage_pages(req_id, blocks, overwrite=False)

    def _stage_pages(self, req_id, blocks, *, overwrite):
        if req_id not in self.requests:
            return
        if overwrite:
            self.pages[req_id] = DraftPages({
                gid: np.empty(capacity, dtype=np.int32) for gid, capacity in self.row_capacity.items()
            })
        pages = self.pages[req_id]
        writes = []
        for gid, row in pages.host.items():
            start = pages.ends.get(gid, 0)
            new = blocks[gid]
            end = start + len(new)
            row[start:end] = new
            pages.ends[gid] = end
            if new:
                writes.append((gid, start, tuple(new)))
        if writes:
            self._submit(self._write_pages, pages, writes)

    def _upload(self, values, dtype):
        return torch.as_tensor(values, dtype=dtype).pin_memory().to(self.device, non_blocking=True)

    def _write_pages(self, pages, writes):
        for gid, start, blocks in writes:
            scale = self.block_tables.blocks_per_kv_block[gid]
            if gid not in pages.device:
                pages.device[gid] = torch.empty(
                    (1, self.row_capacity[gid] * scale), dtype=torch.int32, device=self.device
                )
            first = start * scale
            values = np.asarray(blocks, dtype=np.int32)
            if scale > 1:
                values = (values[:, None] * scale + np.arange(scale, dtype=np.int32)).reshape(-1)
            pages.device[gid][0, first:first + len(values)].copy_(self._upload(values, torch.int32))

    def _page_views(self, pages, position):
        return {
            gid: row[:, :self._num_kernel_pages(gid, position)]
            for gid, row in pages.device.items()
        }

    def _num_kernel_pages(self, gid, position):
        size = self.block_tables.kernel_block_sizes[gid]
        return (position + size - 1) // size

    def _submit_successors(self, batch, index, chain, start, end, deadline):
        return self._submit(self._draft_successors, self.pages[batch.req_ids[index]], chain, deadline)

    def _draft_successors(self, pages, chain, deadline):
        if not self._wait_for_refill_slot(deadline):
            return None
        # The scheduler's chain is already on the host. The target has no
        # device-side tokens or block tables to copy for this forward.
        ids = self._upload([chain.anchor, *chain.tokens], torch.long)
        tables = self._page_views(pages, chain.position)
        by_layer = {name: tables[gid] for name, gid in self.layer_groups.items()}
        return self._score_and_refill(chain, ids, self._blind_metadata, by_layer, deadline, None)

    def observe_ssd_verification(self, batch, sampled, num_sampled, num_rejected=None):
        if not any(req_id in self.requests for req_id in batch.req_ids):
            self.sampled_rows = []
            return
        assert num_rejected is not None
        # One host read provides both the existing SSD lookup key and the
        # exact committed feature range, including for chunked prefill.
        self.sampled_rows = torch.cat((num_rejected[:, None], num_sampled[:, None], sampled), dim=1).tolist()
        if self.inflight:
            self._match_ssd_verification(batch, (row[1:] for row in self.sampled_rows))

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                *args, dummy_run=False, **kwargs):
        sources = aux_hidden_states or [last_hidden_states]
        if dummy_run:
            with torch.npu.device(self.device), torch.npu.stream(self.side):
                self._warmup(input_batch.num_tokens, input_batch.num_reqs, sources, bool(aux_hidden_states))
                self.side.synchronize()
            return self.target_draft_tokens[:input_batch.num_reqs]
        return self._propose_split(input_batch, sources, bool(aux_hidden_states))

    def _warmup(self, num_tokens, num_reqs, sources, combine):
        features = torch.zeros(
            (num_tokens, sum(t.shape[-1] for t in sources)), dtype=sources[0].dtype, device=self.device
        )
        hidden = self.model.combine_hidden_states(features) if combine else features
        positions = torch.zeros(num_tokens, dtype=torch.long, device=self.device)
        self.model.precompute_and_store_context_kv(hidden, positions)
        width = num_reqs * self.num_speculative_steps
        ids = torch.zeros(width, dtype=torch.int32, device=self.device)
        draft = self._draft_forward(ids, torch.zeros_like(ids, dtype=torch.long), None, None, private_rope=True)
        self.model.compute_logits(draft)

    def _propose_split(self, batch, sources, combine):
        reqs = batch.req_ids
        paths = [[] for _ in reqs]
        ranges, positions, misses = [], [], []
        slots = {gid: [] for gid in self.row_capacity}
        width = self.num_speculative_steps
        for i, row in enumerate(self.sampled_rows):
            req = reqs[i]
            rejected, count = row[:2]
            if req not in self.requests or req in self.terminal:
                continue
            start = int(batch.query_start_loc_np[i])
            end = int(batch.query_start_loc_np[i + 1]) - rejected
            old_position = int(batch.num_computed_tokens_np[i])
            position = old_position + end - start
            stop_at, stops = self.requests[req]
            anchor = row[1 + count] if count else None
            if count and (position + 1 >= stop_at or anchor in stops):
                continue
            pages = self.pages[req]
            if end > start:
                if ranges and ranges[-1][1] == start:
                    ranges[-1] = (ranges[-1][0], end)
                else:
                    ranges.append((start, end))
                pos = np.arange(old_position, position, dtype=np.int64)
                positions.append(pos)
                for gid, values in slots.items():
                    size = self.block_tables.block_sizes[gid]
                    idx = pos // size
                    if idx[-1] >= pages.ends[gid]:
                        raise RuntimeError("DFlex SSD committed context exceeds its assigned draft pages")
                    blocks = pages.host[gid][idx]
                    values.append(np.where(blocks != 0, blocks * size + pos % size, -1))
            if not count or position < batch.prefill_len_np[i]:
                continue
            hit = self.outcomes.pop(req, None)
            if hit is not None and (hit.anchor, hit.position) == (anchor, position):
                self.pending[req] = hit
                paths[i] = hit.tokens
            else:
                misses.append((i, anchor, position, pages, stop_at, stops))
        self.sampled_rows = []

        if ranges:
            features = self._pack_features(sources, ranges)
            producer = self._event()
            # Positions and KV slots come from the CPU scheduler, in a single
            # small upload. Only the packed feature matrix crosses the link.
            layout = np.stack([np.concatenate(positions), *(np.concatenate(xs) for xs in slots.values())])
            self._submit(self._append_context, features, producer, layout, combine)
        if misses:
            paths_and_odds = self._submit(self._draft_misses, misses).result()
            for (i, anchor, position, _, _, _), (path, odds) in zip(misses, paths_and_odds, strict=True):
                if path:
                    self.pending[reqs[i]] = Chain(anchor, position, path, odds)
                    paths[i] = path

        self.scheduled_trees = DraftTokenIds(list(reqs), paths)
        tokens = self.target_draft_tokens[:len(reqs)]
        tokens.copy_(tokens.new_tensor([p + [0] * (width - len(p)) for p in paths]))
        return tokens

    @staticmethod
    def _pack_features(sources, ranges):
        if len(ranges) == 1:
            start, end = ranges[0]
            slices = [t[start:end] for t in sources]
            return torch.cat(slices, dim=-1) if len(slices) > 1 else slices[0].clone()
        rows = torch.tensor(
            [i for start, end in ranges for i in range(start, end)],
            device=sources[0].device,
            dtype=torch.long,
        )
        slices = [t.index_select(0, rows) for t in sources]
        return torch.cat(slices, dim=-1) if len(slices) > 1 else slices[0]

    def _append_context(self, features, producer, layout, combine):
        with torch.npu.stream(self.target_copy_stream):
            self.target_copy_stream.wait_event(producer)
            features.record_stream(self.target_copy_stream)
            received = features.to(self.device, non_blocking=True)
        metadata = self._upload(layout, torch.long)
        slots = dict(zip(self.row_capacity, metadata[1:].int().unbind(0), strict=True))
        hidden = self.model.combine_hidden_states(received) if combine else received
        layer_slots = [slots[self.layer_groups[name]] for name in self.model.get_draft_kv_cache_layer_names()]
        self.model.precompute_and_store_context_kv(hidden, metadata[0], layer_slots)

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
