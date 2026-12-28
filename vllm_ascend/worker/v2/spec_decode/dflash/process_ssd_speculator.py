# SPDX-License-Identifier: Apache-2.0
"""Verify on the target while an owned process drafts on a selected Ascend device."""

import copy
from dataclasses import asdict
from typing import NamedTuple

import torch
from vllm.config import CompilationMode, CUDAGraphMode
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.spec_decode.dflex_ssd import CacheMatch
from vllm.v1.spec_decode.dflex_tree import TokenTree

from .process_ssd_ipc import DraftProcess
from .split_ssd_speculator import SplitDFlexSSDSpeculator
from .ssd_speculator import Chain, DFlexSSDSpeculator
from .ssd_verification import PreparedBatch


class TreeProposal(NamedTuple):
    position: int
    tree: TokenTree

    @property
    def anchor(self):
        return self.tree.tokens[0]


class DraftStep(NamedTuple):
    req: str
    hit: Chain | TreeProposal | None = None
    fresh_seq: int | None = None
    anchor: int | None = None
    position: int | None = None
    defer: bool = False
    reserved: int = 0


class ProcessCandidates:
    def __init__(self, process, seq):
        self.process = process
        self.seq = seq
        self.rows = None

    @property
    def ready(self):
        return self

    def query(self):
        self.rows = self.process.result(self.seq, timeout=0)
        if self.rows is None:
            self.process.request("cancel", self.seq)
            return False
        return True

    def lookup(self, proposal, committed):
        cuts, matches = self.rows
        accepted = len(committed) - 1
        if committed[:-1] != proposal[:accepted]:
            raise RuntimeError("DFlex verification disagrees with the scheduled proposal")
        row = matches.get(f"{accepted}:{committed[-1]}")
        if row is None:
            reason = "wrong_token" if accepted in cuts else "wrong_cut"
            return CacheMatch([], 0, reason), cuts
        return CacheMatch(*row), cuts


def child_engine_args(config):
    model = config.model_config
    spec = config.speculative_config
    policy = asdict(spec.dflex_tree)
    # The child sees just one NPU and owns its own private page table.
    policy.update(draft_process=False, draft_cpu_cores=None, draft_device_index=None)
    if policy["mode"] == "repair":
        # The child initializes a standard local SSD model and page table.
        # The private repair passes receive the parent policy separately.
        policy.update(mode="ssd", repair=None, max_verify_nodes=None, log_rounds=False)
    draft = dict(
        method="dflex",
        model=spec.model,
        revision=spec.revision,
        code_revision=spec.code_revision,
        num_speculative_tokens=spec.num_speculative_tokens,
        enforce_eager=True,
        dflex_tree=policy,
        kv_cache_dtype=spec.kv_cache_dtype,
    )
    if spec.attention_backend is not None:
        draft["attention_backend"] = spec.attention_backend.name
    # The auxiliary engine initializes the same draft weights, including any shared
    # target embedding/head. Its target is idle once the worker has started.
    return dict(
        model=model.model,
        revision=model.revision,
        code_revision=model.code_revision,
        trust_remote_code=model.trust_remote_code,
        hf_overrides=model.hf_overrides,
        download_dir=config.load_config.download_dir,
        load_format=config.load_config.load_format,
        speculative_config=draft,
        dtype="bfloat16",
        seed=model.seed,
        enforce_eager=True,
        distributed_executor_backend="uni",
        tensor_parallel_size=1,
        max_num_seqs=1,
        max_model_len=model.max_model_len,
        max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
        async_scheduling=False,
        enable_prefix_caching=False,
        generation_config="vllm",
        block_size=config.cache_config.block_size,
        kv_cache_dtype=config.cache_config.cache_dtype,
        gpu_memory_utilization=config.cache_config.gpu_memory_utilization,
        kv_cache_memory_bytes=config.cache_config.kv_cache_memory_bytes,
        # Keep the inherited or explicitly assigned CPU mask through engine startup.
        additional_config={**(config.additional_config or {}), "enable_cpu_binding": False},
    )


def use_draft_graphs(config):
    if config.model_config.enforce_eager:
        return False
    spec = config.speculative_config
    compilation = config.compilation_config
    tree = spec.dflex_tree
    if tree.mode == "repair":
        size = tree.node_capacity(spec.num_speculative_tokens) + 1
        if (
            compilation.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or size not in (compilation.cudagraph_capture_sizes or ())
        ):
            raise ValueError("DFlex repairs require FULL_DECODE_ONLY with the packed target width")
        return not spec.enforce_eager
    if (
        compilation.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        or spec.num_speculative_tokens + 1 not in (compilation.cudagraph_capture_sizes or ())
    ):
        raise ValueError("DFlex process SSD requires FULL_DECODE_ONLY with a full-width target capture")
    if spec.enforce_eager:
        return False
    if (
        tree.scoring_method != "ar-prefix"
        or tree.redraft_method != "ar-correction"
        or not tree.pack_ssd_refill
        or tree.successor_length not in (None, spec.num_speculative_tokens)
    ):
        raise ValueError(
            "DFlex draft graphs require ar-prefix scoring, ar-correction and full-width packed refill. "
            "Set enforce_eager=true in the speculative config for target graphs only."
        )
    return True


class ProcessDFlexSSDSpeculator(DFlexSSDSpeculator):
    observe_ssd_verification = SplitDFlexSSDSpeculator.observe_ssd_verification
    verification_inputs = None

    def __init__(self, config, device):
        if config.scheduler_config.max_num_seqs != 1 or config.cache_config.enable_prefix_caching:
            raise ValueError("DFlex draft_process requires --max-num-seqs 1 and --no-enable-prefix-caching")
        if not config.cache_config.kv_cache_memory_bytes:
            raise ValueError("Set --kv-cache-memory-bytes to a per-engine KV budget for draft_process")
        if (
            config.model_config.dtype != torch.bfloat16
            or config.model_config.enable_sleep_mode
            or config.model_config.quantization
            or config.speculative_config.draft_model_config.quantization
        ):
            raise ValueError("DFlex draft_process requires unquantized BF16 weights and sleep mode disabled")
        self.draft_graphs = use_draft_graphs(config)
        if self.draft_graphs:
            # The parent never runs the live drafter. Disable the ordinary
            # DFlash capture here without changing the target engine config.
            config = copy.copy(config)
            config.compilation_config = copy.copy(config.compilation_config)
            config.compilation_config.mode = CompilationMode.NONE
            config.speculative_config = copy.copy(config.speculative_config)
            config.speculative_config.enforce_eager = True
        super().__init__(config, device)
        self.process = None
        self.sampled_rows = []
        self._feature_buffer: torch.Tensor | None = None
        self._spare_features: torch.Tensor | None = None
        self._proposal_buffer = torch.empty_like(self.draft_tokens, device="cpu", pin_memory=True)
        self._proposal_row = self._proposal_buffer.numpy()[0]
        self._proposal_copied = None
        self._deferred_step: DraftStep | None = None
        self._draft_placeholders = torch.full_like(self.draft_tokens, -1)

    def set_attn(self, *args, **kwargs):
        super().set_attn(*args, **kwargs)
        if self.process is None:
            index = self.device.index if self.device.index is not None else torch.npu.current_device()
            if self.policy.draft_device_index is not None:
                if self.policy.draft_device_index == index:
                    raise ValueError("Omit draft_device_index to share the target NPU")
                index = self.policy.draft_device_index
                if index >= torch.npu.device_count():
                    raise ValueError(f"DFlex SSD draft_device_index={index} is outside the visible NPU list")
            self.process = DraftProcess(
                child_engine_args(self.vllm_config), index, self.policy.draft_cpu_cores,
                draft_graphs=self.draft_graphs,
                repair=asdict(self.policy) if self.policy.mode == "repair" else None,
            )

    def shutdown_pipeline(self):
        try:
            if self.process is not None:
                self.process.close()
        finally:
            super().shutdown_pipeline()

    def discard_request(self, req_id):
        if self.verification_inputs is not None:
            self.verification_inputs.clear()
        step = self._deferred_step
        if step is not None and step.req == req_id:
            self._deferred_step = None
            # Drain even an aborted request, including any worker exception.
            self.process.result(step.fresh_seq)
        super().discard_request(req_id)

    def _submit_successors(self, batch, index, chain, start, end, deadline):
        req = batch.req_ids[index]
        score = batch.ssd_score if isinstance(batch, PreparedBatch) else None
        if score is None or score.req != req or score.chain != chain:
            score = [req, asdict(chain)]
        seq = self.process.request("score", score)
        self.process.prefetch(seq, self.executor)
        if self.verification_inputs is not None:
            # Order private slot lookahead after this step's block table writes
            # and past use of the staging area, but before target replay.
            self.side.wait_stream(torch.npu.current_stream())
        return ProcessCandidates(self.process, seq)

    @staticmethod
    def _pack_step_features(sources, start, end):
        features = SplitDFlexSSDSpeculator._pack_features(sources, [(start, end)])
        if features.dtype != torch.bfloat16:
            raise ValueError("DFlex draft process expects BF16 target features")
        return features

    def stage_ssd_features(self, batch, last_hidden_states, aux_hidden_states, copy_stream):
        """Copy this decode's scheduled rows before the sampler selects a prefix."""
        (req,) = batch.req_ids
        if req not in self.requests or req in self.terminal:
            return None
        start, end = map(int, batch.query_start_loc_np[:2])
        capacity = getattr(self, "feature_capacity", self.num_speculative_steps) + 1
        if not 0 < end - start <= capacity:
            return None

        # AsyncOutput records its event later on this same stream. The runner
        # keeps the source tensors alive until observe_ssd_output waits on it.
        copy_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(copy_stream):
            features = self._pack_step_features(aux_hidden_states or [last_hidden_states], start, end)
            if self._feature_buffer is None or self._feature_buffer.shape[1] != features.shape[1]:
                self._feature_buffer = torch.empty(
                    (capacity, features.shape[1]), dtype=features.dtype, device="cpu", pin_memory=True
                )
            staged = self._feature_buffer[: end - start]
            staged.copy_(features, non_blocking=True)
        return staged

    def observe_ssd_output(self, batch, output):
        """Match a single decode from the standard output copy before postprocessing."""
        (req,) = batch.req_ids
        if req not in self.requests:
            self.sampled_rows = []
            return
        # Decode rejects one position per unconsumed logit, including the
        # bonus position in the width. Short proposals use their actual width.
        width = int(batch.cu_num_logits_np[1] - batch.cu_num_logits_np[0])
        if self.verification_inputs is not None and req in self.inflight:
            _, candidates = self.inflight[req]
            self.verification_inputs.stage(batch, self.process.peek(candidates.seq))
        output.copy_event.synchronize()
        count = int(output.num_sampled_tokens_np[0])
        if not 1 <= count <= width:
            raise RuntimeError(f"Invalid DFlex decode count {count} for {width} logits")
        row = [count, *output.sampled_token_ids[0, :count].tolist()]
        self.sampled_rows = [[width - count, *row]]
        if self.inflight:
            self._match_ssd_verification(batch, [row])

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        *args,
        dummy_run=False,
        **kwargs,
    ):
        if dummy_run:
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                *args,
                dummy_run=True,
                **kwargs,
            )
        return self.finish_step(self.submit_step(input_batch, last_hidden_states, aux_hidden_states))

    def submit_step(self, input_batch, last_hidden_states, aux_hidden_states, staged_features=None) -> DraftStep:
        """Send committed features once. Only a fresh draft needs a reply."""
        (req,) = input_batch.req_ids
        if req not in self.requests or req in self.terminal:
            return DraftStep(req)
        (row,) = self.sampled_rows
        self.sampled_rows = []
        rejected, count = row[:2]
        start, end = map(int, input_batch.query_start_loc_np[:2])
        end -= rejected
        old = int(input_batch.num_computed_tokens_np[0])
        position = old + end - start
        stop_at, stops = self.requests[req]
        anchor = row[1 + count] if count else None
        if count and (position + 1 >= stop_at or anchor in stops):
            return DraftStep(req)

        hit = self.outcomes.pop(req, None)
        can_propose = count > 0 and position >= int(input_batch.prefill_len_np[0])
        if not can_propose or (hit is not None and (hit.anchor, hit.position) != (anchor, position)):
            hit = None
        blind = can_propose and hit is None
        if end <= start:
            raise RuntimeError("DFlex draft process received an empty committed feature range")
        if staged_features is None:
            features = self._pack_step_features(aux_hidden_states or [last_hidden_states], start, end)
            features = features.contiguous().cpu()
        else:
            # The output event has made this pinned prefix visible to the host.
            features = staged_features[: end - start]
        raw = memoryview(features.view(torch.uint8).numpy()).cast("B")
        width = self._deferred_width(position, stop_at, stops, staged_features) if blind else 0
        defer = width > 0
        payload = [req, old, position, features.shape[1], bool(aux_hidden_states), anchor, stop_at, sorted(stops)]
        if hit is not None and staged_features is not None and self.verification_inputs is not None:
            # Keep the sender's pinned storage out of the next D2H copy. The
            # ordered channel drains it before a second update can be queued.
            self.process.send_context([*payload, False, False], raw)
            self._feature_buffer, self._spare_features = self._spare_features, self._feature_buffer
            return DraftStep(req, hit)
        command = [*payload, blind, defer]
        # A repair worker can resolve an outstanding lookup on the same
        # ordered channel as the committed features. The verified bonus
        # is already in the header. Only its parent row is missing.
        parent = getattr(self, "_lookup_parent", None)
        if parent is not None:
            self._lookup_parent = None
            if not blind or not defer:
                raise RuntimeError("Deferred DFlex lookup lost its reserved slots")
            command.append(parent)
        seq = self.process.request("step", command, raw)
        return DraftStep(req, hit, seq if blind else None, anchor, position, defer, width)

    def _deferred_width(self, position, stop_at, stops, staged_features):
        if staged_features is None or position + 1 + self.num_speculative_steps > self.max_model_len:
            return 0
        return self.num_speculative_steps

    def finish_step(self, step: DraftStep) -> torch.Tensor:
        """Reserve a fixed-width miss or publish a proposal immediately."""
        if self.verification_inputs is not None:
            prepared = self.verification_inputs.select(step.req, step.hit)
            if prepared is not None and step.hit is not None:
                self.pending[step.req] = step.hit
                self.scheduled_trees = DraftTokenIds([step.req], [step.hit.tokens])
                return prepared
        if step.defer:
            if self._deferred_step is not None:
                raise RuntimeError("Unconsumed DFlex draft reply")
            self._deferred_step = step
            width = step.reserved or self.num_speculative_steps
            self.scheduled_trees = DraftTokenIds([step.req], [[-1] * width])
            return self._draft_placeholders
        hit = step.hit
        if step.fresh_seq is not None:
            tokens, odds = self.process.result(step.fresh_seq)
            if tokens:
                hit = Chain(step.anchor, step.position, tokens, odds)
        if hit is not None:
            self.pending[step.req] = hit
        return self._publish_paths([step.req], [hit.tokens if hit else []])

    def prepare_staged_verification(self, batch: PreparedBatch):
        """Launch worker scoring once the actual schedule has validated this hit."""
        if (
            batch.successors_submitted
            or batch.ssd_score is None
            or self._deferred_step is not None
            or self.policy.profile_ssd_rounds
            or self.inflight
            or self.pending.get(batch.req_ids[0]) != batch.ssd_score.chain
        ):
            return
        # Process SSD scoring needs only the chain and the ordered context
        # update. The target can build attention while the child scores it.
        super().prepare_tree_verification(batch, None)
        batch.successors_submitted = True

    def prepare_tree_verification(self, batch, metadata):
        if isinstance(batch, PreparedBatch) and batch.successors_submitted:
            return
        step = self._deferred_step
        if step is not None:
            self._complete_deferred_step(step, batch)
        super().prepare_tree_verification(batch, metadata)

    def _complete_deferred_step(self, step: DraftStep, batch):
        # The single-rank text runner has prepared attention and combined
        # the anchor with temporary draft slots. Both forward and rejection
        # sampling read batch.input_ids. Fill those slots on the same stream.
        if batch.req_ids != [step.req] or int(batch.num_computed_tokens_np[0]) != step.position:
            raise RuntimeError("Deferred DFlex proposal does not match the scheduled request or position")
        width = batch.num_draft_tokens
        start, end = map(int, batch.query_start_loc_np[:2])
        if not 0 <= width <= self.num_speculative_steps or end - start != width + 1:
            raise RuntimeError("Invalid deferred DFlex verification width")
        self._deferred_step = None
        tokens, odds = self.process.result(step.fresh_seq)
        if len(tokens) != self.num_speculative_steps or any(t < 0 or t >= self.vocab_size for t in tokens):
            raise RuntimeError("Invalid fixed-width DFlex draft reply")
        if width:
            draft = self._publish_paths([step.req], [tokens])
            batch.input_ids[start + 1 : end].copy_(draft[0, :width])
            self.pending[step.req] = Chain(step.anchor, step.position, tokens, odds)

    def _publish_paths(self, reqs, paths):
        """Upload one padded row while keeping the scheduler's exact token list."""
        (path,) = paths
        count = len(path)
        if count > self.num_speculative_steps:
            raise ValueError("DFlex proposal exceeds the configured draft width")
        if self._proposal_copied is None:
            self._proposal_copied = torch.npu.Event()
        else:
            # The previous nonblocking upload must release its source before
            # the CPU writes another proposal, even across request boundaries.
            self._proposal_copied.synchronize()
        self._proposal_row[:count] = path
        self._proposal_row[count:] = 0
        self.draft_tokens.copy_(self._proposal_buffer, non_blocking=True)
        self._proposal_copied.record()
        self.scheduled_trees = DraftTokenIds(list(reqs), paths)
        return self.draft_tokens
