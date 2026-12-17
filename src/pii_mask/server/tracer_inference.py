"""Continuously batched encoder execution and checkpoint-equivalent Viterbi decoding for PII-Tracer."""

import logging
import queue
import threading
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
import triton
import triton.language as tl
from numpy.typing import NDArray
from torch import Tensor

from pii_mask.tracer import (
    TRACER_MODEL,
    TracerEntity,
    TracerResponse,
    windows,
)

logger = logging.getLogger(__name__)

MAX_WINDOW_TOKENS = 4096


class Encoding(Protocol):
    input_ids: list[list[int]]
    offset_mapping: list[list[tuple[int, int]]]


class Tokenizer(Protocol):
    padding_side: str
    pad_token_id: int | None

    def __call__(
        self,
        texts: list[str],
        *,
        truncation: bool,
        return_offsets_mapping: bool,
    ) -> Encoding: ...


class Decoder(Protocol):
    id2label: dict[int, str]
    transition_mask: Tensor
    b_bias: Tensor
    e_bias: Tensor


class ModelOutput(Protocol):
    logits: Tensor


class Encoder(Protocol):
    tokenizer: Tokenizer
    viterbi: Decoder
    device: torch.device

    def __call__(self, *, input_ids: Tensor, attention_mask: Tensor) -> ModelOutput: ...


@dataclass(frozen=True)
class Window:
    text: str
    ids: tuple[int, ...]
    offsets: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Job:
    window: Window
    result: "Future[list[TracerEntity]]"


STATE_BLOCK = tl.constexpr(64)


@triton.jit
def viterbi_kernel(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    transitions: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    back: torch.Tensor,
    path: torch.Tensor,
    steps: int,
    labels: int,
) -> None:
    # One program per sequence, in the reference decoder's float32 operation order
    # and first-index tie-break, so batched GPU decoding returns identical paths.
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    states = tl.arange(0, STATE_BLOCK)
    real = states < labels
    table = tl.load(
        transitions + states[:, None] * labels + states[None, :],
        mask=real[:, None] & real[None, :],
        other=float("-inf"),
    )
    emissions = logits + row * steps * labels
    pointers = back + row * steps * STATE_BLOCK
    scores = tl.load(emissions + states, mask=real, other=float("-inf")) + tl.load(
        start + states, mask=real, other=float("-inf")
    )
    for step in range(1, length):
        candidates = scores[:, None] + table
        best = tl.max(candidates, axis=0)
        previous = tl.argmax(candidates, axis=0, tie_break_left=True)
        tl.store(pointers + step * STATE_BLOCK + states, previous.to(tl.int8))
        scores = (
            tl.load(emissions + step * labels + states, mask=real, other=float("-inf"))
            + best
        )
    final = scores + tl.load(end + states, mask=real, other=float("-inf"))
    current = tl.argmax(final, axis=0, tie_break_left=True)
    tl.debug_barrier()
    for offset in range(1, length):
        step = length - offset
        tl.store(path + row * steps + step, current)
        current = tl.load(pointers + step * STATE_BLOCK + current).to(tl.int32)
    tl.store(path + row * steps, current)


class Viterbi:
    """Preserve the checkpoint's transition scores, constraints and first-index ties."""

    def __init__(self, decoder: Decoder, device: torch.device) -> None:
        self.labels = tuple(decoder.id2label[i] for i in range(len(decoder.id2label)))
        # The pinned checkpoint rebuilds this constant table for every document.
        transitions: NDArray[np.float32] = np.full(
            (len(self.labels), len(self.labels)), -np.inf, dtype=np.float32
        )
        transitions[decoder.transition_mask.bool().cpu().numpy()] = 0.0
        for index, label in enumerate(self.labels):
            if label.startswith("B-"):
                transitions[:, index] += float(decoder.b_bias)
            if label.startswith("E-"):
                transitions[index, :] += float(decoder.e_bias)
        start = [
            0 if label == "O" or label.startswith(("B-", "S-")) else -np.inf
            for label in self.labels
        ]
        end = [
            0 if label == "O" or label.startswith(("E-", "S-")) else -np.inf
            for label in self.labels
        ]
        self.transitions = torch.from_numpy(transitions).to(device)
        self.start = torch.tensor(start, dtype=torch.float32, device=device)
        self.end = torch.tensor(end, dtype=torch.float32, device=device)
        self._use_triton = True

    def _paths_torch(self, logits: Tensor, lengths: Tensor) -> NDArray[np.int32]:
        """Exact checkpoint-equivalent PyTorch Viterbi fallback when Triton cannot compile."""
        rows, steps, _ = logits.shape
        back = torch.empty((rows, steps, logits.shape[2]), dtype=torch.int64, device=logits.device)
        score = logits[:, 0, :] + self.start.unsqueeze(0)
        trans = self.transitions.unsqueeze(0)
        for t in range(1, steps):
            cand = score.unsqueeze(2) + trans
            best_score, best_prev = cand.max(dim=1)
            next_score = best_score + logits[:, t, :]
            active = (t < lengths).unsqueeze(1)
            score = torch.where(active, next_score, score)
            back[:, t, :] = best_prev
        end_score = score + self.end.unsqueeze(0)
        best_last = end_score.argmax(dim=1)
        lengths_cpu = lengths.tolist()
        back_cpu = back.cpu().numpy()
        last_cpu = best_last.cpu().numpy()
        out = np.zeros((rows, steps), dtype=np.int32)
        for r in range(rows):
            n = int(lengths_cpu[r])
            if n <= 0:
                continue
            cur = int(last_cpu[r])
            out[r, n - 1] = cur
            for t in range(n - 1, 0, -1):
                cur = int(back_cpu[r, t, cur])
                out[r, t - 1] = cur
        return out

    def paths(self, logits: Tensor, lengths: Tensor) -> NDArray[np.int32]:
        """Decode a right-padded [B, T, C] float32 batch; positions past a length stay zero."""
        if not bool(torch.isfinite(logits).all()):
            raise ValueError("Invalid detector logits")
        rows, steps, labels = logits.shape
        if self._use_triton:
            try:
                back = torch.empty(
                    (rows, steps, STATE_BLOCK.value), dtype=torch.int8, device=logits.device
                )
                path = torch.zeros((rows, steps), dtype=torch.int32, device=logits.device)
                viterbi_kernel[(rows,)](
                    logits.contiguous(),
                    lengths.to(torch.int32),
                    self.transitions,
                    self.start,
                    self.end,
                    back,
                    path,
                    steps,
                    labels,
                )
                return path.cpu().numpy()
            except RuntimeError:
                logger.warning("Triton Viterbi unavailable; falling back to PyTorch Viterbi")
                self._use_triton = False
        return self._paths_torch(logits, lengths)

    def entities(self, path: NDArray[np.int32], window: Window) -> list[TracerEntity]:
        labels = [self.labels[i] for i in path[: len(window.ids)].tolist()]
        result: list[TracerEntity] = []
        index = 0
        while index < len(labels):
            label = labels[index]
            left, right = window.offsets[index]
            index += 1
            if not label.startswith(("B-", "S-")):
                continue
            kind = label[2:]
            if label.startswith("B-"):
                while index < len(labels):
                    inner = labels[index]
                    if inner not in ("I-" + kind, "E-" + kind):
                        break
                    right = window.offsets[index][1]
                    index += 1
                    if inner.startswith("E-"):
                        break
            if not 0 <= left <= right <= len(window.text):
                raise ValueError("Invalid detector token offsets")
            while left < right and window.text[left].isspace():
                left += 1
            while right > left and window.text[right - 1].isspace():
                right -= 1
            if left < right:
                result.append(
                    TracerEntity(
                        start=left,
                        end=right,
                        text=window.text[left:right],
                        label=kind,
                    )
                )
        return result


class BatchedPredictor:
    """Request threads tokenize; one engine thread batches windows across all in-flight requests."""

    def __init__(
        self, model: Encoder, revision: str, *, token_budget: int = 32768
    ) -> None:
        if token_budget < MAX_WINDOW_TOKENS:
            raise ValueError("Invalid detector batch limits")
        if model.tokenizer.padding_side != "right":
            raise ValueError("Detector batching requires right padding")
        self.model = model
        self.revision = revision
        self.token_budget = token_budget
        if model.tokenizer.pad_token_id is None:
            raise ValueError("Detector batching requires a padding token")
        self.pad = model.tokenizer.pad_token_id
        self.decoder = Viterbi(model.viterbi, model.device)
        # Fast tokenizers mutate their padding/truncation state on every call.
        self.tokenizing = threading.Lock()
        self.jobs: queue.SimpleQueue[Job] = queue.SimpleQueue()
        threading.Thread(target=self.serve, name="tracer-engine", daemon=True).start()

    def encode(self, texts: list[str]) -> list[Window]:
        with self.tokenizing:
            encoded = self.model.tokenizer(
                texts, truncation=False, return_offsets_mapping=True
            )
        return [
            Window(
                text=text,
                ids=tuple(ids),
                offsets=tuple((int(left), int(right)) for left, right in offsets),
            )
            for text, ids, offsets in zip(
                texts, encoded.input_ids, encoded.offset_mapping, strict=True
            )
        ]

    def detect(self, texts: Sequence[str]) -> list[TracerResponse]:
        # Every whole text is the first window candidate, so one batch call usually
        # tokenizes each window exactly once; only oversized texts encode again.
        known = {
            window.text: window for window in self.encode(list(dict.fromkeys(texts)))
        }

        def window(value: str) -> Window:
            if value not in known:
                known[value] = self.encode([value])[0]
            return known[value]

        coverage = [
            windows(text, lambda value: len(window(value).ids)) for text in texts
        ]
        placed = [
            (owner, start, window(texts[owner][start:end]))
            for owner, spans in enumerate(coverage)
            for start, end in spans
        ]
        if any(len(item.ids) > MAX_WINDOW_TOKENS for _, _, item in placed):
            raise ValueError("Detector window exceeds its token limit")
        jobs = [Job(window=item, result=Future()) for _, _, item in placed]
        for job in jobs:
            match job.window.ids:
                case ():
                    job.result.set_result([])
                case _:
                    self.jobs.put(job)
        entities: list[dict[tuple[int, int, str], TracerEntity]] = [{} for _ in texts]
        for (owner, start, _), job in zip(placed, jobs, strict=True):
            for span in job.result.result():
                left, right = start + span.start, start + span.end
                entities[owner][left, right, span.label] = TracerEntity(
                    start=left,
                    end=right,
                    text=texts[owner][left:right],
                    label=span.label,
                )
        return [
            TracerResponse(
                model=TRACER_MODEL,
                revision=self.revision,
                offset_unit="unicode_codepoints",
                coverage=spans,
                entities=tuple(found[key] for key in sorted(found)),
            )
            for spans, found in zip(coverage, entities, strict=True)
        ]

    def batches(self, pending: list[Job]) -> list[list[Job]]:
        result: list[list[Job]] = []
        batch: list[Job] = []
        for job in sorted(pending, key=lambda item: len(item.window.ids)):
            if batch and (len(batch) + 1) * len(job.window.ids) > self.token_budget:
                result.append(batch)
                batch = []
            batch.append(job)
        if batch:
            result.append(batch)
        return result

    def infer(self, batch: list[Job]) -> None:
        width = len(batch[-1].window.ids)
        ids = torch.full((len(batch), width), self.pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, job in enumerate(batch):
            size = len(job.window.ids)
            ids[row, :size] = torch.tensor(job.window.ids, dtype=torch.long)
            mask[row, :size] = 1
        with torch.inference_mode():
            output = self.model(
                input_ids=ids.to(self.model.device, non_blocking=True),
                attention_mask=mask.to(self.model.device, non_blocking=True),
            )
            paths = self.decoder.paths(
                output.logits.float(), mask.sum(dim=1).to(self.model.device)
            )
        for row, job in enumerate(batch):
            job.result.set_result(self.decoder.entities(paths[row], job.window))

    def serve(self) -> None:
        while True:
            pending = [self.jobs.get()]
            while not self.jobs.empty():
                pending.append(self.jobs.get())
            for batch in self.batches(pending):
                try:
                    self.infer(batch)
                # The engine thread outlives any batch; each request re-raises its error.
                except Exception as error:
                    logger.exception("detector_batch_failed windows=%d", len(batch))
                    for job in batch:
                        if not job.result.done():
                            job.result.set_exception(error)
