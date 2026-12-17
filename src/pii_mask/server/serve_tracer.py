"""Optional GPU sidecar; the masking workers never import Torch or model code."""

import argparse
import hashlib
import logging
import os
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Protocol, cast

import torch
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModel

from pii_mask.server.tracer_inference import BatchedPredictor, Encoder
from pii_mask.tracer import (
    TRACER_MODEL,
    TRACER_REVISION,
    TracerBatchItem,
    TracerBatchResponse,
    TracerResponse,
)

logger = logging.getLogger(__name__)


class Predictor(Protocol):
    def detect(self, texts: Sequence[str]) -> list[TracerResponse]: ...


class Health(BaseModel):
    model: str
    revision: str
    pid: int


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=1_000_000)
    revision: str


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[str] = Field(min_length=1, max_length=64)
    revision: str


def detection_handler(model: Predictor, revision: str) -> type[BaseHTTPRequestHandler]:
    def detect(texts: list[str], requested_revision: str) -> list[TracerResponse]:
        if requested_revision != revision or any(
            len(text) > 1_000_000 for text in texts
        ):
            raise ValueError("Requested checkpoint differs from loaded model")
        return model.detect(texts)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def send_body(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path not in {"/detect", "/detect-batch"}:
                self.send_body(404, b'{"error":"Unknown endpoint"}')
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_body(400, b'{"error":"Invalid content length"}')
                self.close_connection = True
                return
            if not 0 < length <= 4_000_000:
                self.send_body(413, b'{"error":"Invalid request size"}')
                self.close_connection = True
                return
            try:
                raw = self.rfile.read(length)
                if self.path == "/detect":
                    request = Request.model_validate_json(raw)
                    result = detect([request.text], request.revision)[
                        0
                    ].model_dump_json()
                else:
                    batch = BatchRequest.model_validate_json(raw)
                    responses = detect(batch.texts, batch.revision)
                    result = TracerBatchResponse(
                        results=tuple(
                            TracerBatchItem(
                                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                result=response,
                            )
                            for text, response in zip(
                                batch.texts, responses, strict=True
                            )
                        )
                    ).model_dump_json()
            except ValueError:
                self.send_body(400, b'{"error":"Invalid detector request or result"}')
                return
            except RuntimeError:
                logger.exception("Detector inference failed")
                self.send_body(503, b'{"error":"Detector inference unavailable"}')
                return
            self.send_body(200, result.encode())

        def do_GET(self) -> None:
            if self.path != "/health":
                self.send_body(404, b'{"error":"Unknown endpoint"}')
                return
            self.send_body(
                200,
                Health(model=TRACER_MODEL, revision=revision, pid=os.getpid())
                .model_dump_json()
                .encode(),
            )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8097)
    parser.add_argument("--revision", default=TRACER_REVISION)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--batch-tokens", type=int, default=32768)
    args = parser.parse_args()
    if len(args.revision) != 40 or any(
        c not in "0123456789abcdef" for c in args.revision
    ):
        raise ValueError("Use an immutable Hugging Face commit SHA")
    if args.cpu_threads < 1:
        raise ValueError("CPU threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    model = (
        AutoModel.from_pretrained(
            TRACER_MODEL,
            revision=args.revision,
            trust_remote_code=True,
            attn_implementation="sdpa",
            dtype="bfloat16",
        )
        .to("cuda")
        .eval()
    )
    server = ThreadingHTTPServer(
        (args.host, args.port),
        detection_handler(
            BatchedPredictor(
                cast(Encoder, model),
                args.revision,
                token_budget=args.batch_tokens,
            ),
            args.revision,
        ),
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
