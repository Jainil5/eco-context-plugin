"""nomic-embed-text without Ollama: the same v1.5 weights through ONNX Runtime on CPU.

For machines where Ollama cannot be installed or its registry is blocked. Texts are embedded raw (no
"search_query:" / "search_document:" prefix) because that is what Ollama received in every archived run.
Same weights, different runtime, so scores can move in the last digits; `scripts/bridge_check.py` compares a rerun
with an archived table before any new number is read against it.

Setup:  uv sync --extra onnx
        export ECO_ONNX_DIR=<dir holding onnx/model.onnx as model.onnx, and tokenizer.json,
                             both from huggingface.co/nomic-ai/nomic-embed-text-v1.5>
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

MAX_TOKENS = 2048          # Ollama's default context for this model


class OnnxNomicEmbeddings:
    """The two LangChain embedding methods this repo calls, over a local ONNX file."""

    def __init__(self, model_dir: str | Path, threads: int = 0, batch_tokens: int = 4096):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(model_dir)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")   # stay usable next to other jobs
        self.session = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.batch_tokens = batch_tokens
        self.model = "nomic-embed-text-v1.5-onnx"      # part of the cache key: never mixed with Ollama's vectors
        self._lock = threading.Lock()                  # one session, all cores: parallel calls would only thrash

    def _run(self, ids: list[list[int]]) -> np.ndarray:
        width = max(len(x) for x in ids)
        a = np.zeros((len(ids), width), dtype=np.int64)
        mask = np.zeros_like(a)
        for i, x in enumerate(ids):
            a[i, :len(x)], mask[i, :len(x)] = x, 1
        h = self.session.run(None, {"input_ids": a, "attention_mask": mask, "token_type_ids": np.zeros_like(a)})[0]
        v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)      # mean pooling, then unit length
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ids = [e.ids for e in self.tokenizer.encode_batch(list(texts))]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))         # similar lengths together: little padding
        out: list = [None] * len(ids)
        with self._lock:
            batch: list[int] = []
            for i in order + [None]:
                if batch and (i is None or len(ids[i]) * (len(batch) + 1) > self.batch_tokens):
                    for j, v in zip(batch, self._run([ids[k] for k in batch])):
                        out[j] = [round(float(x), 6) for x in v]
                    batch = []
                if i is not None:
                    batch.append(i)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
