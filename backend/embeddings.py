"""Lightweight ONNX Runtime embedder for sentence-transformers/all-MiniLM-L6-v2.

Produces the same 384-dim L2-normalized mean-pooled embeddings as
SentenceTransformer("all-MiniLM-L6-v2") without importing PyTorch or transformers.
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
ONNX_FILENAME = "onnx/model.onnx"
TOKENIZER_FILENAME = "tokenizer.json"
MAX_SEQ_LENGTH = 256


class OnnxEmbedder:
    """CPU ONNX Runtime wrapper matching SentenceTransformer.encode(text)."""

    def __init__(
        self,
        repo_id: str = MODEL_REPO,
        onnx_filename: str = ONNX_FILENAME,
        tokenizer_filename: str = TOKENIZER_FILENAME,
        max_length: int = MAX_SEQ_LENGTH,
    ) -> None:
        model_path = hf_hub_download(repo_id=repo_id, filename=onnx_filename)
        tokenizer_path = hf_hub_download(repo_id=repo_id, filename=tokenizer_filename)

        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(max_length=max_length)

        ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

    def encode(self, text: str) -> np.ndarray:
        encoded = self._tokenizer.encode(text)
        input_ids = np.array([encoded.ids], dtype=np.int64)
        attention_mask = np.array([encoded.attention_mask], dtype=np.int64)

        feeds = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.array([encoded.type_ids], dtype=np.int64)

        token_embeddings = self._session.run(None, feeds)[0]  # (1, seq_len, 384)
        mask = attention_mask[:, :, None].astype(np.float32)
        summed = (token_embeddings * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
        pooled = summed / counts
        norm = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norm, a_min=1e-12, a_max=None)
        return normalized[0]
