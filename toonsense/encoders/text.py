"""Frozen multilingual text encoders.

Six encoders (the brief asks for >= 5 and lists "LaBSE or multilingual E5"; both are cheap to
extract with frozen weights, so both are included):

  xlmr_base   XLM-RoBERTa Base        mean pooling of last layer
  xlmr_large  XLM-RoBERTa Large       mean pooling of last layer
  mbert       multilingual BERT cased mean pooling of last layer
  banglabert  BanglaBERT (ELECTRA)    mean pooling; official BUET normaliser if installed
  labse       LaBSE                   pooler output, L2-normalised (documented usage of this port)
  me5_base    multilingual-E5 base    "query: " prefix, mean pooling, L2-normalised (model card usage)

Mean pooling is used for the MLM-pretrained encoders because their [CLS] vector is not trained
as a sentence representation. Memes with no detected text are encoded from the empty string
(the encoder sees only special tokens) - kept as-is rather than imputed.
"""
from __future__ import annotations

import gc
import unicodedata

import numpy as np

TEXT_ENCODERS: dict[str, dict] = {
    "xlmr_base": {"model_id": "FacebookAI/xlm-roberta-base", "pooling": "mean"},
    "xlmr_large": {"model_id": "FacebookAI/xlm-roberta-large", "pooling": "mean"},
    "mbert": {"model_id": "google-bert/bert-base-multilingual-cased", "pooling": "mean"},
    "banglabert": {"model_id": "csebuetnlp/banglabert", "pooling": "mean", "normalizer": "banglabert"},
    "labse": {"model_id": "setu4993/LaBSE", "pooling": "pooler", "l2": True},
    "me5_base": {"model_id": "intfloat/multilingual-e5-base", "pooling": "mean", "prefix": "query: ", "l2": True},
}

MAX_LENGTH = 128  # meme captions are short; truncation rate is recorded in meta()


def _banglabert_normalizer():
    """Official csebuetnlp normaliser if available, else NFKC (recorded in meta)."""
    try:
        from normalizer import normalize  # pip install git+https://github.com/csebuetnlp/normalizer

        return normalize, "csebuetnlp/normalizer"
    except ImportError:
        return (lambda s: unicodedata.normalize("NFKC", s)), "unicode-NFKC (fallback: csebuetnlp/normalizer not installed)"


def mean_pool(last_hidden, attention_mask):
    import torch

    m = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * m).sum(1) / torch.clamp(m.sum(1), min=1e-9)


class TextEncoder:
    modality = "text"

    def __init__(self, name: str, spec: dict):
        self.name, self.spec = name, spec
        self.model_id = spec["model_id"]
        self.model = self.tokenizer = None
        self.normalize, self.normalizer_name = (lambda s: s), "none"
        if spec.get("normalizer") == "banglabert":
            self.normalize, self.normalizer_name = _banglabert_normalizer()
        self._n_texts = self._n_truncated = self._n_tokens = self._n_unk = 0

    def load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        return self

    def prepare(self, texts: list[str]) -> list[str]:
        """Encoder-specific text preprocessing (normaliser + prefix)."""
        pre = self.spec.get("prefix", "")
        return [pre + self.normalize(t or "") for t in texts]

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        batch = self.prepare(texts)
        full = self.tokenizer(batch, add_special_tokens=True, truncation=False)["input_ids"]
        self._n_texts += len(full)
        self._n_truncated += sum(len(x) > MAX_LENGTH for x in full)
        enc = self.tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        special = set(self.tokenizer.all_special_ids)
        ids = enc["input_ids"][enc["attention_mask"].bool()].tolist()
        content = [i for i in ids if i not in special]
        self._n_tokens += len(content)
        if self.tokenizer.unk_token_id is not None:
            self._n_unk += sum(i == self.tokenizer.unk_token_id for i in content)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.inference_mode():
            out = self.model(**enc)
            if self.spec["pooling"] == "pooler":
                emb = out.pooler_output
            else:
                emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
            if self.spec.get("l2"):
                emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb.float().cpu().numpy()

    # ---- gradient-enabled path (explainability) ----
    def tokenize(self, texts: list[str]):
        """Tokenise prepared texts; also returns offsets into the PREPARED strings (fast tokenizers)."""
        batch = self.prepare(texts)
        enc = self.tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
                             return_offsets_mapping=True, return_special_tokens_mask=True)
        return batch, enc

    def features_from_embeds(self, embeds, attention_mask):
        """Same pooling as encode(), but from word embeddings (differentiable)."""
        import torch

        out = self.model(inputs_embeds=embeds, attention_mask=attention_mask)
        emb = out.pooler_output if self.spec["pooling"] == "pooler" else mean_pool(out.last_hidden_state, attention_mask)
        if self.spec.get("l2"):
            emb = torch.nn.functional.normalize(emb, dim=-1)
        return emb

    def word_embeddings(self, input_ids):
        return self.model.get_input_embeddings()(input_ids)

    def meta(self) -> dict:
        cfg = getattr(self.model, "config", None)
        return {
            "name": self.name, "modality": "text", "model_id": self.model_id,
            "revision": getattr(cfg, "_commit_hash", None),
            "pooling": self.spec["pooling"], "l2_normalised": bool(self.spec.get("l2")),
            "prefix": self.spec.get("prefix", ""), "normalizer": self.normalizer_name,
            "max_length": MAX_LENGTH,
            "truncated_pct": round(100 * self._n_truncated / max(self._n_texts, 1), 2),
            "unk_token_pct": round(100 * self._n_unk / max(self._n_tokens, 1), 3),
            "n_params_m": round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1) if self.model else None,
        }

    def unload(self):
        self.model = self.tokenizer = None
        gc.collect()


def build_text_encoder(name: str) -> TextEncoder:
    if name not in TEXT_ENCODERS:
        raise KeyError(f"unknown text encoder {name}; options: {list(TEXT_ENCODERS)}")
    return TextEncoder(name, TEXT_ENCODERS[name])
