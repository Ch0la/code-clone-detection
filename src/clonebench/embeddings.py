"""Generisanje embeddinga pomocu CodeBERT modela."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class CodeBertEmbedder:
    def __init__(self, model_name: str = "microsoft/codebert-base") -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Embedding dependencies are missing; install the project with "
                "'python -m pip install -e .'."
            ) from error

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @property
    def dimension(self) -> int:
        return int(self.model.config.hidden_size)

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        vektori: list[np.ndarray] = []
        for pocetak in range(0, len(texts), batch_size):
            serija = texts[pocetak : pocetak + batch_size]
            ulazi = self.tokenizer(
                list(serija),
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            ulazi = {kljuc: vrednost.to(self.device) for kljuc, vrednost in ulazi.items()}
            with self.torch.no_grad():
                skriveno = self.model(**ulazi).last_hidden_state
                maska = ulazi["attention_mask"].unsqueeze(-1).to(skriveno.dtype)
                objedinjeno = (skriveno * maska).sum(dim=1) / maska.sum(dim=1).clamp(min=1)
                objedinjeno = self.torch.nn.functional.normalize(objedinjeno, p=2, dim=1)
            vektori.append(objedinjeno.cpu().numpy().astype(np.float32, copy=False))
        if not vektori:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.concatenate(vektori, axis=0)
