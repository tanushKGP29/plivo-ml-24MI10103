"""Cache layer: memoize (tensor-hash, text) → (waveform, embedding).

Each fitness evaluation requires synthesis (~10-20s) followed by embedding.
Since the same base tensor may be evaluated on multiple sentences, and
perturbations that don't change the active rows produce identical audio,
aggressive caching is essential.

Usage:
    from src.cache import CachedSynthesizer

    cs = CachedSynthesizer(target_emb)
    wav, emb, sim = cs.synth_and_score(voice_tensor, text)
"""
import hashlib
from collections import OrderedDict

import numpy as np
import torch


class CachedSynthesizer:
    """Memoize synthesis + embedding by (tensor-content-hash, text).

    Parameters
    ----------
    target_emb : np.ndarray
        The target speaker embedding (from similarity.target_embedding).
    max_cache : int
        Maximum number of cached entries (LRU eviction).
    """

    def __init__(self, target_emb, max_cache=2000):
        import src  # noqa: F401 — trigger path setup
        self.target_emb = target_emb
        self.max_cache = max_cache
        self._cache = OrderedDict()       # key → (wav, emb, sim_score)
        self.hits = 0
        self.misses = 0

    # ------------------------------------------------------------------
    # Hashing
    # ------------------------------------------------------------------
    @staticmethod
    def tensor_hash(t: torch.Tensor) -> str:
        """Fast content hash of a tensor (SHA-256 of raw bytes)."""
        b = t.detach().cpu().to(torch.float32).numpy().tobytes()
        return hashlib.sha256(b).hexdigest()[:16]   # 16 hex chars = 64 bits

    def _make_key(self, tensor: torch.Tensor, text: str) -> str:
        return f"{self.tensor_hash(tensor)}|{text}"

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def synth_and_score(self, voice: torch.Tensor, text: str):
        """Synthesize, embed, and score — with caching.

        Returns
        -------
        wav : np.ndarray (float32, 24 kHz)
        emb : np.ndarray (256-d Resemblyzer embedding)
        sim : float (cosine similarity to target)
        """
        key = self._make_key(voice, text)

        if key in self._cache:
            self.hits += 1
            self._cache.move_to_end(key)
            return self._cache[key]

        self.misses += 1

        import synth as synth_mod
        import similarity as sim_mod

        wav = synth_mod.synthesize(text, voice)
        emb = sim_mod.embed_wav_array(wav)
        sim = sim_mod.cosine(emb, self.target_emb)

        self._cache[key] = (wav, emb, sim)
        if len(self._cache) > self.max_cache:
            self._cache.popitem(last=False)   # evict oldest

        return wav, emb, sim

    def get_embedding(self, voice: torch.Tensor, text: str):
        """Return just the embedding (synthesizes if not cached)."""
        _, emb, _ = self.synth_and_score(voice, text)
        return emb

    def get_similarity(self, voice: torch.Tensor, text: str):
        """Return just the similarity score."""
        _, _, sim = self.synth_and_score(voice, text)
        return sim

    def stats(self) -> str:
        total = self.hits + self.misses
        rate = self.hits / total * 100 if total else 0
        return f"cache: {self.hits}/{total} hits ({rate:.0f}%), {len(self._cache)} entries"
