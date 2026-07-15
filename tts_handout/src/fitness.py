"""Multi-term fitness function for voice-tensor search.

Pure cosine similarity to the target speaker gets gamed: the optimizer finds
raspy, artifact-heavy audio that the Resemblyzer embedding scores highly but
that a human immediately rejects (and that fails the hidden WER gate).

This module implements a composite fitness:

    fitness = sim_to_target
            + λ1 * self_consistency
            - λ2 * artifact_penalty
            - λ3 * intelligibility_risk

Each term is documented below. The λ weights are tunable.

Usage:
    from src.fitness import VoiceFitness

    vf = VoiceFitness(target_emb, eval_texts=["Hello.", "How are you?"])
    score, breakdown = vf.evaluate(voice_tensor)
"""
import numpy as np
import torch

from src.cache import CachedSynthesizer


class VoiceFitness:
    """Composite fitness evaluator for voice-tensor candidates.

    Parameters
    ----------
    target_emb : np.ndarray
        Target speaker embedding (from similarity.target_embedding).
    eval_texts : list of str
        2–3 sentences to evaluate each candidate on. Using multiple
        sentences prevents overfitting to a single row of the tensor.
    lambda_consistency : float
        Weight for self-consistency term (default 0.15).
    lambda_artifact : float
        Weight for artifact penalty (default 0.10).
    lambda_intelligibility : float
        Weight for intelligibility risk penalty (default 0.05).
    max_cache : int
        Maximum cache entries for the synthesizer cache.
    """

    def __init__(
        self,
        target_emb,
        eval_texts,
        lambda_consistency=0.15,
        lambda_artifact=0.10,
        lambda_intelligibility=0.05,
        max_cache=2000,
    ):
        self.target_emb = target_emb
        self.eval_texts = eval_texts
        self.lam_con = lambda_consistency
        self.lam_art = lambda_artifact
        self.lam_int = lambda_intelligibility
        self.cache = CachedSynthesizer(target_emb, max_cache=max_cache)
        self.eval_count = 0

    # ------------------------------------------------------------------
    # Individual fitness terms
    # ------------------------------------------------------------------

    @staticmethod
    def _self_consistency(embeddings: list) -> float:
        """Pairwise cosine similarity between the candidate's own embeddings.

        A real voice should produce consistent embeddings across different
        sentences. If embeddings diverge wildly, the tensor is unstable.

        Returns a value in [-1, 1]; higher is better.
        """
        if len(embeddings) < 2:
            return 1.0  # trivially consistent with one sentence

        import similarity as sim_mod
        pairs = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                pairs.append(sim_mod.cosine(embeddings[i], embeddings[j]))
        return float(np.mean(pairs))

    @staticmethod
    def _artifact_penalty(wavs: list) -> float:
        """Detect audio artifacts: clipping, dead silence, energy anomalies.

        Returns a value in [0, 1]; 0 = clean, 1 = severely degraded.
        """
        penalties = []
        for wav in wavs:
            if len(wav) == 0:
                penalties.append(1.0)
                continue

            p = 0.0
            # --- Clipping: fraction of samples at or near ±1.0 ---
            clip_ratio = np.mean(np.abs(wav) > 0.95)
            if clip_ratio > 0.01:
                p += min(clip_ratio * 10, 0.5)  # up to 0.5 penalty

            # --- Silence: fraction of near-zero samples ---
            silence_ratio = np.mean(np.abs(wav) < 0.005)
            if silence_ratio > 0.5:
                p += (silence_ratio - 0.5) * 0.5  # penalize excessive silence

            # --- Energy flatness: std of short-time energy ---
            # Normal speech has dynamic energy; flat energy = drone/noise
            frame_len = 480  # 20ms at 24kHz
            n_frames = len(wav) // frame_len
            if n_frames > 2:
                frames = wav[:n_frames * frame_len].reshape(n_frames, frame_len)
                frame_energy = np.mean(frames ** 2, axis=1)
                energy_std = np.std(frame_energy)
                energy_mean = np.mean(frame_energy) + 1e-10
                # Coefficient of variation — speech should have CV > ~0.5
                cv = energy_std / energy_mean
                if cv < 0.3:
                    p += 0.2  # too flat

            # --- Overall energy sanity ---
            rms = np.sqrt(np.mean(wav ** 2))
            if rms < 0.01:
                p += 0.3  # nearly silent
            elif rms > 0.8:
                p += 0.2  # absurdly loud

            penalties.append(min(p, 1.0))

        return float(np.mean(penalties))

    @staticmethod
    def _intelligibility_risk(wavs: list) -> float:
        """Cheap proxy for intelligibility risk (no ASR needed).

        Checks for signs that speech content may be garbled:
        - Very short audio for expected text length
        - Unusual spectral characteristics (using zero-crossing rate)

        Returns a value in [0, 1]; 0 = probably fine, 1 = likely garbled.
        """
        risks = []
        for wav in wavs:
            if len(wav) == 0:
                risks.append(1.0)
                continue

            r = 0.0
            duration = len(wav) / 24000.0

            # Too short: probably dropped content
            if duration < 0.5:
                r += 0.5

            # Zero-crossing rate (ZCR) — garbled audio tends to have
            # abnormally high or low ZCR
            signs = np.sign(wav[:-1]) * np.sign(wav[1:])
            zcr = np.mean(signs < 0)
            if zcr > 0.4:   # too noisy
                r += 0.3
            elif zcr < 0.02:  # too tonal / droning
                r += 0.2

            risks.append(min(r, 1.0))

        return float(np.mean(risks))

    # ------------------------------------------------------------------
    # Main evaluation
    # ------------------------------------------------------------------

    def evaluate(self, voice: torch.Tensor):
        """Score a voice tensor.

        Returns
        -------
        fitness : float
            Composite fitness score (higher is better).
        breakdown : dict
            Individual term values for logging/debugging.
        """
        self.eval_count += 1

        wavs = []
        embs = []
        sims = []

        for text in self.eval_texts:
            wav, emb, sim = self.cache.synth_and_score(voice, text)
            wavs.append(wav)
            embs.append(emb)
            sims.append(sim)

        # --- Term 1: Average similarity to target ---
        sim_to_target = float(np.mean(sims))

        # --- Term 2: Self-consistency ---
        self_con = self._self_consistency(embs)

        # --- Term 3: Artifact penalty ---
        art_pen = self._artifact_penalty(wavs)

        # --- Term 4: Intelligibility risk ---
        int_risk = self._intelligibility_risk(wavs)

        # --- Composite ---
        fitness = (
            sim_to_target
            + self.lam_con * self_con
            - self.lam_art * art_pen
            - self.lam_int * int_risk
        )

        breakdown = {
            "fitness": round(fitness, 5),
            "sim_to_target": round(sim_to_target, 5),
            "self_consistency": round(self_con, 5),
            "artifact_penalty": round(art_pen, 5),
            "intelligibility_risk": round(int_risk, 5),
        }

        return fitness, breakdown

    def raw_similarity(self, voice: torch.Tensor) -> float:
        """Quick single-text similarity (for comparison with starter code)."""
        _, _, sim = self.cache.synth_and_score(voice, self.eval_texts[0])
        return sim

    def cache_stats(self) -> str:
        return self.cache.stats()
