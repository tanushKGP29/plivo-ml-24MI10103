"""Audio listening / checkpoint utilities.

Dumps candidate wavs at regular intervals during search, organizes them
into per-run directories, and provides A/B comparison sets.

Usage:
    from src.listen import ListenCheckpoint

    lc = ListenCheckpoint(run_name="run02_annealed", reference_dir="../reference")
    lc.dump(voice_tensor, step=10, fitness=0.82, label="accepted_3")
    lc.dump_ab_comparison(voice_tensor, baseline_tensor, text="Hello world.")
"""
import json
import os
import datetime

import numpy as np
import soundfile as sf
import torch


class ListenCheckpoint:
    """Manages audio checkpoints for a search run.

    Parameters
    ----------
    run_name : str
        Name of this run (e.g. "run01_blend", "run02_annealed").
    runs_dir : str
        Parent directory for all runs (default: tts_handout/runs/).
    reference_dir : str or None
        Path to reference wavs for A/B comparison.
    """

    def __init__(self, run_name, runs_dir=None, reference_dir=None):
        import src
        self.run_name = run_name
        self.runs_dir = runs_dir or src.RUNS_DIR
        self.reference_dir = reference_dir or src.REFERENCE_DIR
        self.run_dir = os.path.join(self.runs_dir, run_name)
        os.makedirs(self.run_dir, exist_ok=True)
        self.scores_log = []

    def _save_wav(self, filename, wav, sr=24000):
        """Save a waveform to the run directory."""
        path = os.path.join(self.run_dir, filename)
        sf.write(path, wav, sr)
        return path

    def dump(self, voice, step, fitness, breakdown=None, label=None,
             texts=None):
        """Save a checkpoint: tensor + audio + score entry.

        Parameters
        ----------
        voice : torch.Tensor
            The voice tensor to checkpoint.
        step : int
            Current iteration number.
        fitness : float
            Fitness score of this candidate.
        breakdown : dict or None
            Fitness breakdown from VoiceFitness.evaluate().
        label : str or None
            Optional label (e.g. "accepted_5").
        texts : list of str or None
            Sentences to synthesize for listening. Defaults to a standard set.
        """
        import synth

        if texts is None:
            texts = [
                "Please confirm your order number after the beep.",
                "The total for this month comes to one thousand two hundred "
                "and forty five rupees.",
            ]

        tag = label or f"step_{step:04d}"

        # Save tensor
        tensor_path = os.path.join(self.run_dir, f"{tag}.pt")
        torch.save(voice, tensor_path)

        # Synthesize and save audio for each text
        for i, text in enumerate(texts):
            wav = synth.synthesize(text, voice)
            self._save_wav(f"listen_{tag}_s{i}.wav", wav)

        # Log the score
        entry = {
            "step": step,
            "label": tag,
            "fitness": round(fitness, 5),
            "timestamp": datetime.datetime.now().isoformat(),
        }
        if breakdown:
            entry["breakdown"] = breakdown
        self.scores_log.append(entry)

        # Write scores.json incrementally
        scores_path = os.path.join(self.run_dir, "scores.json")
        with open(scores_path, "w") as f:
            json.dump(self.scores_log, f, indent=2)

        return tensor_path

    def dump_ab_comparison(self, candidate, baseline, text,
                           reference_wav_path=None):
        """Create an A/B comparison set: reference vs candidate vs baseline.

        Saves three files in the run directory:
          ab_reference.wav, ab_candidate.wav, ab_baseline.wav
        """
        import synth

        # Candidate
        wav_cand = synth.synthesize(text, candidate)
        self._save_wav("ab_candidate.wav", wav_cand)

        # Baseline
        wav_base = synth.synthesize(text, baseline)
        self._save_wav("ab_baseline.wav", wav_base)

        # Reference (copy from reference dir if available)
        if reference_wav_path and os.path.exists(reference_wav_path):
            ref_wav, sr = sf.read(reference_wav_path, dtype="float32")
            if ref_wav.ndim > 1:
                ref_wav = ref_wav.mean(axis=1)
            self._save_wav("ab_reference.wav", ref_wav, sr)

        print(f"  A/B comparison saved in {self.run_dir}/")
        print(f"    text: \"{text[:60]}...\"")

    def save_best(self, voice, fitness, breakdown=None):
        """Save the final best tensor and its score."""
        path = os.path.join(self.run_dir, "best.pt")
        torch.save(voice, path)

        meta = {
            "fitness": round(fitness, 5),
            "timestamp": datetime.datetime.now().isoformat(),
        }
        if breakdown:
            meta["breakdown"] = breakdown
        with open(os.path.join(self.run_dir, "best_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"  best tensor saved: {path} (fitness={fitness:.5f})")
        return path

    def save_config(self, config: dict):
        """Save the search configuration for this run."""
        path = os.path.join(self.run_dir, "config.json")
        with open(path, "w") as f:
            json.dump(config, f, indent=2)
