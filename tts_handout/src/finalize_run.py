"""Generalization-first finalization: held-out split, hard gate, shared-offset
search, and held-out re-scoring of every prior candidate.

Usage:
    python -m src.finalize_run
"""
import glob
import json
import math
import os
import sys
import time
import types
from datetime import datetime

import numpy as np
import torch


TRAIN_TEXTS = [
    "Please confirm your order number after the beep.",
    "The total for this month comes to one thousand two hundred and forty five rupees.",
    "I will call you back tomorrow at three thirty.",
]

# Disjoint from TRAIN_TEXTS, pulled from reference/transcripts.txt
HELDOUT_TEXTS = [
    "Hi there, thanks for waiting. Could you tell me a little more about the issue you're seeing?",
    "Are you sure the cable is plugged in properly? Sometimes the connector comes loose.",
]

ARTIFACT_MAX = 0.05
INTELLIGIBILITY_MAX = 0.15

SEARCH_SECONDS = 300  # time-boxed shared-offset search budget


def main():
    import src  # noqa: F401 path setup
    import synth
    import similarity as sim_mod
    from src.fitness import VoiceFitness

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ref_dir = src.REFERENCE_DIR
    ref_files = sorted(glob.glob(os.path.join(ref_dir, "*.wav")))
    print(f"reference wavs: {[os.path.basename(f) for f in ref_files]}")

    train_files = ref_files[:5]
    heldout_files = ref_files[5:]
    print(f"train (target emb) wavs: {[os.path.basename(f) for f in train_files]}")
    print(f"held-out (validation) wavs: {[os.path.basename(f) for f in heldout_files]}")

    def embedding_from_files(files):
        embs = np.stack([sim_mod.embed_file(f) for f in files])
        m = embs.mean(axis=0)
        return m / (np.linalg.norm(m) + 1e-9)

    train_target_emb = embedding_from_files(train_files)
    heldout_target_emb = embedding_from_files(heldout_files)

    # --- Hard gate + scorer ---
    def gated_score(voice, texts, target_emb, tag=""):
        """Returns (passed, sim_to_target, self_consistency, breakdown) using
        a hard reject gate instead of soft lambda-weighted penalties."""
        wavs, embs, sims = [], [], []
        try:
            for text in texts:
                wav = synth.synthesize(text, voice)
                if not np.all(np.isfinite(wav)):
                    raise ValueError("non-finite audio")
                emb = sim_mod.embed_wav_array(wav)
                sims.append(sim_mod.cosine(emb, target_emb))
                wavs.append(wav)
                embs.append(emb)
        except Exception as e:
            breakdown = {"sim_to_target": -1.0, "self_consistency": 0.0,
                         "artifact_penalty": 1.0, "intelligibility_risk": 1.0,
                         "gate_passed": False, "error": str(e)}
            print(f"  [{tag}] SYNTH FAILED ({e}) -> auto-reject {breakdown}")
            return False, -1.0, 0.0, breakdown

        art = VoiceFitness._artifact_penalty(wavs)
        intel = VoiceFitness._intelligibility_risk(wavs)
        con = VoiceFitness._self_consistency(embs)
        passed = (art <= ARTIFACT_MAX) and (intel <= INTELLIGIBILITY_MAX)
        sim_to_target = float(np.mean(sims))

        breakdown = {
            "sim_to_target": round(sim_to_target, 5),
            "self_consistency": round(con, 5),
            "artifact_penalty": round(art, 5),
            "intelligibility_risk": round(intel, 5),
            "gate_passed": passed,
        }
        print(f"  [{tag}] {breakdown}")
        return passed, sim_to_target, con, breakdown

    # --- Sanity check: gate rejects garbage ---
    noise = torch.randn(510, 1, 256) * 1.5
    p, s, c, bd = gated_score(noise, TRAIN_TEXTS[:1], train_target_emb, tag="SANITY noise")
    print(f"sanity gate on noise tensor -> passed={p} (expected False)")

    # ==================================================================
    # Shared 256-dim offset search (on-manifold, generalizes across rows)
    # ==================================================================
    start_path = os.path.join(ROOT, "runs", "run02_annealed", "best_095.pt")
    start = synth.load_voice(start_path)
    print(f"\nshared-offset search starting from {start_path}, shape={start.shape}")

    run_dir = os.path.join(ROOT, "runs", "run04_sharedoffset")
    os.makedirs(run_dir, exist_ok=True)

    def apply_offset(base, offset):
        # base: (510, 1, 256); offset: (256,) broadcast to every row
        return base + offset.view(1, 1, 256)

    offset = torch.zeros(256)
    _, start_f, _, start_bd = gated_score(start, TRAIN_TEXTS, train_target_emb, tag="offset=0 (start)")
    best_offset = offset.clone()
    best_f = start_f if start_f is not None else -1.0

    step0, step_final = 0.05, 0.01
    temp0, temp_final = 0.02, 0.002
    t0 = time.time()
    i = 0
    accepted = 0
    scores_log = [{"iter": 0, "label": "start", **start_bd}]

    current_offset = offset.clone()
    current_f = start_f

    while time.time() - t0 < SEARCH_SECONDS:
        i += 1
        progress = min((time.time() - t0) / SEARCH_SECONDS, 1.0)
        step = step0 * (step_final / step0) ** progress
        temp = temp0 * (temp_final / temp0) ** progress

        candidate_offset = current_offset + step * torch.randn(256)
        candidate = apply_offset(start, candidate_offset)
        passed, f, con, bd = gated_score(candidate, TRAIN_TEXTS, train_target_emb, tag=f"iter{i}")

        if not passed:
            continue

        delta = f - current_f
        accept = delta > 0 or (temp > 0 and np.random.random() < math.exp(max(delta / temp, -50)))
        if not accept:
            continue

        current_offset = candidate_offset
        current_f = f
        accepted += 1

        if f > best_f:
            best_f = f
            best_offset = candidate_offset.clone()
            print(f"  *** NEW BEST offset iter={i} accepted={accepted} sim={bd['sim_to_target']} fit={f:.5f}")
            torch.save(apply_offset(start, best_offset), os.path.join(run_dir, f"best_{accepted:03d}.pt"))
            scores_log.append({"iter": i, "label": f"best_{accepted:03d}", **bd})

    elapsed = time.time() - t0
    print(f"\nshared-offset search done: {i} iters, {accepted} accepted, {elapsed:.0f}s")
    print(f"  start sim: {start_bd['sim_to_target']}  best sim: {scores_log[-1]['sim_to_target']}")

    with open(os.path.join(run_dir, "scores.json"), "w") as fp:
        json.dump(scores_log, fp, indent=2)
    with open(os.path.join(run_dir, "config.json"), "w") as fp:
        json.dump({
            "strategy": "shared_256d_offset_annealed",
            "start": "runs/run02_annealed/best_095.pt",
            "search_seconds": SEARCH_SECONDS,
            "iters": i,
            "accepted": accepted,
            "eval_texts": TRAIN_TEXTS,
        }, fp, indent=2)

    shared_offset_tensor = apply_offset(start, best_offset)
    torch.save(shared_offset_tensor, os.path.join(run_dir, "best.pt"))

    # ==================================================================
    # Step 3: re-score every candidate on HELD-OUT target emb + sentences
    # ==================================================================
    candidates = {
        "run01_blend": os.path.join(ROOT, "blend_best.pt"),
        "run02_annealed_best095": start_path,
        "run03_quicktune_best": os.path.join(ROOT, "runs", "run03_quicktune", "best.pt"),
        "run04_sharedoffset_best": os.path.join(run_dir, "best.pt"),
    }

    print("\n=== HELD-OUT RE-SCORING (unseen sentences + unseen clips) ===")
    results = {}
    for name, path in candidates.items():
        if not os.path.exists(path):
            print(f"  skip {name}: {path} not found")
            continue
        voice = synth.load_voice(path)
        passed, sim, con, bd = gated_score(voice, HELDOUT_TEXTS, heldout_target_emb, tag=name)
        results[name] = {"path": path, "passed": passed, **bd}

    with open(os.path.join(ROOT, "runs", "heldout_scores.json"), "w") as fp:
        json.dump(results, fp, indent=2)

    survivors = {k: v for k, v in results.items() if v["passed"]}
    pool = survivors if survivors else results
    winner_name = max(pool, key=lambda k: pool[k]["sim_to_target"])
    winner_path = results[winner_name]["path"]
    print(f"\n=== WINNER (held-out): {winner_name}  sim={results[winner_name]['sim_to_target']} ===")

    winner_tensor = synth.load_voice(winner_path)
    voice_out = os.path.join(ROOT, "voice.pt")
    torch.save(winner_tensor, voice_out)
    print(f"Saved final voice.pt from {winner_name} -> {voice_out}")

    summary = {
        "winner": winner_name,
        "winner_path": winner_path,
        "heldout_results": results,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(ROOT, "runs", "final_winner_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nDONE.")


if __name__ == "__main__":
    main()
