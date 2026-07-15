"""Quick-tune: aggressive 20-minute refinement from best-so-far tensor.

Optimized for maximum score improvement in minimal time:
- Starts from the best tensor found by the previous search
- Tighter step sizes (we're near the optimum)
- Lower acceptance temperature (fewer wasted backward moves)
- Reduced consistency weight (focus on sim_to_target)
- 50 iters × 2 passes = 100 total steps (~20 min on CPU)

Usage:
    python -m src.quick_tune
"""
import os
import sys
import time
import math
import json
from datetime import datetime

import numpy as np
import torch


def main():
    import src  # noqa: F401 — trigger path setup
    import synth
    import similarity as sim
    from src.fitness import VoiceFitness
    from src.row_utils import get_active_rows, structured_perturbation
    from src.listen import ListenCheckpoint

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # --- Find best tensor from previous run ---
    run02_dir = os.path.join(ROOT, "runs", "run02_annealed")
    best_files = sorted(
        [f for f in os.listdir(run02_dir) if f.startswith("best_") and f.endswith(".pt")],
        reverse=True,
    )

    if best_files:
        start_path = os.path.join(run02_dir, best_files[0])
        print(f"Starting from: {best_files[0]}")
    else:
        start_path = os.path.join(ROOT, "blend_best.pt")
        print("No best from run02, starting from blend_best.pt")

    # --- Config: tuned for speed & score ---
    EVAL_TEXTS = [
        "Please confirm your order number after the beep.",
        "The total for this month comes to one thousand two hundred "
        "and forty five rupees.",
        "I will call you back tomorrow at three thirty.",
    ]

    ITERS = 50
    RESTARTS = 1  # 50 × 2 = 100 steps total
    INITIAL_STEP = 0.02        # tighter than 0.04
    FINAL_STEP = 0.005
    TEMP_START = 0.003         # much greedier
    TEMP_END = 0.0005
    GLOBAL_NOISE = 0.001       # minimal disruption
    TIMBRE_RATIO = 1.0
    PROSODY_RATIO = 0.6
    LAMBDA_CON = 0.05          # reduced from 0.15
    LAMBDA_ART = 0.10
    LAMBDA_INT = 0.05

    ref_dir = src.REFERENCE_DIR
    run_name = "run03_quicktune"

    print("=" * 60)
    print("QUICK TUNE — 20-minute score maximizer")
    print("=" * 60)

    # --- Setup ---
    target_emb = sim.target_embedding(ref_dir)
    start_tensor = synth.load_voice(start_path)
    print(f"Tensor shape: {start_tensor.shape}")

    active_rows = get_active_rows(EVAL_TEXTS, pad=3)
    print(f"Active rows: {active_rows}")

    # Use reduced consistency weight for more sim focus
    vf = VoiceFitness(
        target_emb, EVAL_TEXTS,
        lambda_consistency=LAMBDA_CON,
        lambda_artifact=LAMBDA_ART,
        lambda_intelligibility=LAMBDA_INT,
    )
    checkpoint = ListenCheckpoint(run_name, reference_dir=ref_dir)

    # Save config
    checkpoint.save_config({
        "strategy": "quick_tune_annealed",
        "start": os.path.basename(start_path),
        "iters": ITERS,
        "restarts": RESTARTS,
        "initial_step": INITIAL_STEP,
        "final_step": FINAL_STEP,
        "temp_start": TEMP_START,
        "temp_end": TEMP_END,
        "lambda_consistency": LAMBDA_CON,
        "eval_texts": EVAL_TEXTS,
        "active_rows": active_rows,
    })

    # --- Evaluate start ---
    start_f, start_bd = vf.evaluate(start_tensor)
    print(f"\nStarting fitness: {start_f:.5f}")
    print(f"  breakdown: {start_bd}")

    # --- Search ---
    overall_best = start_tensor.clone()
    overall_best_f = start_f
    overall_best_bd = start_bd
    total_accepted = 0
    t0 = time.time()

    for restart in range(RESTARTS + 1):
        if restart > 0:
            print(f"\n  --- RESTART {restart}/{RESTARTS} from best-so-far ---")

        current = overall_best.clone()
        current_f = overall_best_f

        for i in range(1, ITERS + 1):
            progress = i / ITERS
            step = INITIAL_STEP * (FINAL_STEP / INITIAL_STEP) ** progress
            temp = TEMP_START * (TEMP_END / TEMP_START) ** progress

            candidate = structured_perturbation(
                current,
                active_rows=active_rows,
                scale_timbre=step * TIMBRE_RATIO,
                scale_prosody=step * PROSODY_RATIO,
                full_tensor_scale=GLOBAL_NOISE * (1 - progress * 0.8),
            )

            f, breakdown = vf.evaluate(candidate)

            delta = f - current_f
            accept = False
            if delta > 0:
                accept = True
            elif temp > 0:
                prob = math.exp(max(delta / temp, -50))
                accept = np.random.random() < prob

            if accept:
                current = candidate
                current_f = f
                total_accepted += 1

                if f > overall_best_f:
                    overall_best = candidate.clone()
                    overall_best_f = f
                    overall_best_bd = breakdown

                    elapsed = time.time() - t0
                    print(
                        f"  iter {i:3d}  ★ BEST  "
                        f"fitness={f:.5f}  sim={breakdown['sim_to_target']:.4f}  "
                        f"step={step:.4f}  [{elapsed:.0f}s]"
                    )

                    checkpoint.dump(
                        candidate, step=total_accepted,
                        fitness=f, breakdown=breakdown,
                        label=f"best_{total_accepted:03d}",
                    )

            # Listen checkpoint every 10 accepted
            if accept and total_accepted % 10 == 0:
                checkpoint.dump(
                    current, step=total_accepted,
                    fitness=current_f, breakdown=breakdown,
                    label=f"listen_{total_accepted:03d}",
                )

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"QUICK TUNE COMPLETE in {elapsed:.0f}s")
    print(f"  start:      {start_f:.5f}")
    print(f"  final best: {overall_best_f:.5f} (Δ = {overall_best_f - start_f:+.5f})")
    print(f"  breakdown:  {overall_best_bd}")
    print(f"  accepted:   {total_accepted}")
    print(f"  {vf.cache_stats()}")
    print(f"{'=' * 60}")

    # --- Save final voice.pt ---
    voice_path = os.path.join(ROOT, "voice.pt")
    torch.save(overall_best, voice_path)
    print(f"\n✅ Saved voice.pt: {voice_path}")

    # Also save in run dir
    checkpoint.save_best(overall_best, overall_best_f, overall_best_bd)

    # Final audio for listening
    import soundfile as sf
    for i, text in enumerate(EVAL_TEXTS):
        wav = synth.synthesize(text, overall_best)
        fname = f"listen_final_s{i}.wav"
        sf.write(os.path.join(ROOT, fname), wav, synth.SR)
        print(f"  wrote {fname}")

    # Write final summary JSON
    summary = {
        "start_fitness": round(start_f, 5),
        "final_fitness": round(overall_best_f, 5),
        "delta": round(overall_best_f - start_f, 5),
        "breakdown": overall_best_bd,
        "total_accepted": total_accepted,
        "elapsed_seconds": round(elapsed, 1),
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(ROOT, "runs", run_name, "final_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\n🎧 LISTEN TO listen_final_s*.wav BEFORE SUBMITTING!")


if __name__ == "__main__":
    main()
