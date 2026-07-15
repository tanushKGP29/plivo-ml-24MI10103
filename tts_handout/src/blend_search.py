"""Blend search (Rung 1): search convex weight combinations over top voices.

Takes the top-ranked stock voices and searches for optimal blending weights
that maximize the composite fitness. This produces a better starting point
for the perturbation search (Rung 2).

Usage:
    python -m src.blend_search --reference_dir reference --top_k 6 --samples 120 --out blend_best.pt
"""
import argparse
import os
import sys

import numpy as np
import torch


def random_simplex(n: int) -> np.ndarray:
    """Sample a random point from the (n-1)-simplex (all weights ≥ 0, sum to 1).

    Uses the Dirichlet(1,...,1) distribution which is uniform over the simplex.
    """
    x = np.random.exponential(1.0, size=n)
    return x / x.sum()


def grid_simplex(n: int, granularity: int = 10) -> list:
    """Generate grid points on the (n-1)-simplex with given granularity.

    Returns a list of weight arrays. For n=4, granularity=5, this gives
    C(5+3, 3) = 56 points — manageable.
    """
    if n == 1:
        return [np.array([1.0])]

    points = []

    def _recurse(remaining, depth, current):
        if depth == n - 1:
            current.append(remaining / granularity)
            points.append(np.array(current[:]))
            current.pop()
            return
        for i in range(remaining + 1):
            current.append(i / granularity)
            _recurse(remaining - i, depth + 1, current)
            current.pop()

    _recurse(granularity, 0, [])
    return points


def blend_tensors(voices: list, weights: np.ndarray) -> torch.Tensor:
    """Create a weighted blend of voice tensors.

    Parameters
    ----------
    voices : list of torch.Tensor
        The voice tensors to blend.
    weights : np.ndarray
        Convex weights (sum to 1, all ≥ 0).

    Returns
    -------
    blended : torch.Tensor
        The blended voice tensor.
    """
    result = torch.zeros_like(voices[0])
    for v, w in zip(voices, weights):
        result += w * v
    return result


def main():
    import src  # noqa: F401 — trigger path setup
    import synth
    import similarity as sim
    from src.fitness import VoiceFitness
    from src.listen import ListenCheckpoint

    ap = argparse.ArgumentParser(description="Search convex blends of top stock voices")
    ap.add_argument("--reference_dir", default=None,
                    help="Path to reference wavs (default: auto-detect)")
    ap.add_argument("--top_k", type=int, default=6,
                    help="Number of top voices to blend (default: 6)")
    ap.add_argument("--samples", type=int, default=120,
                    help="Number of random weight samples (default: 120)")
    ap.add_argument("--use_grid", action="store_true",
                    help="Use grid search instead of random sampling")
    ap.add_argument("--out", default="blend_best.pt",
                    help="Output path for best blend tensor")
    args = ap.parse_args()

    ref_dir = args.reference_dir or src.REFERENCE_DIR

    # --- Step 1: Rank all stock voices ---
    print("=" * 60)
    print("BLEND SEARCH (Rung 1)")
    print("=" * 60)

    target_emb = sim.target_embedding(ref_dir)
    all_voices = synth.stock_voices()

    eval_texts = [
        "Please confirm your order number after the beep.",
        "The total for this month comes to one thousand two hundred "
        "and forty five rupees.",
        "I will call you back tomorrow at three thirty.",
    ]

    # Quick ranking with single-sentence similarity
    print(f"\nRanking {len(all_voices)} stock voices...")
    rankings = []
    for name, v in all_voices.items():
        wav = synth.synthesize(eval_texts[0], v)
        s = sim.similarity_to_target(wav, target_emb)
        rankings.append((s, name, v))
        print(f"  {name:20s} {s:.4f}")

    rankings.sort(reverse=True, key=lambda x: x[0])

    print(f"\nTop {args.top_k}:")
    top_voices = []
    top_names = []
    for s, name, v in rankings[:args.top_k]:
        print(f"  {name:20s} {s:.4f}")
        top_voices.append(v)
        top_names.append(name)

    # --- Step 2: Search weight combinations ---
    print(f"\nSearching {args.samples} weight combinations over {top_names}...")

    vf = VoiceFitness(target_emb, eval_texts)
    checkpoint = ListenCheckpoint("run01_blend", reference_dir=ref_dir)

    if args.use_grid:
        # Grid search (for small top_k)
        granularity = max(3, int(args.samples ** (1.0 / args.top_k)))
        weight_samples = grid_simplex(args.top_k, granularity)
        print(f"  (grid with granularity={granularity}, {len(weight_samples)} points)")
    else:
        weight_samples = [random_simplex(args.top_k) for _ in range(args.samples)]

    best_f = -float("inf")
    best_weights = None
    best_blend = None
    best_breakdown = None

    for idx, w in enumerate(weight_samples):
        blend = blend_tensors(top_voices, w)
        f, breakdown = vf.evaluate(blend)

        if f > best_f:
            best_f = f
            best_weights = w
            best_blend = blend
            best_breakdown = breakdown
            w_str = ", ".join(f"{wi:.2f}" for wi in w)
            print(f"  [{idx+1:3d}] new best: fitness={f:.5f}  "
                  f"sim={breakdown['sim_to_target']:.4f}  weights=[{w_str}]")

        if (idx + 1) % 20 == 0:
            print(f"  [{idx+1:3d}] progress... best so far: {best_f:.5f}  "
                  f"({vf.cache_stats()})")

    # --- Step 3: Save results ---
    print(f"\n{'=' * 60}")
    print(f"BEST BLEND: fitness={best_f:.5f}")
    print(f"  breakdown: {best_breakdown}")
    w_detail = ", ".join(f"{n}={w:.3f}" for n, w in zip(top_names, best_weights))
    print(f"  weights: {w_detail}")
    print(f"{'=' * 60}")

    # Save the best blend
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            args.out)
    torch.save(best_blend, out_path)
    print(f"\nSaved best blend to {out_path}")

    # Save checkpoint with audio
    checkpoint.save_best(best_blend, best_f, best_breakdown)
    checkpoint.save_config({
        "strategy": "convex_blend",
        "top_k": args.top_k,
        "samples": len(weight_samples),
        "use_grid": args.use_grid,
        "top_voices": top_names,
        "best_weights": best_weights.tolist(),
        "best_fitness": best_f,
        "eval_texts": eval_texts,
    })

    # Dump audio for listening
    checkpoint.dump(best_blend, step=0, fitness=best_f,
                    breakdown=best_breakdown, label="best_blend",
                    texts=eval_texts[:2])

    print(f"\n{vf.cache_stats()}")
    print("Done. Listen to the wavs in runs/run01_blend/ before proceeding.")


if __name__ == "__main__":
    main()
