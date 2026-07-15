"""Perturbation search in voice-tensor space (Rung 2).

Implements two strategies:
  1. Annealed Random Walk — simulated-annealing-style with structured
     perturbation, step-size decay, probabilistic sideways moves, and restarts.
  2. CMA-ES (optional) — covariance matrix adaptation; only active-row dims
     are evolved, rest are frozen.

The annealed walk is the default; CMA-ES requires the `cma` package.

Usage:
    python -m src.search --reference_dir reference --start blend_best.pt \\
        --strategy annealed --iters 200 --out voice.pt

    python -m src.search --reference_dir reference --start blend_best.pt \\
        --strategy cmaes --iters 100 --out voice.pt
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch


# ======================================================================
# Evaluation sentences — drawn from reference transcripts for relevance
# ======================================================================

EVAL_TEXTS = [
    "Please confirm your order number after the beep.",
    "The total for this month comes to one thousand two hundred "
    "and forty five rupees.",
    "I will call you back tomorrow at three thirty.",
]


# ======================================================================
# Strategy 1: Annealed Random Walk
# ======================================================================

def annealed_random_walk(
    start: torch.Tensor,
    fitness_fn,
    active_rows: list,
    *,
    iters: int = 200,
    initial_step: float = 0.04,
    final_step: float = 0.005,
    timbre_ratio: float = 1.0,
    prosody_ratio: float = 0.7,
    global_noise: float = 0.003,
    acceptance_temp_start: float = 0.01,
    acceptance_temp_end: float = 0.001,
    restarts: int = 2,
    listen_every: int = 5,
    checkpoint=None,
    verbose: bool = True,
):
    """Annealed random walk with structured perturbation.

    Parameters
    ----------
    start : torch.Tensor
        Starting voice tensor (510×256).
    fitness_fn : callable
        fitness_fn(tensor) -> (score, breakdown_dict).
    active_rows : list of int
        Row indices to perturb strongly.
    iters : int
        Iterations per restart.
    initial_step : float
        Starting perturbation scale.
    final_step : float
        Final perturbation scale (decays exponentially).
    timbre_ratio : float
        Relative scale for dims [0:128].
    prosody_ratio : float
        Relative scale for dims [128:256].
    global_noise : float
        Light noise on all rows each step.
    acceptance_temp_start : float
        Starting "temperature" for accepting worse candidates.
    acceptance_temp_end : float
        Final temperature (lower = greedier).
    restarts : int
        Number of restarts from best-so-far.
    listen_every : int
        Dump audio every N accepted steps.
    checkpoint : ListenCheckpoint or None
        For saving audio/tensor checkpoints.
    verbose : bool
        Print progress.

    Returns
    -------
    best : torch.Tensor
        Best voice tensor found.
    best_fitness : float
        Its fitness score.
    best_breakdown : dict
        Fitness breakdown.
    history : list of dict
        Per-step history.
    """
    from src.row_utils import structured_perturbation

    overall_best = start.clone()
    overall_best_f, overall_best_bd = fitness_fn(start)
    history = []
    total_accepted = 0

    if verbose:
        print(f"  start fitness: {overall_best_f:.5f}")
        print(f"  active rows: {len(active_rows)} of 510")
        print(f"  iters/restart: {iters}, restarts: {restarts}")

    for restart in range(restarts + 1):
        if restart > 0 and verbose:
            print(f"\n  --- RESTART {restart}/{restarts} from best-so-far ---")

        current = overall_best.clone()
        current_f = overall_best_f
        accepted_this_restart = 0

        for i in range(1, iters + 1):
            # --- Anneal step size and temperature ---
            progress = i / iters  # 0 → 1
            step = initial_step * (final_step / initial_step) ** progress
            temp = acceptance_temp_start * (
                acceptance_temp_end / acceptance_temp_start
            ) ** progress

            # --- Structured perturbation ---
            candidate = structured_perturbation(
                current,
                active_rows=active_rows,
                scale_timbre=step * timbre_ratio,
                scale_prosody=step * prosody_ratio,
                full_tensor_scale=global_noise * (1 - progress * 0.8),
            )

            # --- Evaluate ---
            f, breakdown = fitness_fn(candidate)

            # --- Acceptance rule (Metropolis-like) ---
            delta = f - current_f
            accept = False
            if delta > 0:
                accept = True
            elif temp > 0:
                # Accept worse with probability exp(delta / temp)
                prob = math.exp(max(delta / temp, -50))
                accept = np.random.random() < prob

            if accept:
                current = candidate
                current_f = f
                total_accepted += 1
                accepted_this_restart += 1

                if f > overall_best_f:
                    overall_best = candidate.clone()
                    overall_best_f = f
                    overall_best_bd = breakdown

                    if verbose:
                        print(
                            f"  iter {i:4d}  ★ NEW BEST  "
                            f"fitness={f:.5f}  sim={breakdown['sim_to_target']:.4f}  "
                            f"step={step:.4f}  (accepted #{total_accepted})"
                        )

                    if checkpoint:
                        checkpoint.dump(
                            candidate, step=total_accepted,
                            fitness=f, breakdown=breakdown,
                            label=f"best_{total_accepted:03d}",
                        )

                elif verbose and accepted_this_restart % 10 == 0:
                    print(
                        f"  iter {i:4d}  accepted #{total_accepted}  "
                        f"fitness={f:.5f}  (best={overall_best_f:.5f})  "
                        f"step={step:.4f}"
                    )

                # Audio checkpoint
                if checkpoint and total_accepted % listen_every == 0:
                    checkpoint.dump(
                        current, step=total_accepted,
                        fitness=current_f, breakdown=breakdown,
                        label=f"listen_{total_accepted:03d}",
                    )

            history.append({
                "restart": restart,
                "iter": i,
                "fitness": round(f, 5),
                "best_fitness": round(overall_best_f, 5),
                "accepted": accept,
                "step_size": round(step, 5),
                "temperature": round(temp, 6),
            })

        if verbose:
            print(
                f"  restart {restart} done: {accepted_this_restart} accepted, "
                f"best={overall_best_f:.5f}"
            )

    return overall_best, overall_best_f, overall_best_bd, history


# ======================================================================
# Strategy 2: CMA-ES (optional, requires `cma` package)
# ======================================================================

def cmaes_search(
    start: torch.Tensor,
    fitness_fn,
    active_rows: list,
    *,
    iters: int = 100,
    sigma0: float = 0.02,
    popsize: int = 8,
    listen_every: int = 5,
    checkpoint=None,
    verbose: bool = True,
):
    """CMA-ES search over active-row dimensions only.

    Only the flattened active rows are evolved; the rest of the tensor is
    frozen. This dramatically reduces the search dimensionality.

    Parameters
    ----------
    start : torch.Tensor
        Starting voice tensor (510×256).
    fitness_fn : callable
        fitness_fn(tensor) -> (score, breakdown_dict).
    active_rows : list of int
        Row indices to evolve.
    iters : int
        Maximum CMA-ES iterations.
    sigma0 : float
        Initial step size for CMA-ES.
    popsize : int
        Population size per generation.
    listen_every : int
        Dump audio every N generations.
    checkpoint : ListenCheckpoint or None
        For saving audio/tensor checkpoints.
    verbose : bool
        Print progress.

    Returns
    -------
    best : torch.Tensor
        Best voice tensor found.
    best_fitness : float
        Its fitness score.
    best_breakdown : dict
        Fitness breakdown.
    history : list of dict
        Per-generation history.
    """
    try:
        import cma
    except ImportError:
        print("WARNING: 'cma' package not installed. Install with: pip install cma")
        print("Falling back to annealed random walk.")
        return annealed_random_walk(
            start, fitness_fn, active_rows,
            iters=iters * popsize,
            checkpoint=checkpoint, verbose=verbose,
        )

    rows_idx = torch.tensor(active_rows, dtype=torch.long)
    n_dims = len(active_rows) * 256

    # Extract initial values for the active rows
    x0 = start[rows_idx].flatten().numpy().astype(np.float64)

    overall_best = start.clone()
    overall_best_f = -float("inf")
    overall_best_bd = {}
    history = []

    def _rebuild_tensor(x_flat):
        """Reconstruct full 510×256 tensor from flat active-row vector."""
        t = start.clone()
        patch = torch.tensor(x_flat, dtype=torch.float32).reshape(len(active_rows), 256)
        t[rows_idx] = patch
        return t

    if verbose:
        print(f"  CMA-ES: {n_dims} dims ({len(active_rows)} rows × 256)")
        print(f"  sigma0={sigma0}, popsize={popsize}, max_iters={iters}")

    es = cma.CMAEvolutionStrategy(x0, sigma0, {
        "maxiter": iters,
        "popsize": popsize,
        "verbose": -1,     # suppress cma's own output
        "seed": 42,
    })

    gen = 0
    while not es.stop():
        gen += 1
        solutions = es.ask()
        fits = []

        for x in solutions:
            tensor = _rebuild_tensor(x)
            f, bd = fitness_fn(tensor)
            fits.append(-f)  # CMA-ES minimizes, we maximize

            if f > overall_best_f:
                overall_best = tensor.clone()
                overall_best_f = f
                overall_best_bd = bd

                if verbose:
                    print(
                        f"  gen {gen:3d}  ★ NEW BEST  fitness={f:.5f}  "
                        f"sim={bd['sim_to_target']:.4f}"
                    )
                if checkpoint:
                    checkpoint.dump(
                        tensor, step=gen, fitness=f,
                        breakdown=bd, label=f"cma_best_{gen:03d}",
                    )

        es.tell(solutions, fits)

        history.append({
            "generation": gen,
            "best_fitness": round(overall_best_f, 5),
            "sigma": round(float(es.sigma), 6),
        })

        if verbose and gen % 5 == 0:
            print(f"  gen {gen:3d}  best={overall_best_f:.5f}  sigma={es.sigma:.4f}")

        if checkpoint and gen % listen_every == 0:
            checkpoint.dump(
                overall_best, step=gen, fitness=overall_best_f,
                breakdown=overall_best_bd, label=f"cma_gen_{gen:03d}",
            )

    if verbose:
        print(f"  CMA-ES stopped after {gen} generations. "
              f"Reason: {es.stop()}")

    return overall_best, overall_best_f, overall_best_bd, history


# ======================================================================
# Main entry point
# ======================================================================

def main():
    import src  # noqa: F401 — trigger path setup
    import synth
    import similarity as sim
    from src.fitness import VoiceFitness
    from src.row_utils import get_active_rows
    from src.listen import ListenCheckpoint

    ap = argparse.ArgumentParser(
        description="Perturbation search in voice-tensor space (Rung 2)"
    )
    ap.add_argument("--reference_dir", default=None)
    ap.add_argument("--start", required=True, help="Starting .pt tensor")
    ap.add_argument("--strategy", choices=["annealed", "cmaes"], default="annealed")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--step", type=float, default=0.04,
                    help="Initial step size (annealed) or sigma0 (CMA-ES)")
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--popsize", type=int, default=8,
                    help="CMA-ES population size")
    ap.add_argument("--listen_every", type=int, default=5)
    ap.add_argument("--out", default="voice.pt")
    ap.add_argument("--run_name", default=None,
                    help="Run name (default: auto from strategy)")
    args = ap.parse_args()

    ref_dir = args.reference_dir or src.REFERENCE_DIR
    run_name = args.run_name or f"run02_{args.strategy}"

    print("=" * 60)
    print(f"PERTURBATION SEARCH — {args.strategy.upper()}")
    print("=" * 60)

    # --- Setup ---
    target_emb = sim.target_embedding(ref_dir)
    start_tensor = synth.load_voice(args.start)
    print(f"Loaded start tensor: {args.start} (shape={start_tensor.shape})")

    # Determine active rows
    active_rows = get_active_rows(EVAL_TEXTS, pad=3)
    print(f"Active rows for eval texts: {active_rows}")

    # Create fitness evaluator
    vf = VoiceFitness(target_emb, EVAL_TEXTS)
    checkpoint = ListenCheckpoint(run_name, reference_dir=ref_dir)

    # Save config
    config = {
        "strategy": args.strategy,
        "start": args.start,
        "iters": args.iters,
        "step": args.step,
        "restarts": args.restarts,
        "eval_texts": EVAL_TEXTS,
        "active_rows": active_rows,
    }
    checkpoint.save_config(config)

    # Evaluate starting point
    start_f, start_bd = vf.evaluate(start_tensor)
    print(f"\nStarting fitness: {start_f:.5f}")
    print(f"  breakdown: {start_bd}")

    # --- Run search ---
    t0 = time.time()

    if args.strategy == "annealed":
        best, best_f, best_bd, history = annealed_random_walk(
            start_tensor,
            vf.evaluate,
            active_rows,
            iters=args.iters,
            initial_step=args.step,
            final_step=args.step * 0.1,
            restarts=args.restarts,
            listen_every=args.listen_every,
            checkpoint=checkpoint,
        )
    elif args.strategy == "cmaes":
        best, best_f, best_bd, history = cmaes_search(
            start_tensor,
            vf.evaluate,
            active_rows,
            iters=args.iters,
            sigma0=args.step,
            popsize=args.popsize,
            listen_every=args.listen_every,
            checkpoint=checkpoint,
        )

    elapsed = time.time() - t0

    # --- Results ---
    print(f"\n{'=' * 60}")
    print(f"SEARCH COMPLETE in {elapsed:.0f}s")
    print(f"  strategy:   {args.strategy}")
    print(f"  iterations: {args.iters} × {args.restarts + 1} restarts")
    print(f"  start:      {start_f:.5f}")
    print(f"  final best: {best_f:.5f} (Δ = {best_f - start_f:+.5f})")
    print(f"  breakdown:  {best_bd}")
    print(f"  {vf.cache_stats()}")
    print(f"{'=' * 60}")

    # Save final tensor
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            args.out)
    torch.save(best, out_path)
    print(f"\nSaved voice tensor: {out_path}")

    # Save best in run directory
    checkpoint.save_best(best, best_f, best_bd)

    # A/B comparison
    ref_wavs = [f for f in os.listdir(ref_dir) if f.endswith(".wav")]
    ref_wav_path = os.path.join(ref_dir, ref_wavs[0]) if ref_wavs else None
    checkpoint.dump_ab_comparison(
        best, start_tensor,
        text=EVAL_TEXTS[0],
        reference_wav_path=ref_wav_path,
    )

    # Final listen
    import soundfile as sf
    for i, text in enumerate(EVAL_TEXTS):
        wav = synth.synthesize(text, best)
        fname = f"listen_final_s{i}.wav"
        sf.write(os.path.join(os.path.dirname(out_path), fname), wav, synth.SR)
        print(f"  wrote {fname}")

    print("\n🎧 LISTEN TO THE OUTPUTS BEFORE SUBMITTING!")


if __name__ == "__main__":
    main()
