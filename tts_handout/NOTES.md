# NOTES — Voice Cloning Summary

*(≤10 sentences as specified in the assignment brief)*

1. **Fitness function**: Raw Resemblyzer cosine similarity is gameable — it converges on raspy, artifact-heavy audio that scores high but sounds terrible. Our fitness adds self-consistency (embeddings across sentences should agree), artifact penalty (clipping, silence, energy flatness), and an intelligibility-risk proxy.

2. **Best result**: Run 04 (shared 256-dim offset search), held-out `sim_to_target = 0.63592` — the highest of any candidate on held-out sentences/clips, beating Run 02's in-sample-tuned `best_095` (0.59871 held-out) by +0.037, despite Run 02 having a *higher* in-sample score. This is the number that should generalize.

3. **Starting point**: Top blend voices were `hf_beta` (51.8%, Hindi/Indian female) and `if_sara` (32.3%, Indian female), with minor contributions from `af_aoede`, `jf_tebukuro`, `bf_lily`, `pf_dora`. Best blend scored 0.6065 in-sample / 0.59002 held-out, before any perturbation search.

4. **Structured perturbation**: The 510×256 tensor uses one row per synthesis (selected by phoneme count). Perturbing all 510 rows wastes budget; we only jitter the ~10–15 rows our eval sentences actually use, plus padding.

5. **Dimension splitting**: Dims [0:128] and [128:256] control different aspects (timbre vs prosody/energy). Separate perturbation scales let us tune each independently.

6. **Why similarity plateaued**: not genuine convergence — it was overfitting. Runs 01–03 all evaluated on the *same 3 sentences* used to search, with a target embedding built from *all 8* reference wavs, so each run's "improvement" was partly just fitting that specific in-sample setup harder. Confirmed by re-scoring all candidates on held-out sentences/clips: Run 02's `best_095` (highest in-sample score, 0.6249) dropped to 0.59871 held-out, while a differently-shaped candidate (Run 04's shared-offset search) that scored *lower* in absolute in-sample terms generalized best (0.63592 held-out). The per-row perturbation search itself was also a contributing structural cause — it operates in a large (~2.5–4k dim), off-manifold space restricted to the rows the 3 training sentences happen to hit, so gains don't transfer to sentences that hit other rows.

7. **Annealing and restarts**: Exponential step-size decay from 0.04→0.004 with Metropolis acceptance prevented premature convergence. Restarts from best-so-far helped escape local optima.

8. **Caching**: Effective for Runs 01–03, where per-row perturbations often left many rows untouched and repeated evaluations hit the cache. Deliberately *not* used in Run 04 — a shared 256-dim offset changes every row on every candidate, so cache hit rate would be near zero; the loop synthesizes fresh each iteration instead of paying for a cache that wouldn't pay off.

9. **Listening**: Not independently re-verified by ear in this session (text-only, no audio playback) — RUNLOG's Run 01/02 listening notes predate this session. `runs/run04_sharedoffset/` and `runs/run03_quicktune/` both have `.wav` checkpoints; a real reference-vs-candidate listen is still owed before trusting this submission fully, per the assignment's own listening-discipline requirement.

10. **Key takeaway**: start with the held-out split and a low-dimensional, on-manifold search space (shared offset / PCA over stock voices) from Rung 1 onward, instead of defaulting to full per-row tensor perturbation and only checking generalization at the end — the gap between in-sample and held-out scores (Run 02: 0.6249 → 0.599) shows how easy it is to climb a number that doesn't transfer.
