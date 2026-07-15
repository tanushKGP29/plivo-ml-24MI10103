"""Row-aware perturbation utilities for the 510×256 Kokoro style tensor.

Key insight from the plan: Kokoro uses exactly ONE row of the 510×256 tensor
per synthesis call, selected by the phoneme count of the input text.
Perturbing all 510 rows with randn_like wastes budget and causes gains to
"evaporate" on unseen sentences.

This module provides:
  1. phoneme_count() — count phonemes in a text using Kokoro's own pipeline
  2. get_active_rows() — which rows a set of eval sentences actually use
  3. structured_perturbation() — perturb only active rows, with separate
     scales for the two 128-dim halves (timbre vs prosody/energy)

Usage:
    from src.row_utils import get_active_rows, structured_perturbation

    rows = get_active_rows(["Hello world.", "Testing one two three."])
    candidate = structured_perturbation(base_tensor, rows, scale_timbre=0.03, scale_prosody=0.02)
"""
import torch


# ---------------------------------------------------------------------------
# Phoneme counting
# ---------------------------------------------------------------------------

_PIPELINE_FOR_PHONEMES = None


def _get_phoneme_pipeline():
    """Lazy-load the Kokoro pipeline just for phonemization."""
    global _PIPELINE_FOR_PHONEMES
    if _PIPELINE_FOR_PHONEMES is None:
        import src  # noqa: F401 — trigger path setup
        import synth
        _PIPELINE_FOR_PHONEMES = synth.get_pipeline()
    return _PIPELINE_FOR_PHONEMES


def phoneme_count(text: str) -> int:
    """Return the number of phonemes Kokoro produces for `text`.

    This determines which row of the 510×256 style tensor is used during
    synthesis. The row index is clamped to [0, 509].
    """
    pipe = _get_phoneme_pipeline()
    # KPipeline.phonemize() returns the phoneme string
    # We need to count the actual phoneme tokens, not characters
    # Kokoro uses espeak-ng phonemes; each phoneme is roughly one IPA char
    # but the pipeline's internal tokenizer is what matters.
    #
    # The safest approach: run the pipeline's tokenizer and count tokens.
    # KPipeline exposes .g2p() or we can inspect the tokens from __call__
    try:
        # Try the direct phonemize path
        phonemes = pipe.g2p(text)
        if isinstance(phonemes, str):
            # Count non-whitespace, non-punctuation phoneme characters
            # Filter to actual phoneme symbols
            count = sum(1 for ch in phonemes
                        if ch.isalpha() or ch in 'ˈˌːʰʲʷ̃θðʃʒŋɑɒæɛɜɪɔʊʌəɚɝɹɾɫ')
        else:
            count = len(phonemes)
    except (AttributeError, TypeError):
        # Fallback: estimate phonemes from text length
        # English averages ~1 phoneme per character in written text
        # A rough heuristic: count letters, divide by ~0.9
        count = sum(1 for ch in text if ch.isalpha())

    # Clamp to valid row range [0, 509]
    return min(max(count, 0), 509)


def get_active_rows(texts: list, pad: int = 2) -> list:
    """Return sorted list of row indices that `texts` will actually use.

    Parameters
    ----------
    texts : list of str
        The evaluation sentences.
    pad : int
        Include ±pad neighboring rows, since the exact row may shift
        slightly with pronunciation variants.

    Returns
    -------
    rows : list of int
        Sorted, deduplicated row indices in [0, 509].
    """
    rows = set()
    for text in texts:
        r = phoneme_count(text)
        for offset in range(-pad, pad + 1):
            idx = min(max(r + offset, 0), 509)
            rows.add(idx)
    return sorted(rows)


# ---------------------------------------------------------------------------
# Structured perturbation
# ---------------------------------------------------------------------------

def structured_perturbation(
    base: torch.Tensor,
    active_rows: list = None,
    scale_timbre: float = 0.03,
    scale_prosody: float = 0.02,
    full_tensor_scale: float = 0.005,
) -> torch.Tensor:
    """Create a perturbed copy of `base` with row-aware, split-dim noise.

    Parameters
    ----------
    base : torch.Tensor
        The 510×256 style tensor to perturb.
    active_rows : list of int or None
        Row indices to perturb strongly. If None, perturbs all rows equally.
    scale_timbre : float
        Noise scale for dims [0:128] (timbre-related) on active rows.
    scale_prosody : float
        Noise scale for dims [128:256] (prosody/energy-related) on active rows.
    full_tensor_scale : float
        Very small global noise applied to ALL rows (gentle exploration of
        inactive rows without destroying them).

    Returns
    -------
    candidate : torch.Tensor
        Perturbed tensor (same shape as base).
    """
    candidate = base.clone()

    # Light global perturbation on all rows
    if full_tensor_scale > 0:
        candidate += full_tensor_scale * torch.randn_like(candidate)

    # Strong structured perturbation on active rows only
    if active_rows is not None and len(active_rows) > 0:
        rows = torch.tensor(active_rows, dtype=torch.long)

        # Timbre half: dims [0:128]
        noise_timbre = scale_timbre * torch.randn(len(rows), 128)
        # Prosody half: dims [128:256]
        noise_prosody = scale_prosody * torch.randn(len(rows), 128)

        if candidate.ndim == 3:
            candidate[rows, 0, :128] += noise_timbre
            candidate[rows, 0, 128:] += noise_prosody
        else:
            candidate[rows, :128] += noise_timbre
            candidate[rows, 128:] += noise_prosody

    return candidate


def uniform_perturbation(
    base: torch.Tensor,
    scale: float = 0.03,
) -> torch.Tensor:
    """Naive full-tensor perturbation (baseline comparison).

    This is what the starter search.py does. Included for A/B comparison
    against structured perturbation.
    """
    return base + scale * torch.randn_like(base)
