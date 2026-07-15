"""Rung 3 (stretch): gradient descent through the frozen Kokoro model.

KModel.forward_with_tokens is wrapped in @torch.no_grad() in the shipped
library. torch.no_grad's __call__ decorator preserves __wrapped__ (via
functools.wraps), so we can call the *exact* undecorated implementation
directly to keep autograd enabled, instead of hand-transcribing it (safer:
any future kokoro version change is still reflected correctly here).

Usage:
    python -m src.gradient_search              # feasibility check + search
    python -m src.gradient_search --check-only  # just the feasibility check
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F


def build_mel_filterbank(sr=16000, n_fft=400, n_mels=40, fmin=0.0, fmax=None):
    """HTK-style mel filterbank, shape (n_mels, n_fft//2 + 1). Close enough
    to librosa/resemblyzer's Slaney filters for a differentiable *proxy*
    loss -- the real (non-differentiable) pipeline is what actually scores
    the result afterward."""
    fmax = fmax or sr / 2

    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bin_pts = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bin_pts[m - 1], bin_pts[m], bin_pts[m + 1]
        if f_center > f_left:
            for k in range(f_left, f_center):
                fb[m - 1, k] = (k - f_left) / (f_center - f_left)
        if f_right > f_center:
            for k in range(f_center, f_right):
                fb[m - 1, k] = (f_right - k) / (f_right - f_center)
    return torch.from_numpy(fb)


def differentiable_embed(wav_24k, voice_encoder, mel_fb, n_fft=400, hop=160, n_partial=160):
    """wav_24k: 1D torch tensor (requires_grad-carrying). Returns a 256-d
    L2-normed embedding, differentiable w.r.t. wav_24k."""
    orig_len = wav_24k.shape[-1]
    new_len = max(int(round(orig_len * 16000 / 24000)), n_fft + 1)
    wav_16k = F.interpolate(wav_24k.view(1, 1, -1), size=new_len, mode="linear",
                             align_corners=False).view(-1)

    window = torch.hann_window(n_fft, device=wav_16k.device)
    stft = torch.stft(wav_16k, n_fft=n_fft, hop_length=hop, window=window,
                       center=True, return_complex=True)
    power = stft.abs() ** 2                       # (freq, time)
    mel = (mel_fb.to(wav_16k.device) @ power).T    # (time, n_mels)

    T = mel.shape[0]
    if T < n_partial:
        mel = F.pad(mel, (0, 0, 0, n_partial - T))
    else:
        mel = mel[:n_partial]

    emb = voice_encoder(mel.unsqueeze(0)).squeeze(0)   # already L2-normed by VoiceEncoder.forward
    return emb


def get_phoneme_string_and_row(pipe, text):
    """Exactly mirrors kokoro.pipeline.KPipeline.__call__'s lang 'a'/'b' path
    (phonemes/row selection) -- see kokoro/pipeline.py:374-386."""
    _, tokens = pipe.g2p(text)
    ps = None
    for _gs, ps_i, _tks in pipe.en_tokenize(tokens):
        if ps_i:
            ps = ps_i
            break
    if ps is None:
        raise RuntimeError(f"no phonemes produced for: {text!r}")
    if len(ps) > 510:
        ps = ps[:510]
    row_idx = len(ps) - 1
    return ps, row_idx


def differentiable_synthesize(model, pipe, text, ref_s_row, speed=1.0):
    """ref_s_row: (1, 256) tensor (already row-selected), requires_grad
    carrying. Returns 1D float32 waveform, differentiable w.r.t. ref_s_row."""
    ps, _ = get_phoneme_string_and_row(pipe, text)
    input_ids = list(filter(lambda i: i is not None, map(lambda p: model.vocab.get(p), ps)))
    input_ids = torch.LongTensor([[0, *input_ids, 0]]).to(model.device)
    ref_s_row = ref_s_row.to(model.device)

    orig_fn = model.__class__.forward_with_tokens.__wrapped__
    audio, _pred_dur = orig_fn(model, input_ids, ref_s_row, speed)
    return audio.squeeze()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seconds", type=int, default=180)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    import src  # noqa: F401 path setup
    import synth
    import similarity as sim_mod
    from src.row_utils import get_active_rows

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ref_dir = src.REFERENCE_DIR
    ref_files = sorted(glob.glob(os.path.join(ref_dir, "*.wav")))
    train_files = ref_files[:5]   # same split as finalize_run.py

    train_target_emb = None

    def embedding_from_files(files):
        embs = np.stack([sim_mod.embed_file(f) for f in files])
        m = embs.mean(axis=0)
        return m / (np.linalg.norm(m) + 1e-9)

    train_target_emb = embedding_from_files(train_files)
    target_emb_t = torch.from_numpy(train_target_emb).float()

    TRAIN_TEXTS = [
        "Please confirm your order number after the beep.",
        "The total for this month comes to one thousand two hundred and forty five rupees.",
        "I will call you back tomorrow at three thirty.",
    ]

    pipe = synth.get_pipeline()
    model = pipe.model
    from resemblyzer import VoiceEncoder
    voice_encoder = VoiceEncoder("cpu", verbose=False)
    for p in voice_encoder.parameters():
        p.requires_grad_(False)
    voice_encoder.eval()
    mel_fb = build_mel_filterbank()

    start_path = os.path.join(ROOT, "runs", "run04_sharedoffset", "best.pt")
    if not os.path.exists(start_path):
        start_path = os.path.join(ROOT, "runs", "run02_annealed", "best_095.pt")
    start_tensor = synth.load_voice(start_path)
    print(f"starting from {start_path}, shape={start_tensor.shape}")

    active_rows = get_active_rows(TRAIN_TEXTS, pad=3)
    print(f"active rows: {active_rows}")

    # ==================================================================
    # Feasibility spike: one forward+backward, check where gradient lands
    # ==================================================================
    row_idx = active_rows[len(active_rows) // 2]
    ref_s_row = start_tensor[row_idx].clone().detach().requires_grad_(True)  # (1,256)

    t0 = time.time()
    audio = differentiable_synthesize(model, pipe, TRAIN_TEXTS[0], ref_s_row)
    emb = differentiable_embed(audio, voice_encoder, mel_fb)
    loss = 1.0 - torch.dot(emb, target_emb_t)
    loss.backward()
    elapsed = time.time() - t0

    grad = ref_s_row.grad.squeeze(0)   # (256,)
    timbre_grad_norm = grad[:128].norm().item()
    prosody_grad_norm = grad[128:].norm().item()
    print(f"\nFEASIBILITY CHECK ({elapsed:.1f}s/step):")
    print(f"  loss={loss.item():.5f}  proxy_sim={1 - loss.item():.5f}")
    print(f"  timbre  grad norm [0:128]  = {timbre_grad_norm:.6f}")
    print(f"  prosody grad norm [128:256] = {prosody_grad_norm:.6f}")

    # cross-check proxy similarity against the real (non-differentiable) pipeline
    real_wav = synth.synthesize(TRAIN_TEXTS[0], start_tensor)
    real_emb = sim_mod.embed_wav_array(real_wav)
    real_sim = sim_mod.cosine(real_emb, train_target_emb)
    print(f"  real (Resemblyzer) sim on same tensor/text: {real_sim:.5f}")
    print(f"  proxy vs real gap: {abs((1 - loss.item()) - real_sim):.5f}")

    if timbre_grad_norm < 1e-8 and prosody_grad_norm < 1e-8:
        print("\nNO GRADIENT AT ALL -- bypass didn't work as expected. Stopping (no-go).")
        return
    if args.check_only:
        print("\n--check-only set, stopping after feasibility spike.")
        return

    proxy_gap = abs((1 - loss.item()) - real_sim)
    if proxy_gap > 0.15:
        print(f"\nProxy loss diverges too far from real similarity (gap={proxy_gap:.3f} > 0.15).")
        print("Not trustworthy as an optimization signal -- stopping (no-go), falling back to Run 04.")
        return

    # ==================================================================
    # Optimization: both halves get gradient (per the check above), so
    # optimize the full 256 dims of the active rows.
    # ==================================================================
    print(f"\nGo: optimizing active-row dims for up to {args.steps} steps / {args.seconds}s...")
    run_dir = os.path.join(ROOT, "runs", "run05_graddescent")
    os.makedirs(run_dir, exist_ok=True)

    active_rows_t = torch.tensor(active_rows, dtype=torch.long)
    base = start_tensor.clone().detach()
    param = base[active_rows_t].clone().detach().requires_grad_(True)  # (n_active, 1, 256)
    optimizer = torch.optim.Adam([param], lr=args.lr)

    t0 = time.time()
    best_loss = float("inf")
    best_tensor = base.clone()
    step = 0
    while step < args.steps and time.time() - t0 < args.seconds:
        step += 1
        optimizer.zero_grad()
        full = base.clone()
        full = full.index_copy(0, active_rows_t, param)

        losses = []
        for text in TRAIN_TEXTS:
            _, r = get_phoneme_string_and_row(pipe, text)
            audio = differentiable_synthesize(model, pipe, text, full[r])
            emb = differentiable_embed(audio, voice_encoder, mel_fb)
            losses.append(1.0 - torch.dot(emb, target_emb_t))
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()

        l = loss.item()
        print(f"  step {step:3d}  loss={l:.5f}  proxy_sim={1-l:.5f}  [{time.time()-t0:.0f}s]")
        if l < best_loss:
            best_loss = l
            best_tensor = full.detach().clone()
            torch.save(best_tensor, os.path.join(run_dir, f"best_{step:03d}.pt"))

    torch.save(best_tensor, os.path.join(run_dir, "best.pt"))
    print(f"\ngradient search done: {step} steps, {time.time()-t0:.0f}s, best proxy_sim={1-best_loss:.5f}")
    print(f"saved: {os.path.join(run_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
