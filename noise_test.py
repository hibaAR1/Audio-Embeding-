# Copyright (c) 2026 Hiba Arbel. Released under the MIT License (see the LICENSE file).
"""
Noise test for the cascade (pilot on ESC-50, one seed, test fold 1).

Question: when the audio is noisy, does the cascade still work? In particular, does PANNs become
less confident (so that AST is called more often), or does it stay confident and wrong?

Step 1 (slow, one noise level at a time): add white Gaussian noise at a given SNR to the clips of
test fold 1 and extract the PANNs and AST embeddings of the noisy clips, with exactly the same code
as extract_features.py.
Step 2 (fast): train the two heads on the clean folds 2-5 (seed 0, same training code as
crossgated.py), then test them on the clean fold 1 and on every noisy version of fold 1. The cascade
uses the same fixed threshold tau for all the conditions (by default the value chosen on the clean
data for fold 1: 0.85).

Usage (run it in the project folder, next to extract_features.py and crossgated.py):
  python noise_test.py extract  --data "C:\\path\\to\\ESC-50" --snr 10 --out C:\\Users\\21268\\noise_results
  python noise_test.py extract  --data "C:\\path\\to\\ESC-50" --snr 0  --out C:\\Users\\21268\\noise_results
  python noise_test.py evaluate --out C:\\Users\\21268\\noise_results --tau 0.85
"""
import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np

T_PANNS, T_BOTH = 420.0, 3417.0      # ms per clip (Table 4 of the article)
TEST_FOLD = 1
CHECKPOINT_EVERY = 25


def make_noise(kind, n, rng):
    """Unit-power noise: 'white' (flat spectrum) or 'pink' (power ~ 1/f, closer to many real backgrounds)."""
    white = rng.normal(0.0, 1.0, size=n)
    if kind == "white":
        return white
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]
    noise = np.fft.irfft(spec / np.sqrt(freqs), n=n)
    return noise / np.sqrt(np.mean(noise ** 2))


def add_noise(wav, snr_db, rng, kind="white"):
    """Noise of the given kind at a given SNR (power of the whole 5 s clip)."""
    power = float(np.mean(wav ** 2))
    if power <= 0:
        return wav
    noise_power = power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power) * make_noise(kind, wav.shape[0], rng)
    return (wav + noise).astype(np.float32)


def tag(kind, snr):
    """File tag: white noise keeps the old names (noisy_snr10.npz), pink gets noisy_pink_snr10.npz."""
    return f"snr{snr}" if kind == "white" else f"{kind}_snr{snr}"


BACKGROUND_CLASSES = {0, 2, 5, 9}   # UrbanSound8K: air_conditioner, children_playing, engine_idling, street_music


def load_background(path, rng, n, sr):
    """A real recording used as noise: mono, resampled, repeated or cropped to n samples, unit power."""
    import librosa
    bg, _ = librosa.load(path, sr=sr, mono=True)
    if len(bg) < n:
        bg = np.tile(bg, int(np.ceil(n / max(len(bg), 1))))
    start = int(rng.integers(0, len(bg) - n + 1))
    bg = bg[start:start + n].astype(np.float64)
    power = float(np.mean(bg ** 2))
    return None if power <= 1e-12 else bg / np.sqrt(power)


def mix_background(wav, bg_unit, snr_db):
    """Add a unit-power background to the clip at the given SNR (power of the whole clip)."""
    power = float(np.mean(wav ** 2))
    if power <= 0:
        return wav
    return (wav + np.sqrt(power / (10 ** (snr_db / 10))) * bg_unit).astype(np.float32)


def extract(args):
    import librosa
    import torch
    import extract_features as ef

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"noisy_{tag(args.noise, args.snr)}.npz"
    partial = out_dir / f"_partial_{tag(args.noise, args.snr)}.npz"
    if final.exists():
        print(f"{final} exists already. Nothing to do.")
        return

    files = ef.list_files("esc50", args.data)
    sel = np.flatnonzero(files["fold"].to_numpy() == TEST_FOLD)      # indices in the whole dataset
    missing = [files["path"].iloc[i] for i in sel if not os.path.exists(files["path"].iloc[i])]
    if missing:
        print(f"ERROR: {len(missing)} audio files not found, for example:\n  {missing[0]}")
        sys.exit(1)

    bank = None
    if args.noise == "urban":
        if not args.noise_data:
            print("ERROR: --noise-data is needed for urban noise (the UrbanSound8K folder).")
            sys.exit(1)
        ufiles = ef.list_files("urban", args.noise_data)
        ufiles = ufiles[ufiles["label"].isin(BACKGROUND_CLASSES)]
        bank = [p for p in ufiles["path"] if os.path.exists(p)]
        if not bank:
            print("ERROR: no UrbanSound8K background file found. Check --noise-data.")
            sys.exit(1)
        print(f"Real background noise: {len(bank)} UrbanSound8K recordings "
              f"(air conditioner, children playing, engine idling, street music)")

    ef.ensure_panns_files()
    from panns_inference import AudioTagging
    from transformers import ASTFeatureExtractor, ASTModel
    panns = AudioTagging(checkpoint_path=str(ef.PANNS_CKPT), device=device)
    ast_fe = ASTFeatureExtractor.from_pretrained(ef.AST_MODEL)
    ast = ASTModel.from_pretrained(ef.AST_MODEL).to(device).eval()

    n = len(sel)
    P = np.zeros((n, 2048), np.float32)
    A = np.zeros((n, 768), np.float32)
    start = 0
    if partial.exists():
        z = np.load(partial)
        start = int(z["done"])
        P[:start], A[:start] = z["P"][:start], z["A"][:start]
        print(f"Resuming at clip {start}/{n}")
    print(f"ESC-50 fold {TEST_FOLD}: {n} clips, {args.noise} noise, SNR = {args.snr} dB | device = {device}", flush=True)

    t0 = time.time()
    for k in range(start, n):
        i = int(sel[k])
        wav32, _ = ef.load_audio(files["path"].iloc[i])
        rng = np.random.default_rng(1000 * (args.snr + 100) + i + {"white": 0, "pink": 7, "urban": 13}[args.noise])   # same noise if rerun
        if args.noise == "urban":
            bg = None
            while bg is None:
                bg = load_background(bank[int(rng.integers(len(bank)))], rng, len(wav32), ef.SR)
            wav32 = mix_background(wav32, bg, args.snr)
        else:
            wav32 = add_noise(wav32, args.snr, rng, args.noise)

        _, emb = panns.inference(wav32[None, :])
        P[k] = np.asarray(emb).reshape(-1)

        wav16 = librosa.resample(wav32, orig_sr=ef.SR, target_sr=ef.AST_SR)
        inputs = ast_fe(wav16, sampling_rate=ef.AST_SR, return_tensors="pt")
        inputs = {key: v.to(device) for key, v in inputs.items()}
        with torch.no_grad():
            hidden = ast(**inputs).last_hidden_state[0]
        A[k] = hidden.mean(0).cpu().numpy()          # mean of all the tokens = ast.npy of the article

        done = k + 1
        if done % CHECKPOINT_EVERY == 0 or done == n:
            np.savez(partial, P=P, A=A, done=done)
            speed = (done - start) / (time.time() - t0)
            print(f"  {done}/{n}  ({speed:.2f} clips/s, about {(n - done) / max(speed, 1e-9) / 60:.0f} min left)",
                  flush=True)

    np.savez(final, P=P, A=A, index=sel)
    partial.unlink(missing_ok=True)
    print(f"Done: {final}")


def evaluate(args):
    import re
    import torch
    from sklearn.preprocessing import StandardScaler
    import crossgated as cg
    from cascade_test import predict_proba

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features_dir = args.features or os.path.join("features_v2", "esc50")
    p, s, y, folds = cg.load_features(features_dir, "ast.npy")
    n_cls = len(np.unique(y))
    tr, te = folds != TEST_FOLD, folds == TEST_FOLD
    sc_p, sc_s = StandardScaler().fit(p[tr]), StandardScaler().fit(s[tr])
    Pt, St = sc_p.transform(p[tr]).astype(np.float32), sc_s.transform(s[tr]).astype(np.float32)

    # test conditions: clean + every noisy file found (white first, then pink; strongest SNR first)
    found = []
    for f in Path(args.out).glob("noisy_*snr*.npz"):
        m = re.fullmatch(r"noisy_(?:(pink|urban)_)?snr(-?\d+)", f.stem)
        if m:
            found.append(({None: 0, "pink": 1, "urban": 2}[m.group(1)], -int(m.group(2)), f, m.group(1) or "white", int(m.group(2))))
    found.sort(key=lambda t: (t[0], t[1]))
    conditions = [("clean", p[te], s[te], y[te])]
    for _, _, f, kind, snr in found:
        z = np.load(f)
        conditions.append((f"{kind} {snr} dB", z["P"], z["A"], y[z["index"]]))
    if len(conditions) == 1:
        print("No noisy file found: run the 'extract' step first.")
        return

    rows = {c[0]: [] for c in conditions}        # name -> list over seeds of (pannns, cg, cascade, share, conf)
    for seed in args.seeds:
        print(f"Training the two heads on folds != {TEST_FOLD} (seed {seed}) ...", flush=True)
        m_p = cg.train_net("panns_only", Pt, St, y[tr], n_cls, seed, device)
        m_c = cg.train_net("crossgated", Pt, St, y[tr], n_cls, seed, device)
        for name, Pe, Ae, ye in conditions:
            Pe_ = sc_p.transform(Pe).astype(np.float32)
            Ae_ = sc_s.transform(Ae).astype(np.float32)
            prob_p = predict_proba(m_p, Pe_, Ae_, device)
            prob_c = predict_proba(m_c, Pe_, Ae_, device)
            conf = prob_p.max(1)
            use_ast = conf < args.tau
            pred = np.where(use_ast, prob_c.argmax(1), prob_p.argmax(1))
            rows[name].append([(prob_p.argmax(1) == ye).mean() * 100, (prob_c.argmax(1) == ye).mean() * 100,
                               (pred == ye).mean() * 100, use_ast.mean() * 100, conf.mean()])

    print(f"\nFixed threshold tau = {args.tau}   (test fold {TEST_FOLD}, {int(te.sum())} clips, "
          f"{len(args.seeds)} seed(s): mean +- std over the seeds)\n")
    summary = []
    print(f"{'condition':>14} | {'PANNs':>11} | {'CrossGated':>11} | {'cascade':>11} | {'AST share':>11} | "
          f"{'time (ms)':>9} | {'PANNs conf.':>11}")
    for name, _, _, _ in conditions:
        a = np.array(rows[name])
        mean, std = a.mean(0), a.std(0)
        t = T_PANNS + mean[3] / 100 * (T_BOTH - T_PANNS)
        print(f"{name:>14} | {mean[0]:5.1f}+-{std[0]:4.1f} | {mean[1]:5.1f}+-{std[1]:4.1f} | "
              f"{mean[2]:5.1f}+-{std[2]:4.1f} | {mean[3]:4.0f}%+-{std[3]:3.0f} | {t:9.0f} | {mean[4]:11.3f}")
        summary.append({"condition": name,
                        "panns_mean": mean[0], "panns_std": std[0], "cg_mean": mean[1], "cg_std": std[1],
                        "cascade_mean": mean[2], "cascade_std": std[2], "ast_share_mean": mean[3],
                        "ast_share_std": std[3], "time_ms": t, "panns_conf": mean[4]})
    import pandas as pd
    pd.DataFrame(summary).to_csv(Path(args.out) / "noise_summary.csv", index=False)
    print(f"\nSummary saved: {Path(args.out) / 'noise_summary.csv'}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="step", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--data", required=True, help="ESC-50 folder (the same as for extract_features.py)")
    e.add_argument("--snr", type=int, required=True, help="signal-to-noise ratio in dB (e.g. 10 or 0)")
    e.add_argument("--noise", choices=["white", "pink", "urban"], default="white")
    e.add_argument("--noise-data", default=None, help="UrbanSound8K folder (only for --noise urban)")
    e.add_argument("--out", default="noise_results")
    v = sub.add_parser("evaluate")
    v.add_argument("--out", default="noise_results")
    v.add_argument("--features", default=None)
    v.add_argument("--tau", type=float, default=0.85)
    v.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    extract(args) if args.step == "extract" else evaluate(args)


if __name__ == "__main__":
    main()
