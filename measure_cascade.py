# Copyright (c) 2026 Hiba Arbel. Released under the MIT License (see the LICENSE file).
"""
Real (end-to-end) time of the confidence cascade, measured on the CPU.

In the article, the time of the cascade is ESTIMATED with  T = 420 + p (3417 - 420) ms  from the
times measured in Table 4. This script RUNS the real cascade clip by clip and measures the time with
a stopwatch, so that the estimate can be checked:

  1. train the two heads (PANNs only and CrossGated) on the folds != test fold, as in the article;
  2. take N random clips of the test fold (audio already loaded: the reading of the file is not timed);
  3. cascade: PANNs -> head -> confidence q. If q >= tau keep the prediction, else AST -> CrossGated;
  4. CrossGated alone (both encoders for every clip), on the SAME clips, for comparison;
  5. print the mean time per clip, the share of AST calls, the accuracy and the speed-up.

The same machine, the same threads (4 by default, like Table 4) and the same clips are used for the
cascade and for CrossGated. Close the other programs: the times depend on the load of the computer.
The resampling 32 kHz -> 16 kHz needed by AST is included in the AST branch (it is a real cost of the
cascade; the AST time of Table 4 does not include it).

Usage (in the project folder, .venv activated, next to extract_features.py, crossgated.py and
cascade_test.py):
  python measure_cascade.py --dataset esc50 --data "F:\\AUDIO EMBEDDING\\ESC-50"
  python measure_cascade.py --dataset urban --data "C:\\Users\\21268\\Downloads\\UrbanSound8K"
Options: --n 100 (clips)  --tau 0.85  --fold 1  --threads 4  --seed 0  --out results_cost
Output: results_cost/cascade_timing_<dataset>.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np

T_PANNS, T_BOTH = 420.0, 3417.0      # ms per clip (Table 4), used only to print the estimate
DEFAULT_TAU = {"esc50": 0.85, "urban": 0.91}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["esc50", "urban"], default="esc50")
    ap.add_argument("--data", required=True, help="folder of the dataset (ESC-50 or UrbanSound8K)")
    ap.add_argument("--features", default=None, help="default: features_v2/<dataset>")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_cost")
    args = ap.parse_args()
    tau = args.tau if args.tau is not None else DEFAULT_TAU[args.dataset]
    features_dir = args.features or str(Path("features_v2") / args.dataset)

    import torch
    import librosa
    from sklearn.preprocessing import StandardScaler
    import extract_features as ef
    import crossgated as cg
    from cascade_test import predict_proba

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")                       # Table 4 was measured on the CPU
    print(f"Dataset {args.dataset} | test fold {args.fold} | tau = {tau} | {args.n} clips | "
          f"CPU, {torch.get_num_threads()} threads", flush=True)
    print("Close the other programs: the times depend on the load of the computer.\n", flush=True)

    # 1) heads, trained on the other folds (same code as the article)
    p, s, y, folds = cg.load_features(features_dir, "ast.npy")
    files = ef.list_files(args.dataset, args.data)
    if len(files) != len(y) or not np.array_equal(files["fold"].to_numpy(), folds):
        print("ERROR: the dataset folder does not match the saved features (number of clips or folds).")
        return
    n_cls = len(np.unique(y))
    tr = folds != args.fold
    sc_p, sc_s = StandardScaler().fit(p[tr]), StandardScaler().fit(s[tr])
    Pt, St = sc_p.transform(p[tr]).astype(np.float32), sc_s.transform(s[tr]).astype(np.float32)
    print("Training the two heads ...", flush=True)
    m_p = cg.train_net("panns_only", Pt, St, y[tr], n_cls, args.seed, device)
    m_c = cg.train_net("crossgated", Pt, St, y[tr], n_cls, args.seed, device)

    # 2) the clips (audio loaded first: reading the files is not part of the timed pipeline)
    idx = np.flatnonzero(folds == args.fold)
    rng = np.random.default_rng(args.seed)
    sel = rng.choice(idx, size=min(args.n, len(idx)), replace=False)
    wavs = [ef.load_audio(files["path"].iloc[int(i)])[0] for i in sel]
    labels = y[sel]

    # encoders
    ef.ensure_panns_files()
    from panns_inference import AudioTagging
    from transformers import ASTFeatureExtractor, ASTModel
    panns = AudioTagging(checkpoint_path=str(ef.PANNS_CKPT), device="cpu")
    ast_fe = ASTFeatureExtractor.from_pretrained(ef.AST_MODEL)
    ast = ASTModel.from_pretrained(ef.AST_MODEL).to(device).eval()
    zero_s = np.zeros((1, 768), np.float32)            # the PANNs-only head does not use the AST input

    def run_panns(w32):
        _, emb = panns.inference(w32[None, :])
        return sc_p.transform(np.asarray(emb).reshape(1, -1)).astype(np.float32)

    def run_ast(w32):
        w16 = librosa.resample(w32, orig_sr=ef.SR, target_sr=ef.AST_SR)
        inputs = {k: v.to(device) for k, v in ast_fe(w16, sampling_rate=ef.AST_SR, return_tensors="pt").items()}
        with torch.no_grad():
            hidden = ast(**inputs).last_hidden_state[0]
        return sc_s.transform(hidden.mean(0).cpu().numpy().reshape(1, -1)).astype(np.float32)

    def cascade_clip(w32):
        t0 = time.perf_counter()
        xp = run_panns(w32)
        prob = predict_proba(m_p, xp, zero_s, device)[0]
        if prob.max() >= tau:
            pred, used = int(prob.argmax()), False
        else:
            xs = run_ast(w32)
            pred, used = int(predict_proba(m_c, xp, xs, device)[0].argmax()), True
        return time.perf_counter() - t0, pred, used

    def full_clip(w32):
        t0 = time.perf_counter()
        xp = run_panns(w32)
        xs = run_ast(w32)
        pred = int(predict_proba(m_c, xp, xs, device)[0].argmax())
        return time.perf_counter() - t0, pred

    print("Warm-up ...", flush=True)
    for w in wavs[:3]:
        cascade_clip(w)
        full_clip(w)

    # 3) cascade, then 4) CrossGated alone, on the same clips
    print(f"Cascade on {len(wavs)} clips ...", flush=True)
    c_time, c_pred, c_used = [], [], []
    for k, w in enumerate(wavs):
        t, pr, u = cascade_clip(w)
        c_time.append(t); c_pred.append(pr); c_used.append(u)
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(wavs)}", flush=True)
    print(f"CrossGated alone (both encoders) on the same {len(wavs)} clips ...", flush=True)
    f_time, f_pred = [], []
    for k, w in enumerate(wavs):
        t, pr = full_clip(w)
        f_time.append(t); f_pred.append(pr)
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(wavs)}", flush=True)

    # 5) results
    c_ms, f_ms = 1000 * np.array(c_time), 1000 * np.array(f_time)
    used = np.array(c_used)
    share = used.mean()
    acc_c = 100 * float((np.array(c_pred) == labels).mean())
    acc_f = 100 * float((np.array(f_pred) == labels).mean())
    est = T_PANNS + share * (T_BOTH - T_PANNS)
    print("\n" + "=" * 66)
    print(f"{args.dataset}, fold {args.fold}, {len(wavs)} clips, tau = {tau}, CPU {args.threads} threads")
    print("=" * 66)
    print(f"CrossGated alone : mean {f_ms.mean():7.0f} ms/clip   (median {np.median(f_ms):.0f})   accuracy {acc_f:.1f} %")
    print(f"Cascade (real)   : mean {c_ms.mean():7.0f} ms/clip   (median {np.median(c_ms):.0f})   accuracy {acc_c:.1f} %")
    print(f"AST calls        : {100 * share:.0f} % of the clips")
    if used.any() and (~used).any():
        print(f"  clips solved by PANNs alone : {c_ms[~used].mean():.0f} ms | clips that called AST : {c_ms[used].mean():.0f} ms")
    print(f"Speed-up (real)  : x{f_ms.mean() / c_ms.mean():.2f}")
    print(f"Estimate by the formula of the article, with the same AST share: {est:.0f} ms "
          f"(x{T_BOTH / est:.2f} with the times of Table 4)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame([{
        "dataset": args.dataset, "fold": args.fold, "n_clips": len(wavs), "tau": tau, "threads": args.threads,
        "crossgated_mean_ms": f_ms.mean(), "crossgated_median_ms": float(np.median(f_ms)),
        "cascade_mean_ms": c_ms.mean(), "cascade_median_ms": float(np.median(c_ms)),
        "ast_share": share, "speedup_real": f_ms.mean() / c_ms.mean(), "estimate_formula_ms": est,
        "acc_cascade": acc_c, "acc_crossgated": acc_f,
    }]).to_csv(out_dir / f"cascade_timing_{args.dataset}.csv", index=False, float_format="%.3f")
    print(f"\nSaved: {out_dir / ('cascade_timing_' + args.dataset + '.csv')}")


if __name__ == "__main__":
    main()
