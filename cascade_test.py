# Copyright (c) 2026 Hiba Arbel. Released under the MIT License (see the LICENSE file).
"""
Cascade test, step 1: save the confidence of PANNs and the prediction of CrossGated for every clip.

For every seed and fold, it trains two heads on the frozen embeddings, with exactly the same
training code as crossgated.py:
  - "panns_only": the cheap model (PANNs embedding only);
  - "crossgated": the full model (PANNs + AST).
For every clip of the test fold, it writes one row:
  seed, fold, index, y_true, panns_pred, panns_conf (highest softmax probability), cg_pred.
The cascade itself (threshold on panns_conf) is evaluated afterwards by analyse_cascade.py.

The result file is written after every fold, so the run can be stopped and resumed.

Usage:
  python cascade_test.py esc50 --seeds 0
  python cascade_test.py urban --seeds 0
"""
import gc
import os
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

import crossgated as cg


@torch.no_grad()
def predict_proba(model, Xp, Xs, device):
    """Softmax probabilities of the model for the test clips."""
    model.eval()
    Xp_t = torch.as_tensor(Xp, dtype=torch.float32, device=device)
    Xs_t = torch.as_tensor(Xs, dtype=torch.float32, device=device)
    out = []
    for start in range(0, len(Xp_t), 512):
        logits, _, _ = model(Xp_t[start:start + 512], Xs_t[start:start + 512])
        out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["esc50", "urban"])
    parser.add_argument("--features", default=None, help="Features folder (default: features_v2/<dataset>)")
    parser.add_argument("--ast-file", default="ast.npy")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=cg.Config.EPOCHS)
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    cg.Config.EPOCHS = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features_dir = args.features or os.path.join("features_v2", args.dataset)
    p, s, y, folds = cg.load_features(features_dir, args.ast_file)
    n_cls = len(np.unique(y))
    fold_ids = sorted(np.unique(folds))

    out_path = Path(args.out) / f"{args.dataset}_cascade_raw.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        old = pd.read_csv(out_path)
        done = {(int(r.seed), int(r.fold)) for r in old[["seed", "fold"]].drop_duplicates().itertuples()}
        print(f"Resuming: {len(done)} (seed, fold) already done in {out_path}")

    for seed in args.seeds:
        for fold in fold_ids:
            if (seed, fold) in done:
                continue
            t0 = time.time()
            tr, te = folds != fold, folds == fold
            # z-score estimated on the training folds only, as in crossgated.py
            sc_p, sc_s = StandardScaler().fit(p[tr]), StandardScaler().fit(s[tr])
            Pt, Pe = sc_p.transform(p[tr]).astype(np.float32), sc_p.transform(p[te]).astype(np.float32)
            St, Se = sc_s.transform(s[tr]).astype(np.float32), sc_s.transform(s[te]).astype(np.float32)

            m_p = cg.train_net("panns_only", Pt, St, y[tr], n_cls, seed, device)
            prob_p = predict_proba(m_p, Pe, Se, device)
            del m_p
            m_c = cg.train_net("crossgated", Pt, St, y[tr], n_cls, seed, device)
            prob_c = predict_proba(m_c, Pe, Se, device)
            del m_c
            gc.collect()

            df = pd.DataFrame({
                "seed": seed, "fold": fold, "index": np.flatnonzero(te), "y_true": y[te],
                "panns_pred": prob_p.argmax(1), "panns_conf": prob_p.max(1),
                "cg_pred": prob_c.argmax(1)})
            df.to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
            acc_p = (df.panns_pred == df.y_true).mean() * 100
            acc_c = (df.cg_pred == df.y_true).mean() * 100
            print(f"seed {seed} | fold {fold:>2} | PANNs {acc_p:5.1f} % | CrossGated {acc_c:5.1f} % "
                  f"| {time.time() - t0:.0f} s", flush=True)

    print(f"Done. Results in {out_path}")


if __name__ == "__main__":
    main()
