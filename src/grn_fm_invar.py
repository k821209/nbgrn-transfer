"""Step A (no retrain): environment-invariance re-ranking of the already-trained FM W.
The leave-study-out metric rewards regulators whose slope on the target is STABLE across studies
(causal) vs confounded co-expression (study-specific). For each target, take its top-N candidate
regulators by |W|, score each by the across-study coefficient-of-variation of the within-study
slope, and re-rank: score = |W| / (1 + gamma*CV). Write edges_fm_invar.tsv (top-k/target).
Tests whether invariance-aware re-ranking alone lifts study-out prediction toward/above GRNBoost2.
"""
import os, sys, argparse
import numpy as np

DATA = "/home/k821209/dokfoumo/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA); ap.add_argument("--out", default=DATA)
    ap.add_argument("--cand", type=int, default=30); ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--nstudy", type=int, default=60)
    ap.add_argument("--minn", type=int, default=20)
    ap.add_argument("--wfile", default="grn_fm_W.npz"); ap.add_argument("--outname", default="edges_fm_invar.tsv")
    a = ap.parse_args()
    z = np.load(os.path.join(a.data, "gmax_gene_tpm.npz"), allow_pickle=True)
    genes = np.array([str(g) for g in z["genes"]]); g2i = {g: i for i, g in enumerate(genes)}
    Xl = np.log1p(z["X"].astype(np.float32)).T                      # samples x genes
    samples = np.array([str(s) for s in z["samples"]])
    import pandas as pd
    meta = pd.read_csv(os.path.join(a.data, "gmax_sample_meta.csv")).set_index("sample")
    studies = meta.reindex(samples)["study"].values
    lab = np.array([isinstance(s, str) and s not in ("", "nan") for s in studies])
    Xz = ((Xl - Xl.mean(0)) / (Xl.std(0) + 1e-6))[lab]              # labeled, gene-z
    grp = studies[lab]
    # keep the largest studies (>= minn samples), up to nstudy
    vc = pd.Series(grp).value_counts()
    keep_st = [s for s in vc.index if vc[s] >= a.minn][:a.nstudy]
    idx_by_study = [np.where(grp == s)[0] for s in keep_st]
    print(f"labeled {Xz.shape[0]} samples; using {len(keep_st)} studies (n>= {a.minn})", flush=True)

    # within-study standardize (so dot = within-study correlation/slope)
    Xc = np.zeros_like(Xz)
    for idx in idx_by_study:
        sub = Xz[idx]; Xc[idx] = (sub - sub.mean(0)) / (sub.std(0) + 1e-6)

    Wd = np.load(os.path.join(a.data, a.wfile), allow_pickle=True)
    W = Wd["W"]; tf_idx = Wd["tf_idx"]                              # T x G, regulator gene indices
    tf_g = genes[tf_idx]
    aW = np.abs(W)
    sign = np.sign(W)

    out = open(os.path.join(a.out, a.outname), "w"); out.write("TF\ttarget\tscore\tsign\n")
    nedge = 0
    for gj in range(len(genes)):
        col = aW[:, gj].copy()
        # candidate regulators by |W|, exclude self
        selfk = np.where(tf_idx == gj)[0]
        if len(selfk): col[selfk[0]] = 0
        cand = np.argpartition(-col, min(a.cand, len(col) - 1))[:a.cand]
        cand = cand[col[cand] > 0]
        if len(cand) == 0:
            continue
        yj = Xc[:, gj]
        cand_cols = tf_idx[cand]                                    # gene indices of candidate TFs
        # per-study within-study slope (= corr since standardized) for each candidate
        slopes = np.empty((len(keep_st), len(cand)), np.float32)
        for si, idx in enumerate(idx_by_study):
            slopes[si] = Xc[idx][:, cand_cols].T @ yj[idx] / len(idx)
        mu = slopes.mean(0); sdv = slopes.std(0)
        cv = sdv / (np.abs(mu) + 1e-3)                              # across-study coefficient of variation
        newscore = col[cand] / (1.0 + a.gamma * cv)
        order = np.argsort(-newscore)[:a.topk]
        for r in order:
            c = cand[r]
            out.write(f"{tf_g[c]}\t{genes[gj]}\t{newscore[r]:.6g}\t{int(sign[c,gj])}\n"); nedge += 1
        if (gj + 1) % 10000 == 0:
            print(f"  {gj+1}/{len(genes)} targets", flush=True)
    out.close()
    print(f"wrote {a.outname} ({nedge} edges)", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
