"""Cross-species GRN transfer, evaluated on tobacco's OWN held-out-study expression.
Take a SOURCE species' trained SoyGRN-FM weight tensor W (e.g. soybean grn_fm_W.npz), map it onto
tobacco gene pairs through a reciprocal-best-hit ortholog map, and read out, for each tobacco target,
its top-k transferred regulators = tobacco TFs whose soybean ortholog has the largest |W| to the
target's soybean ortholog. Then score those regulators by leave-study-out ridge on TOBACCO expression
(identical metric to grn_lso_eval). Compare:
  transfer     : real ortholog map
  transfer-null: ortholog assignment permuted (same W + degree, random correspondence)
  within-FM    : tobacco's own SoyGRN-FM-inv edges (upper bound)
  randTF       : random tobacco TFs (floor)
All methods evaluated on the SAME tobacco targets (those with a soybean ortholog) for fairness.
"""
import os, sys, argparse, numpy as np, pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from scipy.stats import pearsonr
DATA = "/home/k821209/dokfoumo/data"


def ridge_oof(X, y, splits, alpha):
    pred = np.zeros(len(y)); I = alpha * np.eye(X.shape[1])
    for tr, te in splits:
        Xt = X[tr]; beta = np.linalg.solve(Xt.T @ Xt + I, Xt.T @ y[tr]); pred[te] = X[te] @ beta
    return pred


def load_map(path):                       # ntab -> source (gene->gene), skip header
    d = {}; f = open(path); next(f)
    for ln in f:
        a, b = ln.rstrip("\n").split("\t"); d[a] = b
    return d


def topk_within(path, keep, k):
    d = pd.read_csv(path, sep="\t"); d = d[d.target.isin(keep)].sort_values("score", ascending=False)
    return {t: list(s.TF.head(k)) for t, s in d.groupby("target", sort=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdata", default=os.path.join(DATA, "ntab"))          # tobacco symlink dir
    ap.add_argument("--srcW", default=os.path.join(DATA, "grn_fm_W.npz"))   # soybean W
    ap.add_argument("--omap", default=os.path.join(DATA, "ntab_to_gmax_rbh.tsv"))
    ap.add_argument("--within", default=os.path.join(DATA, "ntab", "edges_fm_invar.tsv"))
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--ntargets", type=int, default=1500)
    ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.RandomState(a.seed)

    z = np.load(os.path.join(a.tdata, "gmax_gene_tpm.npz"), allow_pickle=True)   # tobacco (symlink)
    genes = np.array([str(g) for g in z["genes"]]); g2i = {g: i for i, g in enumerate(genes)}
    Xl = np.log1p(z["X"].astype(np.float32)).T
    samples = np.array([str(s) for s in z["samples"]])
    meta = pd.read_csv(os.path.join(a.tdata, "gmax_sample_meta.csv")).set_index("sample")
    grp_all = meta.reindex(samples)["study"].values
    lab = np.array([isinstance(s, str) and s not in ("", "nan") for s in grp_all])
    Xs = Xl[lab]; grp = grp_all[lab]; Xz = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-6)
    tf_all = [l.strip() for l in open(os.path.join(a.tdata, "tf_genes_in_matrix.txt")) if l.strip()]
    print(f"tobacco labeled {Xz.shape[0]} samples, {len(set(grp))} studies; TF {len(tf_all)}", flush=True)

    W = np.load(a.srcW, allow_pickle=True); Wm = np.abs(W["W"]); sg = np.array([str(x) for x in W["genes"]])
    sg2i = {g: i for i, g in enumerate(sg)}; tf_row_gene = sg[W["tf_idx"]]
    srcTFrow = {g: r for r, g in enumerate(tf_row_gene)}                     # soybean TF gene -> W row
    nb2s = load_map(a.omap)                                                  # tobacco -> soybean

    # tobacco TFs whose soybean ortholog is a soybean-TF row in W
    tfa = [(t, srcTFrow[nb2s[t]]) for t in tf_all if t in nb2s and nb2s[t] in srcTFrow]
    tnames = np.array([t for t, _ in tfa]); trows_real = np.array([r for _, r in tfa])
    print(f"tobacco TFs with a soybean-TF ortholog: {len(tnames)}", flush=True)

    # evaluable tobacco targets = have a soybean ortholog present as a W column AND in matrix
    cand = [g for g in genes if g in nb2s and nb2s[g] in sg2i]
    within = topk_within(a.within, set(cand), a.k) if os.path.exists(a.within) else {}
    if within: cand = [g for g in cand if g in within]                       # common set with within-FM
    eval_targets = list(rng.choice(cand, min(a.ntargets, len(cand)), replace=False))
    print(f"evaluable tobacco targets (have soybean ortholog){' & within-FM edge' if within else ''}: "
          f"{len(cand)}; evaluating {len(eval_targets)}", flush=True)

    def build_reg(trows):                    # targets always mapped by REAL orthology; trows may be permuted
        reg = {}
        for g in eval_targets:
            sc = Wm[trows, sg2i[nb2s[g]]]
            top = np.argpartition(-sc, min(a.k, len(sc) - 1))[:a.k]
            reg[g] = list(tnames[top[np.argsort(-sc[top])]])
        return reg

    reg_tr = build_reg(trows_real)
    reg_null = build_reg(rng.permutation(trows_real))   # null: tobacco TFs inherit random soybean-TF rows

    METHODS = ["within-FM", "transfer", "transfer-null", "randTF"]
    rkf = KFold(5, shuffle=True, random_state=a.seed); gkf = GroupKFold(5)
    def eval_pt(splits):                     # per-target r: {method: {target: r}}
        res = {m: {} for m in METHODS}
        for tgt in eval_targets:
            y = Xz[:, g2i[tgt]]
            sets = {"transfer": reg_tr.get(tgt, []), "transfer-null": reg_null.get(tgt, []),
                    "within-FM": within.get(tgt, []),
                    "randTF": list(rng.choice(tf_all, a.k, replace=False))}
            for m, regs in sets.items():
                cols = [g2i[t] for t in regs if t in g2i and t != tgt][:a.k]
                if not cols: continue
                r = pearsonr(ridge_oof(Xz[:, cols], y, splits, a.alpha), y)[0]
                res[m][tgt] = 0.0 if np.isnan(r) else r
        return res

    rnd = eval_pt(list(rkf.split(Xz))); sto = eval_pt(list(gkf.split(Xz, groups=grp)))
    med = lambda d: float(np.median(list(d.values()))) if d else float("nan")
    print("\n=== cross-species transfer -> tobacco held-out prediction (median Pearson r) ===", flush=True)
    print(f"{'method':14s} {'random-CV':>10s} {'study-out':>10s} {'n':>7s}", flush=True)
    for m in METHODS:
        print(f"{m:14s} {med(rnd[m]):10.3f} {med(sto[m]):10.3f} {len(sto[m]):7d}", flush=True)

    def paired_boot(A, B, nb=2000):          # study-out median Δ(A-B) over common targets
        dA, dB = sto[A], sto[B]; common = [t for t in dA if t in dB]
        a_ = np.array([dA[t] for t in common]); b_ = np.array([dB[t] for t in common])
        d = a_ - b_; n = len(d); br = np.empty(nb)
        for i in range(nb):
            idx = rng.randint(0, n, n); br[i] = np.median(d[idx])
        lo, hi = np.percentile(br, [2.5, 97.5]); p = 2 * min((br <= 0).mean(), (br >= 0).mean())
        return float(np.median(d)), lo, hi, p, n
    print("\n=== paired per-target bootstrap (study-out, B=2000) ===", flush=True)
    for A, B in [("transfer", "transfer-null"), ("transfer", "randTF"), ("within-FM", "transfer")]:
        dm, lo, hi, p, n = paired_boot(A, B)
        print(f"  {A} - {B}: Δmedian {dm:+.3f}  95% CI [{lo:+.3f},{hi:+.3f}]  p={p:.4f}  (n={n})", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
