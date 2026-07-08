"""Combined cross-species GRN transfer: soybean + Arabidopsis -> tobacco.
Per tobacco target, transfer scores from EACH source (|W_src[TF-ortholog-row, target-ortholog-col]|)
are z-normalised over the candidate tobacco TFs, then averaged across the sources where an ortholog
exists; top-k by the combined score. Compared on tobacco targets having an ortholog in BOTH sources
(so soybean-only / At-only / combined are all defined), scored by leave-study-out ridge on tobacco's
own expression, with paired per-target bootstrap. Tests whether fusing two source species beats the
best single source.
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


def load_map(p):
    d = {}; f = open(p); next(f)
    for ln in f:
        a, b = ln.rstrip("\n").split("\t"); d[a] = b
    return d


def topk_within(path, keep, k):
    d = pd.read_csv(path, sep="\t"); d = d[d.target.isin(keep)].sort_values("score", ascending=False)
    return {t: list(s.TF.head(k)) for t, s in d.groupby("target", sort=False)}


def src_index(Wpath, omap_path, tf_all):
    """Return (Wm, sg2i, nb2s, tf_names, tf_rows) for one source species."""
    W = np.load(Wpath, allow_pickle=True); Wm = np.abs(W["W"])
    sg = np.array([str(x) for x in W["genes"]]); sg2i = {g: i for i, g in enumerate(sg)}
    srcTFrow = {g: r for r, g in enumerate(sg[W["tf_idx"]])}
    nb2s = load_map(omap_path)
    tfa = [(t, srcTFrow[nb2s[t]]) for t in tf_all if t in nb2s and nb2s[t] in srcTFrow]
    return Wm, sg2i, nb2s, np.array([t for t, _ in tfa]), np.array([r for _, r in tfa])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdata", default=os.path.join(DATA, "ntab"))
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--ntargets", type=int, default=1500)
    ap.add_argument("--alpha", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.RandomState(a.seed)

    z = np.load(os.path.join(a.tdata, "gmax_gene_tpm.npz"), allow_pickle=True)
    genes = np.array([str(g) for g in z["genes"]]); g2i = {g: i for i, g in enumerate(genes)}
    Xl = np.log1p(z["X"].astype(np.float32)).T
    samples = np.array([str(s) for s in z["samples"]])
    meta = pd.read_csv(os.path.join(a.tdata, "gmax_sample_meta.csv")).set_index("sample")
    grp_all = meta.reindex(samples)["study"].values
    lab = np.array([isinstance(s, str) and s not in ("", "nan") for s in grp_all])
    Xz = ((Xl - Xl.mean(0)) / (Xl.std(0) + 1e-6))[lab]; grp = grp_all[lab]
    tf_all = [l.strip() for l in open(os.path.join(a.tdata, "tf_genes_in_matrix.txt")) if l.strip()]
    print(f"tobacco labeled {Xz.shape[0]} samples, {len(set(grp))} studies", flush=True)

    S = {"gmax": src_index(os.path.join(DATA, "grn_fm_W.npz"), os.path.join(DATA, "ntab_to_gmax_rbh.tsv"), tf_all),
         "athal": src_index(os.path.join(DATA, "athal", "grn_fm_W.npz"), os.path.join(DATA, "ntab_to_athal_rbh.tsv"), tf_all)}

    # targets with an ortholog column in BOTH sources & a within-FM edge
    def has(src, g):
        Wm, sg2i, nb2s, _, _ = S[src]; return g in nb2s and nb2s[g] in sg2i
    cand = [g for g in genes if has("gmax", g) and has("athal", g)]
    within = topk_within(os.path.join(a.tdata, "edges_fm_invar.tsv"), set(cand), a.k)
    cand = [g for g in cand if g in within]
    eval_t = list(rng.choice(cand, min(a.ntargets, len(cand)), replace=False))
    print(f"targets with BOTH orthologs & within-FM edge: {len(cand)}; evaluating {len(eval_t)}", flush=True)

    def zscore(v): s = v.std(); return (v - v.mean()) / s if s > 1e-9 else v - v.mean()

    def regs(mode):                          # mode in {gmax, athal, combined}
        out = {}
        for g in eval_t:
            per = {}                         # tobacco TF name -> list of z-scores across used sources
            srcs = ["gmax", "athal"] if mode == "combined" else [mode]
            for src in srcs:
                Wm, sg2i, nb2s, tn, tr = S[src]
                col = sg2i[nb2s[g]]; sc = zscore(Wm[tr, col])
                for name, s in zip(tn, sc): per.setdefault(name, []).append(s)
            names = np.array(list(per)); comb = np.array([np.mean(per[n]) for n in names])
            top = np.argpartition(-comb, min(a.k, len(comb) - 1))[:a.k]
            out[g] = list(names[top[np.argsort(-comb[top])]])
        return out

    R = {"within-FM": within, "combined": regs("combined"), "gmax": regs("gmax"), "athal": regs("athal"),
         "randTF": {g: list(rng.choice(tf_all, a.k, replace=False)) for g in eval_t}}
    order = ["within-FM", "combined", "athal", "gmax", "randTF"]
    gkf = GroupKFold(5); rkf = KFold(5, shuffle=True, random_state=a.seed)

    def eval_pt(splits):
        res = {m: {} for m in order}
        for g in eval_t:
            y = Xz[:, g2i[g]]
            for m in order:
                cols = [g2i[t] for t in R[m].get(g, []) if t in g2i and t != g][:a.k]
                if not cols: continue
                r = pearsonr(ridge_oof(Xz[:, cols], y, splits, a.alpha), y)[0]
                res[m][g] = 0.0 if np.isnan(r) else r
        return res
    sto = eval_pt(list(gkf.split(Xz, groups=grp))); rnd = eval_pt(list(rkf.split(Xz)))
    med = lambda d: float(np.median(list(d.values())))
    print("\n=== combined vs single-source transfer -> tobacco (median r) ===", flush=True)
    print(f"{'method':12s} {'random-CV':>10s} {'study-out':>10s}", flush=True)
    for m in order: print(f"{m:12s} {med(rnd[m]):10.3f} {med(sto[m]):10.3f}", flush=True)

    def boot(A, B, nb=2000):
        c = [t for t in sto[A] if t in sto[B]]; d = np.array([sto[A][t] - sto[B][t] for t in c])
        br = np.array([np.median(d[rng.randint(0, len(d), len(d))]) for _ in range(nb)])
        lo, hi = np.percentile(br, [2.5, 97.5]); return float(np.median(d)), lo, hi, 2*min((br<=0).mean(),(br>=0).mean())
    print("\n=== paired bootstrap (study-out, B=2000) ===", flush=True)
    for A, B in [("combined", "athal"), ("combined", "gmax"), ("within-FM", "combined")]:
        dm, lo, hi, p = boot(A, B); print(f"  {A} - {B}: Δ {dm:+.3f}  CI [{lo:+.3f},{hi:+.3f}]  p={p:.4f}", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
