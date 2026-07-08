"""Sequence-based cross-species transfer (no ortholog needed for the regulators).
Load the sequence-conditioned GRN-FM trained in Arabidopsis (φ + V). For tobacco, generate each
tobacco TF's regulatory row directly from its ESM-2 sequence embedding: Φ_tob = φ(ESM(tobacco TFs))
— NO ortholog for regulators. The target-side embedding v_g is taken via the target's Arabidopsis
ortholog (V row). W_tob = Φ_tob · Vᵀ_tob → top-k regulators per tobacco target → leave-study-out
ridge on tobacco's own expression. Compared to a phi-row-permuted null, random-TF floor, and the
within-species tobacco network; also reports the larger regulator pool the sequence model can use.
"""
import os, sys, argparse, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import KFold, GroupKFold
from scipy.stats import pearsonr
DATA = "/home/k821209/dokfoumo/data"


def ridge_oof(X, y, splits, alpha=1.0):
    pred = np.zeros(len(y)); I = alpha*np.eye(X.shape[1])
    for tr, te in splits:
        Xt = X[tr]; pred[te] = X[te] @ np.linalg.solve(Xt.T@Xt+I, Xt.T@y[tr])
    return pred


def load_map(p):
    d = {}; f = open(p); next(f)
    for ln in f: a, b = ln.rstrip().split("\t"); d[a] = b
    return d


def topk_within(path, keep, k):
    d = pd.read_csv(path, sep="\t"); d = d[d.target.isin(keep)].sort_values("score", ascending=False)
    return {t: list(s.TF.head(k)) for t, s in d.groupby("target", sort=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(DATA, "athal", "grn_fm_seq.pt"))
    ap.add_argument("--tdata", default=os.path.join(DATA, "ntab")); ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ntargets", type=int, default=1500); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.RandomState(a.seed)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    d = ck["d"]; V = ck["V"]                                          # (n_At_gene, d)
    at_genes = np.array([str(g) for g in ck["genes"]]); at_g2i = {g: i for i, g in enumerate(at_genes)}
    phi = nn.Sequential(nn.Linear(480, d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, d))
    phi.load_state_dict(ck["phi"]); phi.eval()

    # tobacco expression + studies
    z = np.load(os.path.join(a.tdata, "gmax_gene_tpm.npz"), allow_pickle=True)
    genes = np.array([str(g) for g in z["genes"]]); g2i = {g: i for i, g in enumerate(genes)}
    Xl = np.log1p(z["X"].astype(np.float32)).T; Xz = (Xl-Xl.mean(0))/(Xl.std(0)+1e-6)
    samples = np.array([str(s) for s in z["samples"]])
    meta = pd.read_csv(os.path.join(a.tdata, "gmax_sample_meta.csv")).set_index("sample")
    grp_all = meta.reindex(samples)["study"].values
    lab = np.array([isinstance(s, str) and s not in ("", "nan") for s in grp_all])
    Xz = Xz[lab]; grp = grp_all[lab]
    tf_all = [l.strip() for l in open(os.path.join(a.tdata, "tf_genes_in_matrix.txt")) if l.strip()]

    # tobacco TF ESM -> Phi_tob (NO ortholog)
    esm = np.load(os.path.join(DATA, "ntab_prot_esm.npz"), allow_pickle=True)
    e_idx = {str(g): k for k, g in enumerate(esm["genes"])}; E = esm["emb"].astype(np.float32)
    tf_seq = [t for t in tf_all if t in e_idx and t in g2i]           # tobacco TFs with an ESM
    with torch.no_grad():
        Phi = phi(torch.tensor(np.stack([E[e_idx[t]] for t in tf_seq]))).numpy()   # (n_tf_seq, d)
    nb2at = load_map(os.path.join(DATA, "ntab_to_athal_rbh.tsv"))     # target-side ortholog
    # regulator-pool comparison
    tf_rbh = set(t for t in tf_all if t in nb2at)                     # what the ortholog model could use as regulators
    print(f"tobacco TFs usable by SEQUENCE model: {len(tf_seq)} (ESM);  by ortholog model: "
          f"{len(tf_rbh & set(tf_all))} (RBH) — sequence covers {len(tf_seq)-len(tf_rbh & set(tf_seq))} more", flush=True)

    # evaluable targets: have an At ortholog (for v_g) and a within-FM edge
    cand = [g for g in genes if g in nb2at and nb2at[g] in at_g2i]
    within = topk_within(os.path.join(a.tdata, "edges_fm_invar.tsv"), set(cand), a.k)
    cand = [g for g in cand if g in within]
    eval_t = list(rng.choice(cand, min(a.ntargets, len(cand)), replace=False))
    print(f"evaluable tobacco targets: {len(cand)}; evaluating {len(eval_t)}", flush=True)
    tf_seq_arr = np.array(tf_seq)

    def regs(Phi_use):
        out = {}
        for g in eval_t:
            v = V[at_g2i[nb2at[g]]]                                   # (d,) target embedding via ortholog
            sc = np.abs(Phi_use @ v)                                  # |W_tob[:, g]|
            top = np.argpartition(-sc, min(a.k, len(sc)-1))[:a.k]
            out[g] = list(tf_seq_arr[top[np.argsort(-sc[top])]])
        return out
    R = {"within-FM": within, "seq-transfer": regs(Phi),
         "seq-null": regs(Phi[rng.permutation(len(Phi))]),
         "randTF": {g: list(rng.choice(tf_all, a.k, replace=False)) for g in eval_t}}
    order = ["within-FM", "seq-transfer", "seq-null", "randTF"]
    gkf = list(GroupKFold(5).split(Xz, groups=grp)); rkf = list(KFold(5, shuffle=True, random_state=a.seed).split(Xz))

    def ev(splits):
        res = {m: {} for m in order}
        for g in eval_t:
            y = Xz[:, g2i[g]]
            for m in order:
                cols = [g2i[t] for t in R[m].get(g, []) if t in g2i and t != g][:a.k]
                if not cols: continue
                r = pearsonr(ridge_oof(Xz[:, cols], y, splits), y)[0]; res[m][g] = 0.0 if np.isnan(r) else r
        return res
    sto = ev(gkf); rnd = ev(rkf); med = lambda x: float(np.median(list(x.values())))
    print("\n=== sequence-conditioned transfer -> tobacco (median r) ===", flush=True)
    print(f"{'method':14s} {'random-CV':>10s} {'study-out':>10s}", flush=True)
    for m in order: print(f"{m:14s} {med(rnd[m]):10.3f} {med(sto[m]):10.3f}", flush=True)
    print("(reference: RBH-ortholog transfer 0.750; within-species ceiling 0.842)", flush=True)

    def boot(A, B, nb=2000):
        c = [t for t in sto[A] if t in sto[B]]; dd = np.array([sto[A][t]-sto[B][t] for t in c])
        br = np.array([np.median(dd[rng.randint(0, len(dd), len(dd))]) for _ in range(nb)])
        lo, hi = np.percentile(br, [2.5, 97.5]); return float(np.median(dd)), lo, hi, 2*min((br<=0).mean(), (br>=0).mean())
    for A, B in [("seq-transfer", "seq-null"), ("within-FM", "seq-transfer")]:
        dm, lo, hi, p = boot(A, B); print(f"  {A} - {B}: Δ {dm:+.3f} CI [{lo:+.3f},{hi:+.3f}] p={p:.4f}", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
