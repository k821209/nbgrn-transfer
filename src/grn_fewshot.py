"""Few-shot / data-efficiency curve for within-species tobacco GRN inference.
Train the SoyGRN-FM on samples from N randomly chosen studies (N = 3,6,12,25,50,100,all), extract
top-k regulators, and score them by leave-study-out ridge on ALL labeled tobacco samples (identical
metric to grn_lso_eval). The curve of study-out r vs N shows how much tobacco data within-species
inference needs to reach the ZERO-SHOT cross-species transfer level (At->tobacco 0.750, soybean 0.722)
— i.e. "one Arabidopsis-trained model is worth ~N tobacco studies of data."
"""
import os, sys, time, argparse, numpy as np, pandas as pd
import torch, torch.nn as nn
from sklearn.model_selection import KFold, GroupKFold
from scipy.stats import pearsonr
DATA = "/home/k821209/dokfoumo/data"


class FM(nn.Module):
    def __init__(s, n_tf, n_genes):
        super().__init__()
        s.W = nn.Parameter(torch.zeros(n_tf, n_genes)); nn.init.normal_(s.W, std=1e-3)
        s.mask_tok = nn.Parameter(torch.zeros(n_tf))
        s.psi = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, 1))
        s.scale = nn.Parameter(torch.ones(n_genes)); s.bias = nn.Parameter(torch.zeros(n_genes))

    def forward(s, A):
        B, T = A.shape
        a = s.psi(A.reshape(-1, 1)).reshape(B, T)
        return (a @ s.W) * s.scale + s.bias


def train_fm(Xtr, tf_idx, epochs, bs, lr, l1, mask, dev, seed):
    n_s, n_g = Xtr.shape; n_tf = len(tf_idx)
    net = FM(n_tf, n_g).to(dev)
    opt = torch.optim.AdamW([p for n, p in net.named_parameters() if n != "W"], lr=lr, weight_decay=1e-4)
    optW = torch.optim.Adam([net.W], lr=lr)
    tfi = torch.tensor(tf_idx, device=dev); gen = torch.Generator(device=dev).manual_seed(seed)
    X = torch.tensor(Xtr, device=dev)
    for ep in range(epochs):
        order = torch.randperm(n_s, device=dev, generator=gen)
        for i in range(0, n_s, bs):
            xb = X[order[i:i+bs]]; A = xb[:, tfi].clone()
            m = (torch.rand(xb.shape, device=dev, generator=gen) < mask)
            A = torch.where(m[:, tfi], net.mask_tok.expand_as(A), A)
            loss = (((net(A) - xb) ** 2) * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); optW.zero_grad(); loss.backward(); opt.step(); optW.step()
            with torch.no_grad(): net.W.copy_(torch.sign(net.W) * torch.clamp(net.W.abs() - l1*lr, min=0.0))
    with torch.no_grad():
        Wt = net.W.detach()
        a_std = net.psi(X[:, tfi].reshape(-1, 1)).reshape(n_s, n_tf).std(0)
        sc = (Wt.abs() * a_std[:, None])                  # T x G
        for k, t in enumerate(tf_idx): sc[k, t] = 0.0     # no self-edge
    return sc.cpu().numpy()


def ridge_oof(X, y, splits, alpha=1.0):
    pred = np.zeros(len(y)); I = alpha * np.eye(X.shape[1])
    for tr, te in splits:
        Xt = X[tr]; pred[te] = X[te] @ np.linalg.solve(Xt.T@Xt + I, Xt.T@y[tr])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(DATA, "ntab")); ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ntargets", type=int, default=800); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; rng = np.random.RandomState(a.seed)
    z = np.load(os.path.join(a.data, "gmax_gene_tpm.npz"), allow_pickle=True)
    genes = np.array([str(g) for g in z["genes"]]); g2i = {g: i for i, g in enumerate(genes)}
    Xl = np.log1p(z["X"].astype(np.float32)).T
    Xz = (Xl - Xl.mean(0)) / (Xl.std(0) + 1e-6)
    samples = np.array([str(s) for s in z["samples"]])
    meta = pd.read_csv(os.path.join(a.data, "gmax_sample_meta.csv")).set_index("sample")
    studies = meta.reindex(samples)["study"].values
    lab = np.array([isinstance(s, str) and s not in ("", "nan") for s in studies])
    Xz = Xz[lab]; grp = studies[lab]; genes_studies = np.array(sorted(set(grp)))
    tf = set(l.strip() for l in open(os.path.join(a.data, "tf_genes_in_matrix.txt")) if l.strip())
    tf_idx = np.array([i for i, g in enumerate(genes) if g in tf]); tf_g = genes[tf_idx]
    print(f"labeled {Xz.shape[0]} samples, {len(genes_studies)} studies, TF {len(tf_idx)}, dev {dev}", flush=True)

    # fixed eval target set + splits (shared across all N for comparability)
    sel = list(rng.choice([g for g in genes if g in g2i], a.ntargets, replace=False))
    gkf = list(GroupKFold(5).split(Xz, groups=grp))
    Ns = [3, 6, 12, 25, 50, 100, len(genes_studies)]
    print(f"\n{'N_studies':>9} {'n_train':>8} {'study-out_r':>12}", flush=True)
    for N in Ns:
        st = rng.choice(genes_studies, min(N, len(genes_studies)), replace=False)
        mask = np.isin(grp, st); Xtr = Xz[mask]
        sc = train_fm(Xtr, tf_idx, a.epochs, 512, 3e-3, 1e-4, 0.25, dev, a.seed)
        # top-k regulators per target
        rs = []
        for tgt in sel:
            j = g2i[tgt]; col = sc[:, j]
            top = np.argpartition(-col, min(a.k, len(col)-1))[:a.k]
            cols = [tf_idx[i] for i in top if col[i] > 0 and tf_idx[i] != j][:a.k]
            if not cols: continue
            y = Xz[:, j]; r = pearsonr(ridge_oof(Xz[:, cols], y, gkf), y)[0]
            rs.append(0.0 if np.isnan(r) else r)
        print(f"{N:9d} {int(mask.sum()):8d} {np.median(rs):12.3f}", flush=True)
    print("\nrefs: At->tobacco transfer 0.750 | soybean->tobacco 0.722 | within-FM(all) 0.797", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
