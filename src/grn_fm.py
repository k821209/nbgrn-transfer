"""SoyGRN-FM (#29) — masked-expression model whose ONLY regulator->target path is an explicit
sparse signed directed weight tensor W (TF x target). Minimizing masked-gene imputation loss
under an L1 prior on W IS structure learning; the trained W (not attention) is the network.

This is the incremental MVP from the architecture spec (step 2-4): single-hop structural core
h = psi(A_TF) @ W  ->  per-gene affine/decoder, masked-expression loss, L1 + proximal sparsity.
Designed to extend to ZINB head, gene embeddings (ESM-2), and the 2-hop fallback.

Trains all 48k targets in one batched GPU forward (the point: trees are per-gene and don't
GPU-scale; this does). Run on b200 when a GPU is free.
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn

DATA = "/home/k821209/dokfoumo/data"


def load(data_dir):
    z = np.load(os.path.join(data_dir, "gmax_gene_tpm.npz"), allow_pickle=True)
    X = z["X"].astype(np.float32)                          # genes x samples (TPM)
    genes = np.array([str(g) for g in z["genes"]])
    tf = set(l.strip() for l in open(os.path.join(data_dir, "tf_genes_in_matrix.txt")) if l.strip())
    tf_idx = np.array([i for i, g in enumerate(genes) if g in tf])
    Xl = np.log1p(X).T.astype(np.float32)                  # samples x genes
    mu = Xl.mean(0, keepdims=True); sd = Xl.std(0, keepdims=True) + 1e-6
    Xz = (Xl - mu) / sd                                    # per-gene z (train stats applied globally; refit per-split in eval)
    return Xz, genes, tf_idx


class SoyGRNFM(nn.Module):
    """A (samples x T regulator activities) -> psi -> @ W (T x G) -> per-gene affine -> x̂ (samples x G)."""
    def __init__(self, n_tf, n_genes, d_r=64):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(n_tf, n_genes))          # the GRN: signed, sparse
        nn.init.normal_(self.W, std=1e-3)
        self.mask_tok = nn.Parameter(torch.zeros(n_tf))            # learned value for masked TFs
        # nonlinear TF dose-response psi: shared across TFs, applied per (sample,tf) scalar -> scalar
        self.psi = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, 1))
        self.scale = nn.Parameter(torch.ones(n_genes))
        self.bias = nn.Parameter(torch.zeros(n_genes))

    def forward(self, A):                                          # A: B x T (regulator z-expression)
        B, T = A.shape
        a = self.psi(A.reshape(-1, 1)).reshape(B, T)               # nonlinear dose-response
        h = a @ self.W                                            # B x G  (the only reg->target path)
        return h * self.scale + self.bias


def soft_threshold(W, lam_lr):
    with torch.no_grad():
        W.copy_(torch.sign(W) * torch.clamp(W.abs() - lam_lr, min=0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA); ap.add_argument("--out", default=DATA)
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--l1", type=float, default=1e-4)
    ap.add_argument("--mask", type=float, default=0.25); ap.add_argument("--d_r", type=int, default=64)
    ap.add_argument("--val_frac", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=30, help="regulators kept per target gene")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xz, genes, tf_idx = load(a.data)
    n_samp, n_genes = Xz.shape; n_tf = len(tf_idx)
    print(f"samples={n_samp} genes={n_genes} TF={n_tf} dev={dev}", flush=True)
    tf_mask_gene = np.zeros(n_genes, bool); tf_mask_gene[tf_idx] = True
    g2col = -np.ones(n_genes, np.int64); g2col[tf_idx] = np.arange(n_tf)   # gene-idx -> regulator column

    rng = np.random.RandomState(a.seed); perm = rng.permutation(n_samp)
    cut = int((1 - a.val_frac) * n_samp); tr, va = perm[:cut], perm[cut:]
    Xt = torch.tensor(Xz[tr], device=dev); Xv = torch.tensor(Xz[va], device=dev)
    tf_idx_t = torch.tensor(tf_idx, device=dev)

    net = SoyGRNFM(n_tf, n_genes, a.d_r).to(dev)
    opt = torch.optim.AdamW([p for n, p in net.named_parameters() if n != "W"], lr=a.lr, weight_decay=1e-4)
    optW = torch.optim.Adam([net.W], lr=a.lr)                      # W gets L1 via proximal, no wd
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    def run_epoch(Xs, train):
        net.train(train); tot = 0.0; nb = 0
        order = torch.randperm(Xs.shape[0], device=dev, generator=gen) if train else torch.arange(Xs.shape[0], device=dev)
        for i in range(0, len(order), a.bs):
            idx = order[i:i+a.bs]; xb = Xs[idx]                    # B x G
            A = xb[:, tf_idx_t].clone()                            # B x T regulator activities
            # mask a fraction of genes (loss target); for masked TF genes, hide their activity
            m = (torch.rand(xb.shape, device=dev, generator=gen) < a.mask)
            masked_tf = m[:, tf_idx_t]
            A = torch.where(masked_tf, net.mask_tok.expand_as(A), A)
            pred = net(A)
            loss = (((pred - xb) ** 2) * m).sum() / m.sum().clamp(min=1)
            if train:
                opt.zero_grad(); optW.zero_grad(); loss.backward(); opt.step(); optW.step()
                soft_threshold(net.W, a.l1 * a.lr)                 # proximal L1
            tot += loss.item(); nb += 1
        return tot / nb

    t0 = time.time()
    for ep in range(a.epochs):
        tl = run_epoch(Xt, True)
        if ep % 5 == 0 or ep == a.epochs - 1:
            with torch.no_grad():
                vl = run_epoch(Xv, False)
                nzedges = int((net.W.abs() > 1e-6).sum())
            print(f"ep {ep:3d} train {tl:.4f} val {vl:.4f}  nz-edges {nzedges}  {time.time()-t0:.0f}s", flush=True)

    # edge extraction: score = |W| * std of TF activity over training samples
    with torch.no_grad():
        Wt = net.W.detach()
        a_std = net.psi(Xt[:, tf_idx_t].reshape(-1, 1)).reshape(Xt.shape[0], n_tf).std(0)  # T
        score = (Wt.abs() * a_std[:, None]).cpu().numpy()
        sign = torch.sign(Wt).cpu().numpy()
    np.savez(os.path.join(a.out, "grn_fm_W.npz"), W=Wt.cpu().numpy(), tf_idx=tf_idx, genes=genes)
    # network = top-k regulators per TARGET column (the dense W is internal; this is the readout)
    tf_g = genes[tf_idx]
    sc = Wt.abs() * a_std[:, None]                                 # T x G  (on GPU)
    # forbid self-edge (a TF predicting itself) by zeroing those entries
    col_of_tf = {int(t): k for k, t in enumerate(tf_idx)}
    self_t = torch.tensor([col_of_tf[int(t)] for t in tf_idx], device=sc.device)
    sc[self_t, tf_idx_t] = 0.0
    k = min(a.topk, sc.shape[0])
    vals, idx = torch.topk(sc, k, dim=0)                          # k x G : top TFs per target
    vals = vals.cpu().numpy(); idx = idx.cpu().numpy(); signn = torch.sign(Wt).cpu().numpy()
    n_edge = 0
    with open(os.path.join(a.out, "edges_fm.tsv"), "w") as f:
        f.write("TF\ttarget\tscore\tsign\n")
        for j in range(sc.shape[1]):
            for r in range(k):
                if vals[r, j] <= 0:
                    continue
                i = idx[r, j]
                f.write(f"{tf_g[i]}\t{genes[j]}\t{vals[r,j]:.6g}\t{int(signn[i,j])}\n"); n_edge += 1
    print(f"wrote edges_fm.tsv (top-{k}/target = {n_edge} edges) + grn_fm_W.npz", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
