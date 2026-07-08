"""Sequence-conditioned GRN-FM. Instead of a free weight tensor W (TF x target), the TF side of W is
GENERATED from the TF's protein sequence: W = Φ Vᵀ, where Φ = φ(ESM(TF)) (n_tf x d) is a small MLP of
the frozen ESM-2 embedding of each TF, and V (n_gene x d) is a free per-target embedding. Trained by
masked-expression reconstruction (x̂ = ψ(A_TF)·W), so the one-gene-out objective must learn a
sequence→regulatory-role map φ. At transfer time a target species' TF rows are φ(ESM(its TFs)) —
NO ortholog needed for the regulators. Saves φ + V for cross-species transfer.
Run per source species (here Arabidopsis: data/athal symlink + athal_tf_esm.npz).
"""
import os, sys, time, argparse, numpy as np, torch, torch.nn as nn
DATA = "/home/k821209/dokfoumo/data"


class SeqFM(nn.Module):
    def __init__(s, E_tf, n_gene, d=64):
        super().__init__()
        s.register_buffer("E", E_tf)                                  # (n_tf, 480) frozen ESM
        s.phi = nn.Sequential(nn.Linear(E_tf.shape[1], d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, d))
        s.V = nn.Parameter(torch.zeros(n_gene, d)); nn.init.normal_(s.V, std=1e-2)
        s.mask_tok = nn.Parameter(torch.zeros(E_tf.shape[0]))
        s.psi = nn.Sequential(nn.Linear(1, 8), nn.GELU(), nn.Linear(8, 1))
        s.scale = nn.Parameter(torch.ones(n_gene)); s.bias = nn.Parameter(torch.zeros(n_gene))

    def W(s):                                                         # (n_tf, n_gene)
        return s.phi(s.E) @ s.V.t()

    def forward(s, A):                                                # A: B x n_tf
        B, T = A.shape
        a = s.psi(A.reshape(-1, 1)).reshape(B, T)
        h = (a @ s.phi(s.E)) @ s.V.t()                                # low-rank: (B x d)(d x n_gene)
        return h * s.scale + s.bias


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(DATA, "athal")); ap.add_argument("--tf_esm", default="athal_tf_esm.npz")
    ap.add_argument("--out", default=os.path.join(DATA, "athal")); ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--mask", type=float, default=0.25)
    ap.add_argument("--val_frac", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(os.path.join(a.data, "gmax_gene_tpm.npz"), allow_pickle=True)
    genes = np.array([str(g) for g in z["genes"]]); g2i = {g: i for i, g in enumerate(genes)}
    Xl = np.log1p(z["X"].astype(np.float32)).T
    Xz = (Xl - Xl.mean(0)) / (Xl.std(0) + 1e-6); n_samp, n_gene = Xz.shape
    esm = np.load(os.path.join(DATA, a.tf_esm), allow_pickle=True)
    tf2e = {str(g): esm["emb"][k] for k, g in enumerate(esm["tf_genes"])}
    # TFs = expressed genes that are TFs AND have an ESM embedding
    tf_all = [str(l.strip()) for l in open(os.path.join(a.data, "tf_genes_in_matrix.txt")) if l.strip()]
    tfs = [t for t in tf_all if t in g2i and t in tf2e]
    tf_idx = np.array([g2i[t] for t in tfs]); E_tf = np.stack([tf2e[t] for t in tfs]).astype(np.float32)
    print(f"samples {n_samp} genes {n_gene} TF(with ESM) {len(tfs)} d {a.d} dev {dev}", flush=True)

    rng = np.random.RandomState(a.seed); perm = rng.permutation(n_samp); cut = int((1-a.val_frac)*n_samp)
    Xt = torch.tensor(Xz[perm[:cut]], device=dev); Xv = torch.tensor(Xz[perm[cut:]], device=dev)
    tfi = torch.tensor(tf_idx, device=dev)
    net = SeqFM(torch.tensor(E_tf), n_gene, a.d).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    gen = torch.Generator(device=dev).manual_seed(a.seed)

    def epoch(X, train):
        net.train(train); tot = 0.0; nb = 0
        order = torch.randperm(X.shape[0], device=dev, generator=gen) if train else torch.arange(X.shape[0], device=dev)
        for i in range(0, len(order), a.bs):
            xb = X[order[i:i+a.bs]]; A = xb[:, tfi].clone()
            m = (torch.rand(xb.shape, device=dev, generator=gen) < a.mask)
            A = torch.where(m[:, tfi], net.mask_tok.expand_as(A), A)
            loss = (((net(A) - xb) ** 2) * m).sum() / m.sum().clamp(min=1)
            if train: opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        return tot/nb
    t0 = time.time()
    for ep in range(a.epochs):
        tl = epoch(Xt, True)
        if ep % 10 == 0 or ep == a.epochs-1:
            with torch.no_grad(): vl = epoch(Xv, False)
            print(f"ep {ep:3d} train {tl:.4f} val {vl:.4f}  {time.time()-t0:.0f}s", flush=True)
    torch.save({"phi": net.phi.state_dict(), "V": net.V.detach().cpu().numpy(),
                "psi": net.psi.state_dict(), "scale": net.scale.detach().cpu().numpy(),
                "genes": genes, "tf_genes": np.array(tfs, dtype="U24"), "d": a.d,
                "esm_model": "esm2_t12_35M_UR50D"}, os.path.join(a.out, "grn_fm_seq.pt"))
    print(f"saved grn_fm_seq.pt (phi + V {net.V.shape})", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
