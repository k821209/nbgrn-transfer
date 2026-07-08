"""Prep for tobacco GO-coherence: (1) transfer soybean GO annotation to tobacco through the RBH
ortholog map -> ntab_gene2go.gz (tobacco gene inherits its soybean ortholog's GO terms). (2) Dump the
At->tobacco transferred network (top-30 regulators per ortholog-having tobacco target) -> edges_transfer_at.tsv,
so its regulons can be tested for functional coherence like the within-species networks.
"""
import os, sys, gzip, numpy as np
DATA = "/home/k821209/dokfoumo/data"


def load_map(p):
    d = {}; f = open(p); next(f)
    for ln in f:
        a, b = ln.rstrip("\n").split("\t"); d[a] = b
    return d


def main():
    # (1) transfer soybean GO -> tobacco
    soy_go = {}
    with gzip.open(os.path.join(DATA, "Gma_gene2go.gz"), "rt") as f:
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 2: soy_go[p[0]] = p[1]
    nb2gm = load_map(os.path.join(DATA, "ntab_to_gmax_rbh.tsv"))
    n = 0
    with gzip.open(os.path.join(DATA, "ntab_gene2go.gz"), "wt") as o:
        for nb, gm in nb2gm.items():
            if gm in soy_go:
                o.write(f"{nb}\t{soy_go[gm]}\n"); n += 1
    print(f"ntab_gene2go.gz: {n} tobacco genes with transferred GO", flush=True)

    # (2) dump At->tobacco transferred edges (top-30 per ortholog-having target)
    genes = np.array([str(g) for g in np.load(os.path.join(DATA, "ntab_gene_tpm.npz"), allow_pickle=True)["genes"]])
    tf_all = [l.strip() for l in open(os.path.join(DATA, "ntab_tf_genes.txt")) if l.strip()]
    W = np.load(os.path.join(DATA, "athal", "grn_fm_W.npz"), allow_pickle=True)
    Wm = np.abs(W["W"]); sg = np.array([str(x) for x in W["genes"]]); sg2i = {g: i for i, g in enumerate(sg)}
    srcTFrow = {g: r for r, g in enumerate(sg[W["tf_idx"]])}
    nb2at = load_map(os.path.join(DATA, "ntab_to_athal_rbh.tsv"))
    tfa = [(t, srcTFrow[nb2at[t]]) for t in tf_all if t in nb2at and nb2at[t] in srcTFrow]
    tn = np.array([t for t, _ in tfa]); tr = np.array([r for _, r in tfa])
    K = 30; ne = 0
    with open(os.path.join(DATA, "ntab", "edges_transfer_at.tsv"), "w") as o:
        o.write("TF\ttarget\tscore\n")
        for g in genes:
            if g not in nb2at or nb2at[g] not in sg2i: continue
            sc = Wm[tr, sg2i[nb2at[g]]]
            top = np.argpartition(-sc, min(K, len(sc) - 1))[:K]
            for i in top[np.argsort(-sc[top])]:
                if sc[i] > 0 and tn[i] != g:
                    o.write(f"{tn[i]}\t{g}\t{sc[i]:.6g}\n"); ne += 1
    print(f"edges_transfer_at.tsv: {ne} transferred edges", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
