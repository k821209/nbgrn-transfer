"""Build the Nicotiana benthamiana expression compendium for the cross-species GRN-transfer paper.
Input: ezy salmon TPM (transcripts x samples, gz csv) + ordered SRA run metadata.
Output: ntab_gene_tpm.npz (X genes x samples float32, genes <U, samples <U) collapsing
isoforms (Nb..g..-mRNA / -mRNA2) to gene loci by summing TPM; ntab_sample_meta.csv with
study labels (SRA Study / BioProject) aligned to the matrix columns for leave-study-out CV.
"""
import os, sys, numpy as np, pandas as pd
DATA = "/home/k821209/dokfoumo/data"


def main():
    tpm = os.path.join(DATA, "ntab_tpm.csv.gz")
    meta = os.path.join(DATA, "ntab_sample_meta_raw.csv")
    print("reading TPM (gz)...", flush=True)
    df = pd.read_csv(tpm, index_col=0)                       # transcripts x samples
    df.index = df.index.str.replace(r"-mRNA.*", "", regex=True)   # transcript -> gene locus
    print(f"  transcripts {df.shape[0]} -> collapsing to gene loci", flush=True)
    g = df.groupby(level=0).sum()                            # sum isoform TPM
    genes = g.index.to_numpy().astype("U20")
    samples = g.columns.to_numpy().astype("U24")
    X = g.to_numpy(dtype=np.float32)                         # genes x samples
    print(f"  genes {X.shape[0]} samples {X.shape[1]}; zeros {100*(X==0).mean():.1f}%", flush=True)

    m = pd.read_csv(meta)
    m = m.set_index("Run").reindex(samples)                  # align to matrix columns
    out = pd.DataFrame({
        "sample": samples,
        "study": m["SRA Study"].to_numpy(),
        "bioproject": m["BioProject"].to_numpy(),
        "tissue": m["tissue"].to_numpy() if "tissue" in m else "",
        "treatment": m["treatment"].to_numpy() if "treatment" in m else "",
        "dev_stage": m["dev_stage"].to_numpy() if "dev_stage" in m else "",
        "cultivar": m["Cultivar"].to_numpy() if "Cultivar" in m else "",
    })
    labeled = out["study"].notna().sum()
    nstudy = out.loc[out["study"].notna(), "study"].nunique()
    print(f"  labeled samples {labeled}/{len(out)} ; studies {nstudy}", flush=True)
    out.to_csv(os.path.join(DATA, "ntab_sample_meta.csv"), index=False)
    np.savez(os.path.join(DATA, "ntab_gene_tpm.npz"), X=X, genes=genes, samples=samples)
    print(f"wrote ntab_gene_tpm.npz ({X.shape}) + ntab_sample_meta.csv", flush=True)


if __name__ == "__main__":
    main(); sys.stdout.flush(); os._exit(0)
