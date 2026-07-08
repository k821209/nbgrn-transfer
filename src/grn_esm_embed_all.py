"""Embed ALL proteins needed for PPI (genes appearing in At_PPI_string700 that have a protein seq +
are in the expression matrix). Output athal_prot_esm.npz {genes, emb}."""
import os, sys
import numpy as np, torch
DATA="/home/k821209/dokfoumo/data"; MODEL="facebook/esm2_t12_35M_UR50D"
def gid(s): return s.split(".")[0]
def read_fasta(p):
    d={};n=None;b=[]
    for ln in open(p):
        if ln.startswith(">"):
            if n: d[n]="".join(b)
            n=ln[1:].split()[0].split("|")[0].strip(); b=[]
        else: b.append(ln.strip())
    if n: d[n]="".join(b)
    return d
def main():
    from transformers import AutoTokenizer, AutoModel
    dev="cuda"
    genes=set(str(g) for g in np.load(os.path.join(DATA,"athal_gene_tpm.npz"),allow_pickle=True)["genes"])
    need=set()
    for ln in open(os.path.join(DATA,"At_PPI_string700.txt")):
        p=ln.split("\t")
        if len(p)>=2:
            for g in (p[0],p[1]):
                if g in genes: need.add(g)
    prot={gid(k):v for k,v in read_fasta(os.path.join(DATA,"At_protein.fasta")).items()}
    use=[g for g in need if g in prot]
    print(f"need {len(need)} have-protein {len(use)}",flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL); model=AutoModel.from_pretrained(MODEL).to(dev).eval().to(torch.bfloat16)
    out=[]
    with torch.no_grad():
        for k in range(0,len(use),32):
            batch=[prot[g][:1022] for g in use[k:k+32]]
            enc=tok(batch,return_tensors="pt",padding=True,truncation=True,max_length=1024).to(dev)
            o=model(**enc).last_hidden_state; m=enc["attention_mask"].unsqueeze(-1).to(o.dtype)
            out.append(((o*m).sum(1)/m.sum(1).clamp(min=1)).float().cpu().numpy())
            if k%3200==0: print(f"  {k}/{len(use)}",flush=True)
    E=np.concatenate(out,0).astype(np.float32)
    np.savez(os.path.join(DATA,"athal_prot_esm.npz"),genes=np.array(use,dtype=object),emb=E)
    print(f"wrote athal_prot_esm.npz {E.shape}",flush=True)
if __name__=="__main__": main(); print("DONE",flush=True); sys.stdout.flush(); os._exit(0)
