import os,sys,numpy as np,torch
DATA="/home/k821209/dokfoumo/data"; MODEL="facebook/esm2_t12_35M_UR50D"
def rf(p):
    d={};n=None;b=[]
    for ln in open(p):
        if ln.startswith(">"):
            if n: d[n]="".join(b)
            n=ln[1:].split()[0].strip(); b=[]   # PlantRegMap: '>Glyma.12G112300 ...' -> Glyma.12G112300
        else: b.append(ln.strip())
    if n: d[n]="".join(b)
    return d
def main():
    from transformers import AutoTokenizer, AutoModel
    dev="cuda"
    seqs=rf(os.path.join(DATA,"Gma_protein.fas"))
    genes=list(seqs); print("genes",len(genes),flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL); m=AutoModel.from_pretrained(MODEL).to(dev).eval().to(torch.bfloat16)
    out=[]
    with torch.no_grad():
        for k in range(0,len(genes),48):
            batch=[seqs[g][:1022] for g in genes[k:k+48]]
            enc=tok(batch,return_tensors="pt",padding=True,truncation=True,max_length=1024).to(dev)
            o=m(**enc).last_hidden_state; mask=enc["attention_mask"].unsqueeze(-1).to(o.dtype)
            out.append(((o*mask).sum(1)/mask.sum(1).clamp(min=1)).float().cpu().numpy())
            if k%4800==0: print(f"{k}/{len(genes)}",flush=True)
    E=np.concatenate(out,0).astype(np.float32)
    np.savez(os.path.join(DATA,"gmax_prot_esm.npz"),genes=np.array(genes,dtype="U24"),emb=E)
    print("wrote gmax_prot_esm.npz",E.shape,flush=True)
if __name__=="__main__": main(); print("DONE",flush=True); sys.stdout.flush(); os._exit(0)
