#!/bin/bash
# Reciprocal-best-hit ortholog maps: N. benthamiana <-> Arabidopsis, and <-> soybean.
# Run on b200 (x86_64). Produces ntab_to_athal_rbh.tsv, ntab_to_gmax_rbh.tsv (gene-level).
set -e
cd /home/k821209/dokfoumo/data
DI=./diamond
T=32
echo "[makedb]"
$DI makedb --quiet --in At_protein.fasta -d At_db
$DI makedb --quiet --in Gma_protein.fas -d Gma_db
$DI makedb --quiet --in ntab_protein.fa -d Nb_db
FMT="6 qseqid sseqid bitscore"
echo "[blastp nb->at]"; $DI blastp --quiet -q ntab_protein.fa  -d At_db  -o nb2at.tsv -k 1 -e 1e-5 -p $T --outfmt $FMT
echo "[blastp at->nb]"; $DI blastp --quiet -q At_protein.fasta -d Nb_db  -o at2nb.tsv -k 1 -e 1e-5 -p $T --outfmt $FMT
echo "[blastp nb->gm]"; $DI blastp --quiet -q ntab_protein.fa  -d Gma_db -o nb2gm.tsv -k 1 -e 1e-5 -p $T --outfmt $FMT
echo "[blastp gm->nb]"; $DI blastp --quiet -q Gma_protein.fas  -d Nb_db  -o gm2nb.tsv -k 1 -e 1e-5 -p $T --outfmt $FMT
echo "[reciprocate]"
python3 - <<'PY'
import re
def norm_at(x): return re.sub(r"\.\d+$","",x)      # AT1G01010.1 -> AT1G01010
def ident(x): return x                              # Glyma / Nb already gene-level
def best(path, qn, sn):
    b={}
    for ln in open(path):
        q,s,bit=ln.rstrip("\n").split("\t"); q=qn(q); s=sn(s); bit=float(bit)
        if q not in b or bit>b[q][1]: b[q]=(s,bit)
    return {q:v[0] for q,v in b.items()}
def rbh(f_ab, f_ba, an, bn, out, a_label, b_label):
    ab=best(f_ab, an, bn); ba=best(f_ba, bn, an)
    n=0
    with open(out,"w") as o:
        o.write(f"{a_label}\t{b_label}\n")
        for a,b in ab.items():
            if ba.get(b)==a: o.write(f"{a}\t{b}\n"); n+=1
    print(f"{out}: {n} RBH pairs", flush=True)
# nb<->at : nb2at (q=Nb,s=At), at2nb (q=At,s=Nb)
rbh("nb2at.tsv","at2nb.tsv", ident, norm_at, "ntab_to_athal_rbh.tsv","ntab","athal")
# nb<->gm
rbh("nb2gm.tsv","gm2nb.tsv", ident, ident, "ntab_to_gmax_rbh.tsv","ntab","gmax")
PY
echo "[done]"
