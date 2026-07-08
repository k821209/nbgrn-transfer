"""Translate NbT2T transcript CDS -> N. benthamiana proteome for RBH ortholog mapping.
Headers carry CDS coords ('>Nb01g00001-mRNA CDS=1-567'). Extract the CDS substring, translate
(standard table, stop at first stop), and keep the LONGEST protein per gene locus (strip -mRNA*).
Output one representative protein per gene -> ntab_protein.fa (>Nb..g..).
"""
import sys, re
IN = "/home/k821209/works/dokfoumo/data/grn_xfer/NbT2T.transcript.fa"
OUT = "/home/k821209/works/dokfoumo/data/grn_xfer/ntab_protein.fa"
CODON = {}
B = "TCAG"
AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
for i, c1 in enumerate(B):
    for j, c2 in enumerate(B):
        for k, c3 in enumerate(B):
            CODON[c1+c2+c3] = AA[i*16 + j*4 + k]


def translate(nt):
    nt = nt.upper().replace("U", "T")
    aa = []
    for i in range(0, len(nt) - 2, 3):
        a = CODON.get(nt[i:i+3], "X")
        if a == "*": break
        aa.append(a)
    return "".join(aa)


def gene_of(tid): return re.sub(r"-mRNA.*", "", tid)


def main():
    best = {}                       # gene -> (len, protein)
    tid = None; cds = None; buf = []
    n = 0
    def flush():
        nonlocal tid, cds, buf
        if tid and cds:
            seq = "".join(buf)
            a, b = cds
            prot = translate(seq[a-1:b])
            g = gene_of(tid)
            if g not in best or len(prot) > best[g][0]:
                best[g] = (len(prot), prot)
        buf = []
    for ln in open(IN):
        if ln.startswith(">"):
            flush()
            h = ln[1:].split(); tid = h[0]; cds = None
            m = [x for x in h if x.startswith("CDS=")]
            if m:
                a, b = m[0][4:].split("-"); cds = (int(a), int(b))
            n += 1
        else:
            buf.append(ln.strip())
    flush()
    with open(OUT, "w") as o:
        for g, (l, p) in best.items():
            if l >= 30:                       # drop tiny ORFs
                o.write(f">{g}\n{p}\n")
    print(f"transcripts {n} -> genes with protein {sum(1 for _,(l,_) in best.items() if l>=30)} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
