"""Pick an example transferred regulon and mark 'prediction-success' edges = transferred (At->tobacco)
edges that are INDEPENDENTLY confirmed by tobacco's own within-species network (two independent routes
agree). Output a TSV for plotting: TF/targets labeled by their Arabidopsis ortholog, confirmed flag,
and whether the target carries the regulon's dominant shared GO term."""
import numpy as np, pandas as pd
from collections import defaultdict, Counter
DATA = "/home/k821209/dokfoumo/data"

tr = pd.read_csv(f"{DATA}/ntab/edges_transfer_at.tsv", sep="\t")          # TF,target,score (At->tobacco)
wi = pd.read_csv(f"{DATA}/ntab/edges_fm_invar.tsv", sep="\t", usecols=["TF", "target"])  # within-species
within = set(zip(wi.TF, wi.target))

reg = defaultdict(list)
for t, g in zip(tr.TF, tr.target): reg[t].append(g)

# At ortholog labels + GO
nb2at = {}
f = open(f"{DATA}/ntab_to_athal_rbh.tsv"); next(f)
for ln in f:
    a, b = ln.rstrip().split("\t"); nb2at[a] = b
import gzip
nb2go = {}
with gzip.open(f"{DATA}/ntab_gene2go.gz", "rt") as fh:
    for ln in fh:
        p = ln.rstrip("\n").split("\t")
        if len(p) >= 2: nb2go[p[0]] = set(x.strip() for x in p[1].split(",") if x.startswith("GO:"))

# candidate TFs: need At label; maximize confirmed edges but keep regulon plottable (<=40)
allc = []
for t, gs in reg.items():
    if t not in nb2at: continue
    conf = [g for g in gs if (t, g) in within]
    allc.append((t, gs, conf))
sizes = np.array([len(x[1]) for x in allc]); confs = np.array([len(x[2]) for x in allc])
print(f"TFs with At label: {len(allc)}; regulon size median {np.median(sizes):.0f} "
      f"[{sizes.min()}-{sizes.max()}]; confirmed median {np.median(confs):.0f} max {confs.max()}", flush=True)
plot = [x for x in allc if 12 <= len(x[1]) <= 40 and len(x[2]) >= 5]
plot.sort(key=lambda x: -(len(x[2]) / max(len(x[1]), 1)))   # highest confirmation RATE
print("top candidates (TF, size, confirmed, rate):", flush=True)
for t, gs, cf in plot[:8]:
    print(f"  {t} {nb2at.get(t)} size {len(gs)} conf {len(cf)} rate {len(cf)/len(gs):.2f}", flush=True)
if not plot: plot = sorted(allc, key=lambda x: -len(x[2]))
tf, tgs, conf = plot[0]
# dominant shared GO term among confirmed targets
goc = Counter()
for g in conf:
    for term in nb2go.get(g, ()): goc[term] += 1
top_go, top_n = (goc.most_common(1)[0] if goc else ("-", 0))
print(f"chosen TF {tf} (At {nb2at.get(tf,'?')}); regulon {len(tgs)}, confirmed {len(conf)}; "
      f"dominant GO {top_go} in {top_n}/{len(conf)} confirmed targets", flush=True)

rows = []
for g in tgs:
    rows.append((tf, nb2at.get(tf, tf), g, nb2at.get(g, g),
                 int((tf, g) in within), int(top_go in nb2go.get(g, set()))))
out = pd.DataFrame(rows, columns=["TF", "TF_at", "target", "target_at", "confirmed", "go_shared"])
out.attrs["go"] = top_go
out.to_csv(f"{DATA}/ntab/regulon_example.tsv", sep="\t", index=False)
open(f"{DATA}/ntab/regulon_example.meta", "w").write(f"{tf}\t{nb2at.get(tf,'?')}\t{top_go}\t{top_n}\t{len(conf)}\t{len(tgs)}\n")
print("wrote regulon_example.tsv", flush=True)
