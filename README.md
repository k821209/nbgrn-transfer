# nbgrn-transfer

Code for **"Conditioning a gene-regulatory foundation model on transcription-factor sequence
enables ortholog-free cross-species transfer: the *Nicotiana benthamiana* network from soybean
and Arabidopsis."**

A masked-expression gene-regulatory foundation model (**GRN-FM**) with a single explicit TF×target
weight tensor **W** is trained in a data-rich source species and transferred **zero-shot** to
data-poor *N. benthamiana* — through reciprocal-best-hit orthologs, or, with no ortholog lookup for
the regulators, by a **sequence-conditioned** model whose TF rows are generated from ESM-2 protein
embeddings (`W = φ(ESM(TF))·Vᵀ`). Everything is evaluated by relatedness-aware **leave-study-out**
prediction of tobacco's own held-out-study expression (no regulatory gold standard).

## Models & data

Trained models, the tobacco compendium, ortholog maps, and inferred networks are on Hugging Face:
**https://huggingface.co/dirmy/nbgrn-transfer**

## Scripts (`src/`)

| script | role |
|---|---|
| `grn_fm.py`, `grn_fm_invar.py` | within-species GRN-FM (masked-expression) + invariance re-ranking |
| `grn_fm_seq.py` | **sequence-conditioned** GRN-FM: `W = φ(ESM(TF))·Vᵀ` (φ = MLP over frozen ESM-2) |
| `grn_transfer_eval.py` | zero-shot **ortholog** transfer (soybean/Arabidopsis → tobacco) + transfer-null |
| `grn_transfer_seq.py` | zero-shot **sequence-conditioned** transfer (no ortholog for the regulators) |
| `grn_transfer_combine.py` | combined-source (soybean + Arabidopsis) transfer |
| `grn_fewshot.py` | within-species data-efficiency curve (r vs number of studies) |
| `grn_esm_soy.py`, `grn_esm_embed_all.py` | ESM-2 mean-pooled protein embeddings (source & tobacco) |
| `grn_prep_ntab.py`, `grn_translate_ntab.py`, `grn_rbh_ntab.sh` | tobacco compendium + RBH ortholog maps |
| `grn_ntab_go_transfer.py`, `grn_regulon_example.py` | GO-coherence test; single-regulon example |
| `fig_transfer.py`, `fig_regulon.py`, `fig1_mechanism.py` | figures |

## Reproduce

```bash
python src/grn_transfer_eval.py     # ortholog transfer + null + floor
python src/grn_transfer_seq.py      # sequence-conditioned, ortholog-free transfer
python src/grn_transfer_combine.py  # combined vs single source
python src/grn_fewshot.py           # data-efficiency curve
python src/grn_ntab_go_transfer.py  # regulon GO coherence
```

Companion within-species soybean GRN benchmark: https://github.com/k821209/soygrn
(models `dirmy/soygrn`, DOI 10.57967/hf/9365).

License: MIT (code). Data/models: CC-BY-4.0.
