# GeneExpr-AI: Convolutional Neural Networks Predict Cell-Type-Specific Regulatory Activity from DNA Sequence

**Project 12 · Husain Naqvi · 2026** · regulatory genomics · [findings write-up](docs/FINDINGS.md) · [figure gallery](https://engr-husainnaqvi.github.io/GeneExpr-AI/) · [live app](https://geneexpr-studio.streamlit.app/)

Most disease-associated genetic variants sit outside genes, in promoters and enhancers that switch genes on in some cell types and not others. Reading such a variant requires a model that takes a regulatory DNA sequence and predicts how strongly it drives expression, and that can also explain *why*.

This project trains and benchmarks sequence-to-activity models on the **lentiMPRA atlas** (Agarwal et al., *Nature* 2025). The atlas holds genome-integrated reporter measurements for 61,463 HepG2 (liver), 98,332 K562 (erythroid) and 23,064 WTC11 (stem-cell) elements, each 200 nt long. I use the paper's own 10-fold split, so every number below is directly comparable with the published models.

<p align="center"><img src="docs/figures/fig1_benchmark.png" width="95%" alt="Benchmark of all methods against the published models"></p>

## Headline result

| Method (mean Pearson r, 10 held-out folds) | HepG2 | K562 | WTC11 |
|---|---|---|---|
| k-mer ridge regression | 0.612 | 0.649 | 0.614 |
| k-mer XGBoost | 0.568 | 0.638 | 0.597 |
| Nucleotide Transformer v2 (frozen) + ridge | 0.480 | 0.526 | 0.506 |
| CNN (MPRAnn-style) | 0.718 | 0.792 | 0.711 |
| CNN-BiLSTM (DanQ-style) | 0.610 | 0.720 | 0.616 |
| Hybrid A: EfficientNet/ResNet CNN + reverse-complement constructs | 0.787 | 0.822 | 0.755 |
| Hybrid B: CNN + Transformer attention | 0.779 | 0.812 | 0.750 |
| **Proposed, hybrid D: stack of A + k-mer XGBoost + NT-v2** | **0.788** | **0.823** | **0.757** |
| *Published* MPRAnn | 0.766 | 0.808 | 0.757 |
| *Published* MPRALegNet (9-model ensemble per fold) | 0.833 | 0.866 | 0.795 |
| *Published* Enformer | 0.831 | 0.850 | 0.833 |

- **Versus the published MPRAnn CNN:** the proposed model is better in HepG2 and K562, winning all 10 folds in each (paired Wilcoxon p = 0.002), and matches it in WTC11. It also beats Sei in K562.
- **Versus the strongest published models:** it is 0.03–0.08 r below MPRALegNet and Enformer. MPRALegNet averages 9 models per fold, whereas every number here comes from one model per fold.
- **The training recipe mattered more than the architecture.** Modelling the tested 230-nt construct (adaptors included), with shift and reverse-orientation augmentation, raised a plain CNN by up to 0.04 r.
- **Promoters are easier than enhancers:** r = 0.81–0.89 for promoters versus 0.68–0.79 for enhancers.

## What the model learned about gene regulation

<p align="center"><img src="docs/figures/fig5_motif_importance.png" width="70%" alt="Motif insertion effects per cell type"></p>

I inserted known transcription-factor motifs into 1,000 held-out sequences and asked the trained models how activity changes. Without being told any biology, the models recover the following:
- **HNF1A** (liver master regulator) raises predicted activity only in liver cells (+1.24 z).
- **OCT4-SOX2** does so only in stem cells (+1.30 z).
- **p53** does so only in HepG2 (+2.84 z). HepG2 has wild-type *TP53*, while K562 has none.
- **REST** represses activity in both somatic lines.
- **ETS, NRF1, NFY and SP/KLF** act as universal promoter activators.

In-silico mutagenesis pins each element's cell-type specificity down to individual nucleotides.

## Methods compared
- **Five candidates:** k-mer ridge, k-mer XGBoost, a CNN, a CNN-BiLSTM, and a frozen DNA language model with ridge.
- **Five hybrids:** a LegNet-like residual CNN, CNN + attention, a pan-cell multi-task CNN, a stacked ensemble, and multi-task pre-training with per-cell fine-tuning.

The two multi-task hybrids were implemented but stopped before completion to stay within the compute budget; see [FINDINGS](docs/FINDINGS.md), section 4.

## Live app: GeneExpr Studio
Paste any 200-nt DNA sequence, or pick a held-out example, to get:
- predicted activity in all three cell types;
- a per-nucleotide importance map;
- motif-insertion experiments.

The app runs the trained hybrid-A models on CPU. Link: **https://geneexpr-studio.streamlit.app/**

## Data and licence
- **Data:** lentiMPRA measurements and benchmark scores from Agarwal et al. (2025), *Nature* 639:411–420, doi:10.1038/s41586-024-08430-9 (supplementary tables, Zenodo 10558183). The data are not redistributed here.
- **Licence:** © 2026 Husain Naqvi, **All Rights Reserved**; see [LICENSE](LICENSE).
- **Source code:** this public repository shows the results, figures and write-up only. Source code and trained models are kept in a private repository; access for academic evaluation can be requested via GitHub (Engr-HusainNaqvi).
