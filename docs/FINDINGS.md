# GeneExpr-AI: sequence-based deep learning for gene-expression prediction and regulation (findings)

**Task:** predict the transcriptional activity of a 200-nt cis-regulatory element directly from its DNA sequence, separately in three human cell types, and use the trained models to read out the regulatory grammar they learned.

**Data:** the lentiMPRA atlas of Agarwal et al. (*Nature* 2025). It covers 61,463 elements in HepG2, 98,332 in K562 and 23,064 in WTC11, each with a measured log2(RNA/DNA) activity.

**Evaluation:** the paper's own 10-fold cross-validation, with the same fold assignments, which makes the published per-fold scores directly comparable.

**Hardware:** one Colab A100 GPU for all deep models. The classical baselines and all analysis ran on CPU.

---

## 1. Problem summary

**Domain:** regulatory genomics. The task is sequence-to-function regression.

Most disease-associated variants from genome-wide association studies fall outside protein-coding genes, in promoters and enhancers that control *when* and *where* genes are expressed. To interpret such a variant, we need a model that takes a regulatory sequence and predicts how active it is in a given cell type. A good model should also tell us *why*: which transcription-factor (TF) binding sites drive the activity, and whether their effect depends on cell type, position or partner motifs.

Massively parallel reporter assays (MPRAs) make this a supervised learning problem. Every element is cloned in front of a minimal promoter and a barcoded reporter, and its activity is read out by sequencing. The lentiMPRA atlas integrates the reporters into the genome, which is closer to native chromatin than plasmid MPRAs.

Three features make the problem hard:
- **The signal is short and dense.** All the information is in 200 nt, so the model must resolve individual binding sites and their arrangement.
- **Activity is cell-type specific.** The same sequence can be strongly active in liver cells and silent in blood or stem cells.
- **The ceiling is set by assay noise.** Replicate correlation bounds the achievable Pearson r. Strong published models (MPRALegNet, Enformer) already reach r = 0.80–0.87, so improvements are small and must be tested on the same folds.

**Research question:** which sequence-to-activity architecture predicts held-out lentiMPRA activity most accurately in all three cell types, and does its learned grammar recover known, cell-type-specific TF biology?

## 2. Data and protocol

| Item | Detail |
|---|---|
| Source | Agarwal et al. 2025, *Nature* 639:411–420, supplementary tables (Zenodo 10558183). Table S3 gives sequences, S6 the fold assignments and published per-fold scores, S9 the joint-library benchmark. |
| Elements | Promoters and potential enhancers (DNase/ATAC peaks), plus controls. Each 200-nt element was tested in both orientations, and the two measurements were averaged into one activity. |
| Target | "Observed log2(RNA/DNA)", standardised per cell type (mean 0, SD 1). |
| Split | The paper's 10 folds. For test fold *k*, fold *k*+1 is used for validation and early stopping, and the other 8 folds for training. Every reported number is a test-fold score, and the final metric is the **mean Pearson r over the 10 test folds**. |
| Model input | The tested 230-nt construct: 15-nt 5′ adaptor + element + 15-nt 3′ adaptor, padded with N to 250 nt. |

### Statistics
Every method is evaluated on the same 10 test folds as the published models. Comparisons use a **paired Wilcoxon signed-rank test over the 10 folds**. With n = 10, the smallest attainable two-sided p is 0.002 (all 10 folds in the same direction).

## 3. Five candidate AI solutions (all implemented and benchmarked)

| # | Candidate | Family | Why it is a candidate |
|---|---|---|---|
| C1 | **k-mer ridge regression**: counts of all 1–6-mers, ridge | linear model | the classic, interpretable "bag of motifs" baseline |
| C2 | **k-mer gradient boosting**: 1–5-mer counts, XGBoost | tree ensemble | captures non-additive k-mer interactions without deep learning |
| C3 | **CNN** (MPRAnn/DeepSTARR-style): 4 conv–BN–ReLU–pool blocks + dense head | deep CNN | the architecture family used for the paper's own MPRAnn baseline |
| C4 | **CNN-BiLSTM** (DanQ-style): convolution then a bidirectional LSTM | CNN + recurrent | models longer-range order and spacing between motifs |
| C5 | **DNA language model**: frozen Nucleotide Transformer v2 (50 M) embeddings + ridge | foundation model, transfer | tests whether general-purpose genome pre-training transfers to MPRA activity without fine-tuning |

## 4. Five hybrid methods

| # | Hybrid | What is combined |
|---|---|---|
| A | **EfficientNet/ResNet CNN with reverse-complement constructs** (LegNet-like) | inverted-residual MBConv blocks with squeeze-excitation, mean+max pooling, training on both construct orientations, test-time orientation averaging |
| B | **CNN + Transformer attention** | trunk A, followed by 2 self-attention layers over the pooled feature map to model motif–motif spacing |
| C | **Pan-cell multi-task CNN** | trunk A with three output heads, trained on all cell types at once with a masked loss |
| D | **Stacked ensemble** of A + C2 + C5 | per fold, a least-squares blend fitted on the *validation* fold only and applied to the test fold, mixing a deep CNN, a k-mer tree model and a language-model embedding |
| E | **Multi-task pre-training, then per-cell fine-tuning** | hybrid B trained on all cell types, then fine-tuned on each cell type |

**What was run.** All five candidates and hybrids A, B and D were trained and evaluated on all 10 folds in all three cell types. Hybrids C and E were implemented and started, but I stopped them before completion to finish the project within the compute budget. Each needed about 8 more A100-hours, because every fold trains a pan-cell model (and, for E, three fine-tuned copies). They are reported as designed but not evaluated, and are listed as future work in section 9. The joint-library cell-type-specificity task (Table S9) was not run, for the same reason.

## 5. Results

### 5.1 Benchmark (mean ± SD Pearson r over 10 held-out folds)

| Method | HepG2 | K562 | WTC11 | Mean |
|---|---|---|---|---|
| C1 k-mer ridge | 0.612 ± 0.005 | 0.649 ± 0.007 | 0.614 ± 0.011 | 0.625 |
| C2 k-mer XGBoost | 0.568 ± 0.007 | 0.638 ± 0.006 | 0.597 ± 0.013 | 0.601 |
| C5 NT-v2 (frozen) + ridge | 0.480 ± 0.008 | 0.526 ± 0.010 | 0.506 ± 0.013 | 0.504 |
| C3 CNN | 0.718 ± 0.009 | 0.792 ± 0.003 | 0.711 ± 0.014 | 0.740 |
| C4 CNN-BiLSTM | 0.610 ± 0.016 | 0.720 ± 0.005 | 0.616 ± 0.018 | 0.649 |
| A ResCNN + RC (LegNet-like) | 0.787 ± 0.009 | 0.822 ± 0.004 | 0.755 ± 0.008 | 0.788 |
| B CNN + attention | 0.779 ± 0.007 | 0.812 ± 0.006 | 0.750 ± 0.007 | 0.780 |
| **D Stacked ensemble (A + C2 + C5), proposed** | **0.788 ± 0.009** | **0.823 ± 0.004** | **0.757 ± 0.007** | **0.790** |
| *Published:* MPRAnn | 0.766 | 0.808 | 0.757 | 0.777 |
| *Published:* Sei | 0.791 | 0.815 | 0.821 | 0.809 |
| *Published:* Enformer | 0.831 | 0.850 | 0.833 | 0.838 |
| *Published:* MPRALegNet | 0.833 | 0.866 | 0.795 | 0.831 |

The published values are the per-fold scores in Table S6 of Agarwal et al., averaged over the same 10 folds.

<p align="center"><img src="figures/fig1_benchmark.png" width="95%"></p>

### 5.2 Paired tests (proposed D vs. each method; mean Δr, folds where D is better, Wilcoxon p)

| Comparison | HepG2 | K562 | WTC11 |
|---|---|---|---|
| vs. C3 CNN | +0.070, 10/10, p = 0.002 | +0.031, 10/10, p = 0.002 | +0.047, 10/10, p = 0.002 |
| vs. A ResCNN | +0.001, 10/10, p = 0.002 | +0.001, 10/10, p = 0.002 | +0.002, 9/10, p = 0.004 |
| vs. B CNN-attention | +0.010, 9/10, p = 0.004 | +0.011, 10/10, p = 0.002 | +0.007, 10/10, p = 0.002 |
| vs. published MPRAnn | **+0.022, 10/10, p = 0.002** | **+0.015, 10/10, p = 0.002** | +0.000, 7/10, p = 0.77 |
| vs. published Sei | −0.003, 4/10, p = 0.19 | **+0.008, 10/10, p = 0.002** | −0.064, 0/10, p = 0.002 |
| vs. published Enformer | −0.042, 0/10 | −0.027, 0/10 | −0.076, 0/10 |
| vs. published MPRALegNet | −0.045, 0/10 | −0.044, 0/10 | −0.037, 0/10 |

<p align="center"><img src="figures/fig2_per_fold_vs_published.png" width="90%"></p>

**Reading of the results:**
- **Deep sequence models beat k-mer models by a wide margin** (+0.14 to +0.31 r). Activity depends on the arrangement of binding sites, not only on which k-mers occur.
- **The residual EfficientNet-style trunk (A) is the single most important design choice.** It adds +0.03 to +0.07 r over the plain CNN in every cell type.
- **Attention (B) did not help on 200-nt elements.** It was slightly but consistently below A, likely because convolutions already cover the relevant spacings in such short sequences.
- **Stacking (D) adds a small but perfectly consistent gain** (+0.001 to +0.002 r, better in 29 of 30 cell-type folds). The k-mer and language-model predictions carry a little information the CNN misses.
- **Against the published models,** D significantly outperforms the paper's own CNN baseline (MPRAnn) in HepG2 and K562 and matches it in WTC11. It also beats Sei in K562. It stays below MPRALegNet (−0.04 r) and Enformer (−0.03 to −0.08 r).
- **The gap to MPRALegNet is partly an ensemble effect.** The released MPRALegNet code trains 9 models per test fold (one per remaining validation fold) and averages them, whereas each of my numbers comes from a single model per fold. Enformer additionally benefits from pre-training on thousands of genome-wide tracks with 196 kb of context.

### 5.3 Promoters vs. enhancers (proposed D, mean Pearson r over folds)

| Element class | HepG2 | K562 | WTC11 |
|---|---|---|---|
| Promoters | 0.876 | 0.886 | 0.808 |
| Potential enhancers | 0.765 | 0.793 | 0.684 |

Promoters are markedly easier to predict than enhancers, consistent with the original study. Promoter activity is dominated by a few ubiquitous elements (SP/KLF, NFY, ETS, NRF1), whereas enhancer activity depends on cell-type-specific TFs and their combinations.

<p align="center"><img src="figures/fig3_pred_vs_measured.png" width="95%"></p>

### 5.4 The training recipe mattered more than the architecture

My first full run used a plain recipe: the bare 200-nt element as input, batch 1024 and weight decay 0.01. It underperformed badly; the CNN on HepG2 fold 1 reached only r = 0.664. Re-deriving the recipe from the published MPRALegNet training code changed four things:
1. the input is the **actually tested 230-nt construct, adaptors included**;
2. a **±10 nt random shift** of the construct inside an N-padded window;
3. the **reverse orientation is modelled as RC(element) with the adaptors fixed**, exactly as the reverse construct was cloned;
4. stronger regularisation (AdamW, weight decay 0.1, OneCycle schedule with a 30% warm-up).

On fold 1 this raised the same CNN from 0.689 (best old setting, batch 256) to 0.729 on HepG2, and the residual CNN reached 0.797. All results in section 5 use the corrected recipe.

## 6. Regulatory grammar learned by the model

All interpretation uses the fold-1 hybrid-A models, applied only to sequences held out from their training and validation folds.

### 6.1 Global importance analysis (GIA)
Each TF consensus motif was embedded in the centre of 1,000 held-out native elements, and the predicted change in activity was averaged. A shuffled version of each motif, with the same base composition, serves as the control.

<p align="center"><img src="figures/fig5_motif_importance.png" width="80%"></p>

| Motif | HepG2 | K562 | WTC11 | Interpretation |
|---|---|---|---|---|
| **HNF1A** | **+1.24** | −0.11 | +0.05 | liver master regulator; active only in the hepatocyte line |
| **HNF4A**, **CEBP** | +0.44, +0.50 | −0.13, +0.24 | −0.08, +0.03 | hepatocyte TFs, strongest in HepG2 |
| **p53** | **+2.84** | −0.38 | −0.09 | HepG2 carries wild-type *TP53*, while K562 is *TP53*-null; the model learned this purely from sequence and activity |
| **OCT4-SOX2** | −0.07 | −0.06 | **+1.30** | pluripotency composite element; active only in the iPSC line |
| **NFE2/MARE**, **GATA1** | +0.64, +0.06 | +0.35, +0.19 | −0.00, −0.03 | erythroid TF sites, active in K562 (and HepG2 via NRF2/MAF) |
| **YY1** | +0.05 | +0.04 | **+0.37** | stem-cell-biased |
| **ETS**, **NRF1**, **NFY**, **SP/KLF** | +0.49 to +0.87 | +0.54 to +0.83 | +0.39 to +0.64 | ubiquitous promoter activators, positive everywhere |
| **REST** | **−1.95** | **−0.82** | −0.19 | neuronal-gene repressor, strongly repressive in somatic lines |
| CTCF, TATA, TEAD | ≈ 0 | ≈ 0 | ≈ 0 | little effect as single sites in this assay |

All shuffled controls stay within ±0.22, so the effects come from the motif itself and not from changed base composition.

### 6.2 Position and cooperativity
- **Position:** sliding each motif along the element shows broadly position-tolerant effects, with ETS and NRF1 somewhat stronger near the element edges (fig 6).
- **Cooperativity:** two motifs placed 40 nt apart reveal mostly sub-additive interactions in HepG2 and K562. In HepG2, adding NRF1 or NFY to HNF1A gives about 0.4 less than the sum of their single effects, consistent with saturation of a strong enhancer. In WTC11, ETS + NRF1 and ETS + NFY act super-additively (+0.26 to +0.30), while NRF1 dampens OCT4-SOX2 (−0.36) (fig 7).

<p align="center"><img src="figures/fig6_positional.png" width="95%"></p>
<p align="center"><img src="figures/fig7_cooperativity.png" width="95%"></p>

### 6.3 In-silico saturation mutagenesis
For the most cell-type-specific held-out element of each line (measured z of +6 in one line and −2.6 to −3.7 in the other two), I scored every single-nucleotide substitution with all three cell-type models. In every case, the matching cell-type model attributes the strongest per-base importance (1.0–1.24), while the other two models see almost no important bases (0.05–0.39). This is the cell-type specificity seen in the measurements, localised to individual nucleotides (fig 8).

<p align="center"><img src="figures/fig8_ism.png" width="95%"></p>

## 7. Best method and justification

**Proposed method: hybrid D**, a validation-fitted stack of the LegNet-like residual CNN (A), k-mer gradient boosting (C2) and NT-v2 embeddings (C5). Its single-model core, A, is used in the app and for interpretation.

1. **It is the most accurate method I trained in all three cell types,** better than every candidate and the other hybrids, with paired Wilcoxon p ≤ 0.004 on every comparison.
2. **It significantly beats the published MPRAnn CNN in HepG2 and K562** (10/10 folds each) and Sei in K562, under exactly the same folds.
3. **Its core is cheap.** One hybrid-A model has about 2 M parameters and trains on a full fold in about 7 minutes on an A100, compared with Enformer's ~250 M parameters and genome-wide pre-training.
4. **It is interpretable.** The grammar it learned recovers known liver, erythroid and pluripotency TF biology, including the p53 status of the cell lines, without being told any of it.

**Limitations:**
- It remains 0.03–0.08 r below MPRALegNet and Enformer. A 9-model ensemble per fold, as in the MPRALegNet code, is the obvious next step.
- Hybrids C and E (multi-task and multi-task → fine-tune) and the joint-library specificity task were not completed (section 4).
- All interpretation uses one fold's models and consensus motifs. GIA reports what the model believes, which then needs experimental validation.

## 8. Mini abstract

Predicting the activity of cis-regulatory elements from their sequence is central to interpreting non-coding genetic variation. I benchmarked five candidate approaches and five hybrid architectures on the lentiMPRA atlas of Agarwal et al. (2025): 61,463 HepG2, 98,332 K562 and 23,064 WTC11 elements, evaluated under the original 10-fold protocol.

Deep convolutional models outperformed k-mer ridge and gradient-boosting models by 0.14–0.31 Pearson r, and frozen DNA-language-model embeddings performed worst. A LegNet-like EfficientNet/ResNet CNN, trained on the full tested construct with shift and reverse-orientation augmentation, was the strongest single model. A validation-fitted stack of this network with k-mer and language-model predictors reached a mean held-out Pearson r of 0.788 (HepG2), 0.823 (K562) and 0.757 (WTC11). It significantly exceeded the published MPRAnn baseline in HepG2 and K562 (10/10 folds; Wilcoxon p = 0.002) but remained below MPRALegNet and Enformer.

Correcting the training recipe to model the tested construct improved fold-level accuracy by up to 0.04 r, more than most architecture changes. Global importance analysis of the trained models recovered cell-type-specific grammar: HNF1A and p53 activation only in HepG2, consistent with its wild-type *TP53*; OCT4-SOX2 activation only in iPSCs; and broad REST repression. In-silico mutagenesis localised cell-type specificity to individual nucleotides.

Compact, well-regularised CNNs trained with assay-aware input design are therefore accurate and interpretable models of regulatory activity.

## 9. Future work
- Run hybrids C and E and the joint-library cell-type-specificity task (S9).
- Train 9-model ensembles per fold, as in MPRALegNet.
- Fine-tune the DNA language model end-to-end instead of freezing it.
- Score disease-associated variants and compare the predictions with allele-specific MPRA data.

## 10. Reproducibility
- `src/prep_data.py` builds the data from the supplementary tables.
- `scripts/run_classical.py` and `scripts/run_deep.py` train the models on Colab; `scripts/run_regulation.py` runs the grammar analysis.
- `scripts/summarize.py` and `scripts/figures.py` produce every number and figure in this document.
- All runs use fixed seeds and the published fold assignments.
