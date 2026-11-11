| Method | HepG2 | K562 | WTC11 | Mean |
|---|---|---|---|---|
| C1 k-mer ridge regression | 0.612 ± 0.005 | 0.649 ± 0.007 | 0.614 ± 0.011 | 0.625 |
| C2 k-mer gradient boosting (XGBoost) | 0.568 ± 0.007 | 0.638 ± 0.006 | 0.597 ± 0.013 | 0.601 |
| C5 DNA language model (NT-v2) + ridge | 0.480 ± 0.008 | 0.526 ± 0.010 | 0.506 ± 0.013 | 0.504 |
| C3 CNN (MPRAnn/DeepSTARR-style) | 0.718 ± 0.009 | 0.792 ± 0.003 | 0.711 ± 0.014 | 0.740 |
| C4 CNN-BiLSTM (DanQ-style) | 0.610 ± 0.016 | 0.720 ± 0.005 | 0.616 ± 0.018 | 0.649 |
| A  EfficientNet/ResNet CNN + RC (LegNet-like) | 0.787 ± 0.009 | 0.822 ± 0.004 | 0.755 ± 0.008 | 0.788 |
| B  CNN + Transformer attention | 0.779 ± 0.007 | 0.812 ± 0.006 | 0.750 ± 0.007 | 0.780 |
| D  Stacked ensemble (A + C2 + C5) **(proposed)** | 0.788 ± 0.009 | 0.823 ± 0.004 | 0.757 ± 0.007 | 0.790 |
| Published: MPRAnn (Agarwal et al. 2025) | 0.766 | 0.808 | 0.757 | 0.777 |
| Published: Sei (Agarwal et al. 2025) | 0.791 | 0.815 | 0.821 | 0.809 |
| Published: Enformer (Agarwal et al. 2025) | 0.831 | 0.850 | 0.833 | 0.838 |
| Published: MPRALegNet (Agarwal et al. 2025) | 0.833 | 0.866 | 0.795 | 0.831 |
