# AbRank v2 — 3-State Calibration, Full 31-Model Margin & Cutoff Sensitivity, & Unified Wet-Lab Hit Selection

## 1. Empirical Replicate & Cross-Platform Uncertainty Calibration

| Experimental Replicate Source | Pairs / Clones | Median `|ΔpKd|` | IQR `[Q25, Q75]` | 90th Pct | `% ≤ 0.30` (`≤2×`) | `% < 1.00` (`<10×`) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **All Within-Platform Technical Replicates** | 483 | `0.067` | `[0.037, 0.122]` | `0.221` | **`95.2%`** | **`99.8%`** |
| `AIntibody` HT-SPR Duplicate Clones | 32 | `0.039` | `[0.010, 0.074]` | `0.092` | **`93.8%`** | **`96.9%`** |
| `AIntibody` Multi-Replicate SPR SD (`n_spr` ≥ 2) | 408 | `0.077` | `[0.044, 0.130]` | `0.209` | **`96.8%`** | **`100.0%`** |
| `SKEMPI 2.0` Identical-Sequence Entries | 43 | `0.000` | `[0.000, 0.000]` | `0.646` | **`81.4%`** | **`100.0%`** |
| **Cross-Platform (`SPR` vs `KinExA`) & Multi-Crystal** | 109 | `0.398` | `[0.160, 0.555]` | `0.646` | **`34.9%`** | **`99.1%`** |
| `AIntibody` Paired `SPR` vs. `KinExA` | 99 | `0.405` | `[0.205, 0.560]` | `0.634` | **`32.3%`** | **`100.0%`** |

## 2. Unified Practical Wet-Lab Hit Prioritization on Unfiltered Variant Panels (`25` LOACO Panels, `1,237` Variants — All 33 Models)

| Method | Spearman `ρ` | Top-Binder AUC | Precision@Top-20% (`Base = 0.214`) | Enrichment (`EF@20%`) | Regret (`ΔpKd`) | Precision@Top-3 | Neu/Del `FDR@20%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Baseline** | `+0.000` | `0.500` | **`0.214`** | `1.00×` | `0.607` | `0.214` | `0.729` |
| **Biophys+AAC (Linear)** | `-0.007` | `0.473` | **`0.222`** | `1.03×` | `0.514` | `0.227` | `0.745` |
| **k-mer Dipeptide (Ridge)** | `-0.019` | `0.480` | **`0.150`** | `0.70×` | `0.874` | `0.147` | `0.798` |
| **ESMC-300M Cosine (Zero-Shot)** | `+0.066` | `0.547` | **`0.284`** | `1.33×` | `0.521` | `0.307` | `0.622` |
| **ESM2-150M (Zero-Shot)** | `-0.086` | `0.435` | **`0.210`** | `0.98×` | `0.523` | `0.240` | `0.725` |
| **AbLang2-Paired (Zero-Shot)** | `-0.044` | `0.458` | **`0.162`** | `0.76×` | `0.494` | `0.165` | `0.777` |
| **ESMC-300M (Zero-Shot)** | `-0.015` | `0.473` | **`0.174`** | `0.81×` | `0.741` | `0.207` | `0.762` |
| **ESMC+AbLang2 (Zero-Shot)** | `-0.042` | `0.458` | **`0.188`** | `0.88×` | `0.672` | `0.173` | `0.753` |
| **ESM2-150M (Binary Probe)** | `+0.021` | `0.507` | **`0.274`** | `1.28×` | `0.521` | `0.247` | `0.678` |
| **AbLang2-Paired (Binary Probe)** | `-0.031` | `0.472` | **`0.190`** | `0.89×` | `0.870` | `0.185` | `0.767` |
| **ESMC-300M (Raw-Diff Binary Probe)** | `-0.120` | `0.466` | **`0.202`** | `0.94×` | `0.637` | `0.260` | `0.782` |
| **ESMC-300M (Multi-Scale Binary)** | `-0.043` | `0.481` | **`0.236`** | `1.10×` | `0.499` | `0.260` | `0.729` |
| **ESMC+AbLang2+LLR (Two-Head Binary)** | `-0.049` | `0.489` | **`0.238`** | `1.11×` | `0.636` | `0.193` | `0.718` |
| **ESMC-300M (3-State Hurdle)** | `-0.101` | `0.457` | **`0.229`** | `1.07×` | `0.545` | `0.207` | `0.756` |
| **ESMC+AbLang2+LLR (3-State Hurdle)** | `-0.047` | `0.494` | **`0.240`** | `1.12×` | `0.622` | `0.193` | `0.707` |
| **ESMC+AbLang2+LLR (3-State XGBoost)** | `-0.108` | `0.440` | **`0.210`** | `0.98×` | `0.774` | `0.180` | `0.707` |
| **ESMC+AbLang2+LLR (3-State Bilinear)** | `-0.046` | `0.479` | **`0.194`** | `0.91×` | `0.699` | `0.233` | `0.751` |
| **ESMC+AbLang2+LLR (3-State Siamese)** | `+0.038` | `0.551` | **`0.253`** | `1.18×` | `0.566` | `0.220` | `0.714` |
| **MINT-650M (Multi-Chain ZS)** | `-0.057` | `0.441` | **`0.158`** | `0.74×` | `0.697` | `0.120` | `0.759` |
| **MINT-650M (3-State Hurdle)** | `+0.038` | `0.515` | **`0.232`** | `1.08×` | `0.709` | `0.193` | `0.723` |
| **LogiCA (1D Logit Cross-Attn)** | `+0.021` | `0.504` | **`0.177`** | `0.82×` | `0.767` | `0.193` | `0.753` |
| **SaProt-650M (3D-Token ZS)** | `+0.003` | `0.454` | **`0.153`** | `0.72×` | `0.698` | `0.107` | `0.783` |
| **PRODIGY+SASA (3D Energy ZS)** | `+0.092` | `0.538` | **`0.252`** | `1.18×` | `0.640` | `0.220` | `0.706` |
| **ProteinMPNN (3D Complex ZS)** | `+0.125` | `0.550` | **`0.212`** | `0.99×` | `0.522` | `0.200` | `0.690` |
| **AntiFold (3D Ab-Ag ZS)** | `+0.013` | `0.494` | **`0.215`** | `1.00×` | `0.402` | `0.240` | `0.680` |
| **ESM-IF1 (3D Complex ZS)** | `+0.109` | `0.559` | **`0.278`** | `1.30×` | `0.643` | `0.280` | `0.662` |
| **SaProt-650M (3-State Hurdle)** | `-0.066` | `0.485` | **`0.252`** | `1.18×` | `0.560` | `0.220` | `0.725` |
| **ANTIPASTI (Normal-Mode 3D CNN)** | `+0.108` | `0.514` | **`0.195`** | `0.91×` | `0.920` | `0.153` | `0.730` |
| **GearBind (3D Geometric GNN)** | `+0.137` | `0.573` | **`0.272`** | `1.27×` | `0.733` | `0.280` | `0.658` |
| **WALLE-Affinity (3-State 3D Graph)** | `+0.024` | `0.521` | **`0.209`** | `0.98×` | `0.703` | `0.220` | `0.711` |
| **Node-LogiCA (3D Logit Graph)** | `+0.101` | `0.525` | **`0.231`** | `1.08×` | `0.629` | `0.187` | `0.632` |
| **Scalar pKd Ridge Regression** | `+0.001` | `0.528` | **`0.317`** | `1.48×` | `0.607` | `0.327` | `0.631` |
| **Scalar pKd MLP Regression** | `+0.018` | `0.528` | **`0.216`** | `1.01×` | `0.833` | `0.207` | `0.720` |

## 3. Full 31-Model (+2 Scalar) Sensitivity to `(m_neu, m_imp)` Thresholds (`Ordinal AUC` & 30-Model Leaderboard Stability)

30-model leaderboard Spearman rank correlation vs. canonical `(0.30, 1.00)`: `{'neu_0.15_imp_0.50': 0.9731, 'neu_0.20_imp_0.75': 0.9653, 'neu_0.30_imp_1.00': 1.0, 'neu_0.40_imp_1.25': 0.932}`

| Model | `(0.15, 0.50)` | `(0.20, 0.75)` | **Canonical `(0.30, 1.00)`** | `(0.40, 1.25)` |
| :--- | :---: | :---: | :---: | :---: |
| **Random Baseline** | `0.500` | `0.500` | `0.500` | `0.500` |
| **Biophys+AAC (Linear)** | `0.483` | `0.482` | `0.483` | `0.500` |
| **k-mer Dipeptide (Ridge)** | `0.488` | `0.479` | `0.486` | `0.492` |
| **ESMC-300M Cosine (Zero-Shot)** | `0.547` | `0.541` | `0.550` | `0.539` |
| **ESM2-150M (Zero-Shot)** | `0.470` | `0.472` | `0.468` | `0.461` |
| **AbLang2-Paired (Zero-Shot)** | `0.460` | `0.459` | `0.462` | `0.460` |
| **ESMC-300M (Zero-Shot)** | `0.502` | `0.507` | `0.491` | `0.487` |
| **ESMC+AbLang2 (Zero-Shot)** | `0.485` | `0.488` | `0.476` | `0.472` |
| **ESM2-150M (Binary Probe)** | `0.504` | `0.505` | `0.507` | `0.507` |
| **AbLang2-Paired (Binary Probe)** | `0.482` | `0.477` | `0.474` | `0.492` |
| **ESMC-300M (Raw-Diff Binary Probe)** | `0.442` | `0.449` | `0.442` | `0.459` |
| **ESMC-300M (Multi-Scale Binary)** | `0.487` | `0.486` | `0.483` | `0.478` |
| **ESMC+AbLang2+LLR (Two-Head Binary)** | `0.485` | `0.484` | `0.477` | `0.485` |
| **ESMC-300M (3-State Hurdle)** | `0.468` | `0.471` | `0.475` | `0.487` |
| **ESMC+AbLang2+LLR (3-State Hurdle)** | `0.484` | `0.483` | `0.479` | `0.485` |
| **ESMC+AbLang2+LLR (3-State XGBoost)** | `0.446` | `0.439` | `0.431` | `0.434` |
| **ESMC+AbLang2+LLR (3-State Bilinear)** | `0.482` | `0.488` | `0.487` | `0.485` |
| **ESMC+AbLang2+LLR (3-State Siamese)** | `0.526` | `0.525` | `0.526` | `0.529` |
| **MINT-650M (Multi-Chain ZS)** | `0.462` | `0.461` | `0.462` | `0.471` |
| **MINT-650M (3-State Hurdle)** | `0.530` | `0.535` | `0.533` | `0.521` |
| **LogiCA (1D Logit Cross-Attn)** | `0.503` | `0.504` | `0.497` | `0.507` |
| **SaProt-650M (3D-Token ZS)** | `0.509` | `0.507` | `0.502` | `0.487` |
| **PRODIGY+SASA (3D Energy ZS)** | `0.550` | `0.554` | `0.547` | `0.549` |
| **ProteinMPNN (3D Complex ZS)** | `0.553` | `0.553` | `0.557` | `0.552` |
| **AntiFold (3D Ab-Ag ZS)** | `0.503` | `0.509` | `0.493` | `0.492` |
| **ESM-IF1 (3D Complex ZS)** | `0.549` | `0.550` | `0.545` | `0.535` |
| **SaProt-650M (3-State Hurdle)** | `0.470` | `0.473` | `0.473` | `0.481` |
| **ANTIPASTI (Normal-Mode 3D CNN)** | `0.545` | `0.544` | `0.547` | `0.545` |
| **GearBind (3D Geometric GNN)** | `0.567` | `0.564` | `0.566` | `0.564` |
| **WALLE-Affinity (3-State 3D Graph)** | `0.498` | `0.501` | `0.495` | `0.515` |
| **Node-LogiCA (3D Logit Graph)** | `0.548` | `0.547` | `0.545` | `0.540` |
| **Scalar pKd Ridge Regression** | `0.480` | `0.483` | `0.476` | `0.482` |
| **Scalar pKd MLP Regression** | `0.518` | `0.516` | `0.508` | `0.497` |

## 4. Full 31-Model Sensitivity to Sequence-Identity Holdout Thresholds (`3-Class Ordinal AUC`, 8-Cluster Subset)

30-model leaderboard Spearman rank correlation vs. canonical `(<50% Ag, <80% Ab)`: `{'Loose (<70% Ag, <90% Ab)': 0.8362, 'Canonical (<50% Ag, <80% Ab)': 1.0, 'Ultra-Strict (<35% Ag, <70% Ab)': 0.9662}`

| Model | Loose (`<70%` Ag, `<90%` Ab) | **Canonical (`<50%` Ag, `<80%` Ab)** | Ultra-Strict (`<35%` Ag, `<70%` Ab) |
| :--- | :---: | :---: | :---: |
| **Random Baseline** | `0.500` | **`0.500`** | `0.500` |
| **Biophys+AAC (Linear)** | `0.579` | **`0.619`** | `0.591` |
| **k-mer Dipeptide (Ridge)** | `0.542` | **`0.559`** | `0.540` |
| **ESMC-300M Cosine (Zero-Shot)** | `0.473` | **`0.473`** | `0.473` |
| **ESM2-150M (Zero-Shot)** | `0.499` | **`0.499`** | `0.499` |
| **AbLang2-Paired (Zero-Shot)** | `0.498` | **`0.498`** | `0.498` |
| **ESMC-300M (Zero-Shot)** | `0.515` | **`0.515`** | `0.515` |
| **ESMC+AbLang2 (Zero-Shot)** | `0.512` | **`0.512`** | `0.512` |
| **ESM2-150M (Binary Probe)** | `0.539` | **`0.563`** | `0.532` |
| **AbLang2-Paired (Binary Probe)** | `0.507` | **`0.525`** | `0.534` |
| **ESMC-300M (Raw-Diff Binary Probe)** | `0.506` | **`0.562`** | `0.562` |
| **ESMC-300M (Multi-Scale Binary)** | `0.524` | **`0.570`** | `0.557` |
| **ESMC+AbLang2+LLR (Two-Head Binary)** | `0.521` | **`0.520`** | `0.527` |
| **ESMC-300M (3-State Hurdle)** | `0.533` | **`0.578`** | `0.562` |
| **ESMC+AbLang2+LLR (3-State Hurdle)** | `0.530` | **`0.529`** | `0.529` |
| **ESMC+AbLang2+LLR (3-State XGBoost)** | `0.452` | **`0.518`** | `0.536` |
| **ESMC+AbLang2+LLR (3-State Bilinear)** | `0.543` | **`0.544`** | `0.536` |
| **ESMC+AbLang2+LLR (3-State Siamese)** | `0.496` | **`0.596`** | `0.567` |
| **MINT-650M (Multi-Chain ZS)** | `0.514` | **`0.514`** | `0.514` |
| **MINT-650M (3-State Hurdle)** | `0.575` | **`0.605`** | `0.590` |
| **LogiCA (1D Logit Cross-Attn)** | `0.551` | **`0.595`** | `0.582` |
| **SaProt-650M (3D-Token ZS)** | `0.499` | **`0.499`** | `0.499` |
| **PRODIGY+SASA (3D Energy ZS)** | `0.684` | **`0.684`** | `0.684` |
| **ProteinMPNN (3D Complex ZS)** | `0.583` | **`0.583`** | `0.583` |
| **AntiFold (3D Ab-Ag ZS)** | `0.485` | **`0.485`** | `0.485` |
| **ESM-IF1 (3D Complex ZS)** | `0.573` | **`0.573`** | `0.573` |
| **SaProt-650M (3-State Hurdle)** | `0.477` | **`0.463`** | `0.484` |
| **ANTIPASTI (Normal-Mode 3D CNN)** | `0.567` | **`0.598`** | `0.596` |
| **GearBind (3D Geometric GNN)** | `0.569` | **`0.608`** | `0.570` |
| **WALLE-Affinity (3-State 3D Graph)** | `0.547` | **`0.571`** | `0.568` |
| **Node-LogiCA (3D Logit Graph)** | `0.621` | **`0.630`** | `0.626` |
