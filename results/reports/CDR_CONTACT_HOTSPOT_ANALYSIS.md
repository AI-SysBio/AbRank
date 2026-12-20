# CDR vs. Framework Stratification & Complete 31-Model (+Heuristics) Hot-Spot Impact Analysis

## 1. Mutation-Region Breakdown Across `LOACO-Local` (`12,267` `L1–L3` Pairs)

| Mutation Region | Pairs (`%` of Local) | Impactful (`|ΔpKd| ≥ 1.0`, `≥10×`) | Neutral (`|ΔpKd| ≤ 0.30`, `≤2×`) |
| :--- | :---: | :---: | :---: |
| **CDR-Only** | `7,078` (`57.7%`) | `44.0%` | `56.0%` |
| **CDR+Framework** | `3,175` (`25.9%`) | `52.0%` | `48.0%` |
| **Framework-Only** | `1,280` (`10.4%`) | `24.2%` | `75.8%` |
| **Ag-Mut** | `734` (`6.0%`) | `47.7%` | `52.3%` |

## 2. Hot-Spot Detection (`Impact AUC`: `±1` vs. `0`) — All 38 Models & Heuristics

| Method | Family | All `LOACO` [95% CI] | `Ab-Mut` Only | `CDR-Only` Pairs | `Ag-Mut` Pairs | Bound WT (`18` cl.) | Unbound `IgFold` (`18` cl.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive 1D CDR vs. Framework (Yes/No)** | 1D Sequence Heuristic | **`0.511`** `[0.50, 0.53]` | `0.512` | **`0.500`** | `0.500` | `0.513` | `0.513` |
| **Naive 1D CDR Fraction (#CDR / #Edits)** | 1D Sequence Heuristic | **`0.506`** `[0.48, 0.54]` | `0.504` | **`0.500`** | `0.500` | `0.508` | `0.508` |
| **Naive 1D CDR-H3 Priority** | 1D Sequence Heuristic | **`0.500`** `[0.48, 0.52]` | `0.505` | **`0.493`** | `0.500` | `0.505` | `0.505` |
| **WT 3D Interface Distance (-min Cβ dist)** | Single-WT 3D Geometry | **`0.607`** `[0.55, 0.67]` | `0.622` | **`0.608`** | `0.578` | `0.602` | `0.537` |
| **WT 3D Mutated-Site Buried ΔSASA** | Single-WT 3D Geometry | **`0.562`** `[0.52, 0.61]` | `0.577` | **`0.569`** | `0.533` | `0.556` | `0.508` |
| **Random Baseline** | Naive / Classical | **`0.500`** `[0.50, 0.50]` | `0.500` | **`0.500`** | `0.500` | `0.500` | `0.500` |
| **Biophys+AAC (Linear)** | Naive / Classical | **`0.544`** `[0.51, 0.58]` | `0.522` | **`0.519`** | `0.572` | `0.549` | `0.549` |
| **k-mer Dipeptide (Ridge)** | Naive / Classical | **`0.499`** `[0.47, 0.53]` | `0.519` | **`0.522`** | `0.514` | `0.493` | `0.493` |
| **ESMC-300M Cosine (Zero-Shot)** | Zero-Shot PLM | **`0.527`** `[0.47, 0.58]` | `0.540` | **`0.533`** | `0.570` | `0.543` | `0.543` |
| **ESM2-150M (Zero-Shot)** | Zero-Shot PLM | **`0.534`** `[0.48, 0.58]` | `0.544` | **`0.533`** | `0.534` | `0.546` | `0.546` |
| **AbLang2-Paired (Zero-Shot)** | Zero-Shot PLM | **`0.521`** `[0.47, 0.56]` | `0.533` | **`0.519`** | `0.500` | `0.527` | `0.527` |
| **ESMC-300M (Zero-Shot)** | Zero-Shot PLM | **`0.528`** `[0.47, 0.58]` | `0.520` | **`0.514`** | `0.535` | `0.528` | `0.528` |
| **ESMC+AbLang2 (Zero-Shot)** | Zero-Shot PLM | **`0.531`** `[0.48, 0.58]` | `0.528` | **`0.518`** | `0.535` | `0.535` | `0.535` |
| **ESM2-150M (Binary Probe)** | Impact-Blind Binary Probe | **`0.516`** `[0.47, 0.57]` | `0.515` | **`0.506`** | `0.507` | `0.532` | `0.532` |
| **AbLang2-Paired (Binary Probe)** | Impact-Blind Binary Probe | **`0.490`** `[0.45, 0.53]` | `0.506` | **`0.510`** | `0.500` | `0.494` | `0.494` |
| **ESMC-300M (Raw-Diff Binary Probe)** | Impact-Blind Binary Probe | **`0.490`** `[0.45, 0.53]` | `0.498` | **`0.488`** | `0.464` | `0.493` | `0.493` |
| **ESMC-300M (Multi-Scale Binary)** | Impact-Blind Binary Probe | **`0.501`** `[0.47, 0.53]` | `0.497` | **`0.499`** | `0.482` | `0.503` | `0.503` |
| **ESMC+AbLang2+LLR (Two-Head Binary)** | Impact-Blind Binary Probe | **`0.489`** `[0.44, 0.53]` | `0.482` | **`0.481`** | `0.495` | `0.506` | `0.506` |
| **ESMC-300M (3-State Hurdle)** | 3-State Hurdle / Neural | **`0.479`** `[0.44, 0.51]` | `0.494` | **`0.484`** | `0.506` | `0.471` | `0.471` |
| **ESMC+AbLang2+LLR (3-State Hurdle)** | 3-State Hurdle / Neural | **`0.469`** `[0.43, 0.50]` | `0.481` | **`0.472`** | `0.512` | `0.471` | `0.471` |
| **ESMC+AbLang2+LLR (3-State XGBoost)** | 3-State Hurdle / Neural | **`0.523`** `[0.48, 0.57]` | `0.495` | **`0.495`** | `0.577` | `0.528` | `0.528` |
| **ESMC+AbLang2+LLR (3-State Bilinear)** | 3-State Hurdle / Neural | **`0.475`** `[0.43, 0.52]` | `0.476` | **`0.460`** | `0.535` | `0.481` | `0.481` |
| **ESMC+AbLang2+LLR (3-State Siamese)** | 3-State Hurdle / Neural | **`0.492`** `[0.45, 0.54]` | `0.494` | **`0.491`** | `0.490` | `0.494` | `0.494` |
| **MINT-650M (Multi-Chain ZS)** | Zero-Shot 3D / Multi-Chain | **`0.546`** `[0.50, 0.59]` | `0.548` | **`0.546`** | `0.548` | `0.545` | `0.545` |
| **MINT-650M (3-State Hurdle)** | 3D Structure / Multi-Chain 3-State | **`0.484`** `[0.44, 0.53]` | `0.529` | **`0.518`** | `0.462` | `0.473` | `0.473` |
| **LogiCA (1D Logit Cross-Attn)** | 3-State Hurdle / Neural | **`0.548`** `[0.50, 0.59]` | `0.540` | **`0.530`** | `0.494` | `0.546` | `0.546` |
| **SaProt-650M (3D-Token ZS)** | Zero-Shot 3D / Multi-Chain | **`0.536`** `[0.49, 0.57]` | `0.562` | **`0.562`** | `0.510` | `0.541` | `0.497` |
| **PRODIGY+SASA (3D Energy ZS)** | Zero-Shot 3D / Multi-Chain | **`0.615`** `[0.58, 0.66]` | `0.603` | **`0.585`** | `0.605` | `0.624` | `0.545` |
| **ProteinMPNN (3D Complex ZS)** | Zero-Shot 3D / Multi-Chain | **`0.606`** `[0.56, 0.65]` | `0.565` | **`0.551`** | `0.659` | `0.621` | `0.588` |
| **AntiFold (3D Ab-Ag ZS)** | Zero-Shot 3D / Multi-Chain | **`0.571`** `[0.52, 0.62]` | `0.544` | **`0.531`** | `0.598` | `0.586` | `0.524` |
| **ESM-IF1 (3D Complex ZS)** | Zero-Shot 3D / Multi-Chain | **`0.619`** `[0.58, 0.66]` | `0.603` | **`0.597`** | `0.665` | `0.617` | `0.558` |
| **SaProt-650M (3-State Hurdle)** | 3D Structure / Multi-Chain 3-State | **`0.483`** `[0.44, 0.53]` | `0.510` | **`0.489`** | `0.458` | `0.494` | `0.483` |
| **ANTIPASTI (Normal-Mode 3D CNN)** | 3D Structure / Multi-Chain 3-State | **`0.635`** `[0.58, 0.69]` | `0.594` | **`0.568`** | `0.657` | `0.634` | `0.539` |
| **GearBind (3D Geometric GNN)** | 3D Structure / Multi-Chain 3-State | **`0.580`** `[0.52, 0.64]` | `0.533` | **`0.515`** | `0.656` | `0.609` | `0.485` |
| **WALLE-Affinity (3-State 3D Graph)** | 3D Structure / Multi-Chain 3-State | **`0.507`** `[0.47, 0.55]` | `0.534` | **`0.526`** | `0.527` | `0.505` | `0.497` |
| **Node-LogiCA (3D Logit Graph)** | 3D Structure / Multi-Chain 3-State | **`0.625`** `[0.59, 0.67]` | `0.601` | **`0.578`** | `0.667` | `0.626` | `0.541` |
| **Scalar pKd Ridge Regression** | Scalar Regression Control | **`0.544`** `[0.49, 0.59]` | `0.535` | **`0.520`** | `0.567` | `0.541` | `0.541` |
| **Scalar pKd MLP Regression** | Scalar Regression Control | **`0.517`** `[0.48, 0.55]` | `0.520` | **`0.523`** | `0.603` | `0.511` | `0.511` |
