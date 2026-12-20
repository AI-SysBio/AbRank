# Fixed development split

[Manuscript](../../manuscript/AbRank_manuscript.pdf) · [Aggregates](../json/unseen_ag_baselines.json) · [All settings](UNIFIED_31MODEL_MATRIX.md) · [Earlier results](https://github.com/AI-SysBio/AbRank/blob/6ccec6a2df7c868cc4df7898067abff7e0a4bc0b/results/UNSEEN_ANTIGEN_BASELINES.md)

The fixed joint holdout contains 556 Local comparisons and 454 Global comparisons. Five antigens meet the Local size criterion. Four support Sign and Ordinal AUC and three support Impact AUC. Six panels contain 320 of the 363 held-out candidates. The primary evaluation in Table 2 uses separate cluster holdouts.

The manuscript uses replayed fixed-split scores for Hybrid siamese, LogiCA-1D, GearBind and Node-LogiCA. Original scores remain in use for the other 26 predictors and the random reference. Earlier confidence intervals and additional diagnostics for these four models belong to the previous evaluation and are available in the [archived report](https://github.com/AI-SysBio/AbRank/blob/6ccec6a2df7c868cc4df7898067abff7e0a4bc0b/results/unseen_ag_baselines.json).

## Table S14 · Aggregation

SaProt three-state leads on macro Ordinal AUC. PRODIGY+SASA leads after pooling. The Spearman correlation between these rankings is 0.721 across 30 predictors. TSLP contributes 82.9% of the 556 Local comparisons.

| Predictor | Macro | Pooled | Pooled − macro |
| --- | ---: | ---: | ---: |
| Random Baseline | 0.500 | 0.500 | +0.000 |
| Biophys+AAC (Linear) | 0.605 | 0.529 | -0.075 |
| k-mer Dipeptide (Ridge) | 0.503 | 0.476 | -0.028 |
| ESMC-300M Cosine (Zero-Shot) | 0.396 | 0.413 | +0.017 |
| ESM2-150M (Zero-Shot) | 0.459 | 0.503 | +0.044 |
| AbLang2-Paired (Zero-Shot) | 0.486 | 0.523 | +0.036 |
| ESMC-300M (Zero-Shot) | 0.468 | 0.495 | +0.027 |
| ESMC+AbLang2 (Zero-Shot) | 0.493 | 0.503 | +0.010 |
| ESM2-150M (Binary Probe) | 0.574 | 0.505 | -0.069 |
| AbLang2-Paired (Binary Probe) | 0.446 | 0.370 | -0.076 |
| ESMC-300M (Raw-Diff Binary Probe) | 0.547 | 0.569 | +0.022 |
| ESMC-300M (Multi-Scale Binary) | 0.710 | 0.701 | -0.009 |
| ESMC+AbLang2+LLR (Two-Head Binary) | 0.682 | 0.611 | -0.071 |
| ESMC-300M (3-State Hurdle) | 0.711 | 0.733 | +0.021 |
| ESMC+AbLang2+LLR (3-State Hurdle) | 0.678 | 0.630 | -0.048 |
| ESMC+AbLang2+LLR (3-State XGBoost) | 0.667 | 0.587 | -0.080 |
| ESMC+AbLang2+LLR (3-State Bilinear) | 0.598 | 0.566 | -0.032 |
| ESMC+AbLang2+LLR (3-State Siamese) | 0.620 | 0.499 | -0.121 |
| MINT-650M (Multi-Chain ZS) | 0.555 | 0.530 | -0.024 |
| MINT-650M (3-State Hurdle) | 0.438 | 0.576 | +0.138 |
| LogiCA (1D Logit Cross-Attn) | 0.628 | 0.562 | -0.065 |
| SaProt-650M (3D-Token ZS) | 0.498 | 0.466 | -0.031 |
| PRODIGY+SASA (3D Energy ZS) | 0.633 | 0.760 | +0.127 |
| ProteinMPNN (3D Complex ZS) | 0.572 | 0.582 | +0.010 |
| AntiFold (3D Ab-Ag ZS) | 0.497 | 0.555 | +0.058 |
| ESM-IF1 (3D Complex ZS) | 0.461 | 0.605 | +0.144 |
| SaProt-650M (3-State Hurdle) | 0.754 | 0.641 | -0.112 |
| ANTIPASTI (Normal-Mode 3D CNN) | 0.667 | 0.714 | +0.048 |
| GearBind (3D Geometric GNN) | 0.634 | 0.671 | +0.036 |
| WALLE-Affinity (3-State 3D Graph) | 0.523 | 0.610 | +0.086 |
| Node-LogiCA (3D Logit Graph) | 0.660 | 0.739 | +0.078 |

## Table S16 · Fixed development scores

Local scores are macro-averages across eligible antigens. Panel AUC is the mean Top-Binder AUC. The last two columns use the development transfer evaluation. For the grouped comparisons in Tables 3 and S29 see the [transfer report](GROUPED_TRANSFER_31MODELS.md).

| Predictor | Sign | Impact | Ordinal | Panel AUC | Global | VHH | Cross-assay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Baseline | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Biophys+AAC (Linear) | 0.589 | 0.511 | 0.605 | 0.507 | 0.150 | 0.503 | 0.543 |
| k-mer Dipeptide (Ridge) | 0.467 | 0.593 | 0.503 | 0.559 | 0.231 | 0.428 | 0.528 |
| ESMC-300M Cosine (Zero-Shot) | 0.276 | 0.371 | 0.396 | 0.543 | 0.736 | 0.525 | 0.515 |
| ESM2-150M (Zero-Shot) | 0.433 | 0.475 | 0.459 | 0.455 | 0.792 | 0.527 | 0.499 |
| AbLang2-Paired (Zero-Shot) | 0.504 | 0.472 | 0.486 | 0.519 | 0.680 | 0.500 | 0.517 |
| ESMC-300M (Zero-Shot) | 0.384 | 0.488 | 0.468 | 0.472 | 0.768 | 0.558 | 0.531 |
| ESMC+AbLang2 (Zero-Shot) | 0.476 | 0.481 | 0.493 | 0.476 | 0.769 | 0.558 | 0.538 |
| ESM2-150M (Binary Probe) | 0.541 | 0.414 | 0.574 | 0.520 | 0.268 | 0.649 | 0.548 |
| AbLang2-Paired (Binary Probe) | 0.406 | 0.518 | 0.446 | 0.408 | 0.214 | 0.500 | 0.559 |
| ESMC-300M (Raw-Diff Binary Probe) | 0.532 | 0.407 | 0.547 | 0.578 | 0.219 | 0.464 | 0.460 |
| ESMC-300M (Multi-Scale Binary) | 0.798 | 0.596 | 0.710 | 0.611 | 0.202 | 0.414 | 0.480 |
| ESMC+AbLang2+LLR (Two-Head Binary) | 0.721 | 0.480 | 0.682 | 0.535 | 0.423 | 0.393 | 0.505 |
| ESMC-300M (3-State Hurdle) | 0.784 | 0.577 | 0.711 | 0.601 | 0.219 | 0.442 | 0.479 |
| ESMC+AbLang2+LLR (3-State Hurdle) | 0.722 | 0.492 | 0.678 | 0.525 | 0.423 | 0.435 | 0.481 |
| ESMC+AbLang2+LLR (3-State XGBoost) | 0.700 | 0.503 | 0.667 | 0.491 | 0.549 | 0.453 | 0.458 |
| ESMC+AbLang2+LLR (3-State Bilinear) | 0.661 | 0.527 | 0.598 | 0.542 | 0.185 | 0.502 | 0.498 |
| ESMC+AbLang2+LLR (3-State Siamese) | 0.647 | 0.515 | 0.620 | 0.560 | 0.457 | 0.545 | 0.490 |
| MINT-650M (Multi-Chain ZS) | 0.532 | 0.537 | 0.555 | 0.475 | 0.689 | 0.577 | 0.512 |
| MINT-650M (3-State Hurdle) | 0.404 | 0.424 | 0.438 | 0.549 | 0.109 | 0.536 | 0.468 |
| LogiCA (1D Logit Cross-Attn) | 0.651 | 0.576 | 0.628 | 0.543 | 0.823 | 0.558 | 0.652 |
| SaProt-650M (3D-Token ZS) | 0.461 | 0.485 | 0.498 | 0.430 | 0.777 | 0.541 | 0.541 |
| PRODIGY+SASA (3D Energy ZS) | 0.693 | 0.670 | 0.633 | 0.561 | 0.880 | 0.438 | 0.513 |
| ProteinMPNN (3D Complex ZS) | 0.594 | 0.530 | 0.572 | 0.480 | 0.461 | 0.485 | 0.540 |
| AntiFold (3D Ab-Ag ZS) | 0.532 | 0.396 | 0.497 | 0.472 | 0.769 | 0.540 | 0.465 |
| ESM-IF1 (3D Complex ZS) | 0.496 | 0.631 | 0.461 | 0.541 | 0.221 | 0.437 | 0.536 |
| SaProt-650M (3-State Hurdle) | 0.835 | 0.648 | 0.754 | 0.561 | 0.085 | 0.395 | 0.476 |
| ANTIPASTI (Normal-Mode 3D CNN) | 0.690 | 0.783 | 0.667 | 0.486 | 0.170 | 0.527 | 0.571 |
| GearBind (3D Geometric GNN) | 0.634 | 0.563 | 0.634 | 0.518 | 0.693 | 0.665 | 0.542 |
| WALLE-Affinity (3-State 3D Graph) | 0.542 | 0.599 | 0.523 | 0.511 | 0.400 | 0.527 | 0.495 |
| Node-LogiCA (3D Logit Graph) | 0.693 | 0.687 | 0.660 | 0.565 | 0.838 | 0.560 | 0.551 |

## Figure S5 · Panel Top-Binder AUC

| Panel | Candidates | AbLang2-Paired (Zero-Shot) | ESMC-300M (3-State Hurdle) | ANTIPASTI (Normal-Mode 3D CNN) | GearBind (3D Geometric GNN) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TSLP · IgDesign | 127 | 0.6244 | 0.6810 | 0.5854 | 0.5108 |
| IL23R · Kothiwal | 70 | 0.5807 | 0.6016 | 0.2318 | 0.4974 |
| LOX1 · Kothiwal | 53 | 0.4459 | 0.6212 | 0.3745 | 0.5216 |
| PDL1 · Kothiwal | 29 | 0.6607 | 0.3631 | 0.7500 | 0.4048 |
| HCMV_gB · SKEMPIv2 | 21 | 0.3382 | 0.7647 | 0.4559 | 0.8382 |
| DKK1 · Kothiwal | 20 | 0.4667 | 0.5733 | 0.5200 | 0.3333 |
| Macro mean | 320 | 0.5194 | 0.6008 | 0.4862 | 0.5177 |

## Table S17 · Edit distance and mutated partner

All columns report Ordinal AUC. The 583 fixed candidate comparisons form a separate set from the LOACO distant-pair diagnostic.

| Predictor | L1 | L2 | L3 | Candidate | Ab-Mut | Ag-Mut |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Baseline | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| Biophys+AAC (Linear) | 0.732 | 0.538 | 0.487 | 0.537 | 0.474 | 0.907 |
| k-mer Dipeptide (Ridge) | 0.501 | 0.547 | 0.395 | 0.520 | 0.491 | 0.586 |
| ESMC-300M Cosine (Zero-Shot) | 0.507 | 0.432 | 0.493 | 0.531 | 0.337 | 0.558 |
| ESM2-150M (Zero-Shot) | 0.479 | 0.515 | 0.363 | 0.501 | 0.464 | 0.472 |
| AbLang2-Paired (Zero-Shot) | 0.353 | 0.441 | 0.553 | 0.485 | 0.474 | 0.500 |
| ESMC-300M (Zero-Shot) | 0.396 | 0.452 | 0.560 | 0.515 | 0.445 | 0.502 |
| ESMC+AbLang2 (Zero-Shot) | 0.345 | 0.428 | 0.624 | 0.512 | 0.470 | 0.502 |
| ESM2-150M (Binary Probe) | 0.660 | 0.428 | 0.348 | 0.479 | 0.536 | 0.656 |
| AbLang2-Paired (Binary Probe) | 0.397 | 0.317 | 0.539 | 0.394 | 0.346 | 0.500 |
| ESMC-300M (Raw-Diff Binary Probe) | 0.636 | 0.549 | 0.517 | 0.464 | 0.658 | 0.447 |
| ESMC-300M (Multi-Scale Binary) | 0.647 | 0.690 | 0.533 | 0.475 | 0.610 | 0.871 |
| ESMC+AbLang2+LLR (Two-Head Binary) | 0.574 | 0.640 | 0.467 | 0.410 | 0.512 | 0.866 |
| ESMC-300M (3-State Hurdle) | 0.642 | 0.679 | 0.525 | 0.495 | 0.605 | 0.880 |
| ESMC+AbLang2+LLR (3-State Hurdle) | 0.608 | 0.643 | 0.490 | 0.426 | 0.498 | 0.872 |
| ESMC+AbLang2+LLR (3-State XGBoost) | 0.553 | 0.528 | 0.547 | 0.433 | 0.592 | 0.702 |
| ESMC+AbLang2+LLR (3-State Bilinear) | 0.631 | 0.510 | 0.566 | 0.463 | 0.591 | 0.585 |
| ESMC+AbLang2+LLR (3-State Siamese) | 0.669 | 0.455 | 0.414 | 0.431 | 0.491 | 0.765 |
| MINT-650M (Multi-Chain ZS) | 0.477 | 0.480 | 0.597 | 0.544 | 0.546 | 0.524 |
| MINT-650M (3-State Hurdle) | 0.707 | 0.580 | 0.371 | 0.559 | 0.535 | 0.368 |
| LogiCA (1D Logit Cross-Attn) | 0.603 | 0.529 | 0.462 | 0.496 | 0.636 | 0.613 |
| SaProt-650M (3D-Token ZS) | 0.248 | 0.386 | 0.524 | 0.565 | 0.455 | 0.500 |
| PRODIGY+SASA (3D Energy ZS) | 0.626 | 0.813 | 0.739 | 0.568 | 0.639 | 0.669 |
| ProteinMPNN (3D Complex ZS) | 0.663 | 0.690 | 0.568 | 0.464 | 0.490 | 0.763 |
| AntiFold (3D Ab-Ag ZS) | 0.437 | 0.548 | 0.639 | 0.551 | 0.491 | 0.494 |
| ESM-IF1 (3D Complex ZS) | 0.658 | 0.708 | 0.616 | 0.523 | 0.619 | 0.492 |
| SaProt-650M (3-State Hurdle) | 0.551 | 0.583 | 0.695 | 0.499 | 0.627 | 0.910 |
| ANTIPASTI (Normal-Mode 3D CNN) | 0.702 | 0.738 | 0.687 | 0.549 | 0.574 | 0.851 |
| GearBind (3D Geometric GNN) | 0.797 | 0.717 | 0.520 | 0.485 | 0.586 | 0.802 |
| WALLE-Affinity (3-State 3D Graph) | 0.555 | 0.673 | 0.436 | 0.446 | 0.383 | 0.682 |
| Node-LogiCA (3D Logit Graph) | 0.845 | 0.779 | 0.676 | 0.594 | 0.568 | 0.896 |
