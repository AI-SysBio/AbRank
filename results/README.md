# Reference results

[Manuscript](../manuscript/AbRank_manuscript.pdf) · [Table values](paper_tables.json) · [Release audit](../docs/release.md) · [Earlier analyses](historical/)

## Table 2. Affinity maturation and candidate selection

Track 1A reports macro Ordinal AUC with a 95% interval. Track 2A uses 25 general panels. Track 2B uses 351 matched designs. Top is Top-Binder AUC. Precision uses a 20% selection budget. Regret measures the difference in pKd between the best measured and best selected candidate, so lower values are better.

| Predictor | 1A Ordinal [95% CI] | 2A Top | 2A P@20% | 2A regret | 2B Ordinal | 2B P@20% | 2B regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random reference | .500 | .500 | .214 | .607 | .500 | .207 | .561 |
| Scalar Ridge | .473 [.41, .54] | .528 | .317 | .607 | .467 | .141 | .655 |
| Biophys+AAC | .483 [.42, .55] | .473 | .222 | .514 | .644 | .131 | .577 |
| ESMC cosine (ZS) | .495 [.43, .56] | .547 | .284 | .521 | .566 | .332 | .261 |
| ESM2 binary | .445 [.38, .51] | .507 | .274 | .521 | .681 | .208 | .508 |
| MINT three-state | .501 [.44, .56] | .515 | .232 | .709 | .685 | .240 | .536 |
| PRODIGY+SASA | .562 [.48, .63] | .538 | .252 | .640 | .546 | .216 | .463 |
| ProteinMPNN | .616 [.55, .67] | .550 | .212 | .522 | .527 | .209 | .609 |
| AntiFold | .503 [.45, .56] | .494 | .215 | .402 | .589 | .257 | .252 |
| ESM-IF1 | .574 [.49, .65] | .559 | .278 | .643 | .492 | .308 | .445 |
| GearBind | .552 [.47, .63] | .573 | .272 | .733 | .639 | .247 | .489 |
| Node-LogiCA | .583 [.51, .65] | .525 | .231 | .629 | .524 | .212 | .513 |

## Table 3. Transfer across formats and assays

Direct and target-only columns report median macro Ordinal AUC across matched trainable predictors. The final column uses the smaller set with a matched adapter. The denominator includes ties. See the [readout audit](../docs/release.md) for the margins used by the public splits.

| Target | Antigens | Direct | Target-only | Target-only > direct | Adapted > target-only |
| --- | ---: | ---: | ---: | ---: | ---: |
| VHH Nanobody KD | 11 | .566 | .421 | 3/19 | 0/8 |
| ELISA (AbDesign) | 7 | .521 | .632 | 14/19 | 3/8 |
| ΔΔG (SKEMPI 2.0) | 15 | .501 | .579 | 18/19 | 5/8 |
| ΔΔG (AbDesign) | 11 | .571 | .640 | 19/19 | 8/8 |
| Interface DMS (AbAgym) | 11 | .517 | .507 | 3/19 | 3/8 |
| Viral IC50 Neutralization | 2 | .450 | .637 | 14/14 | 2/4 |
| SARS-CoV-2 RBD Escape | 1 | .497 | .826 | 13/14 | 1/4 |

## Coverage in Supplementary Table S10

The [unified matrix](UNIFIED_31MODEL_MATRIX.md) lists 20 sequence predictors, ten structural predictors and a random reference. The scalar pKd Ridge and MLP regressors are additional controls. Each report has an accompanying JSON file. The [machine-readable matrix](unified_31model_matrix.json) lists applicability across analyses.

| Analysis | Entries | Reports |
| --- | --- | --- |
| Development split and exposure | 31 or 30 without random | [Fixed split](UNSEEN_ANTIGEN_BASELINES.md), [five splits](LEAKAGE_LADDER.md), [matched test](MATCHED_CONTAMINATION_STATS.md) |
| 1A and 2A | 31 plus controls where reported | [LOACO and screening](LOACO_EVALUATION.md), [sensitivity](THREE_STATE_VALIDATION.md), [region](CDR_CONTACT_HOTSPOT_ANALYSIS.md), [mutation side](PARATOPE_VS_EPITOPE_MUTATIONS.md) |
| 1B and structural diagnostics | 10 structural predictors | [Bound and unbound](LOACO_EVALUATION.md), [perturbations](STRUCTURE_NOISE_SENSITIVITY.md), [co-folding](COFOLDING_BENCHMARK_EVALUATION.md) |
| 2B | 21 full, 31 matched, plus controls | [Design cohorts](GENERATIVE_BINDER_BENCHMARK.md) |
| 3 | 31 or 21 direct, 19 or 14 target-only, 8 or 4 matched adapters | [Seven grouped comparisons](GROUPED_TRANSFER_31MODELS.md) |

## Main figures

[1. Sampling](figures/AbRank_Fig1_sampling.pdf) · [2. Split sensitivity](figures/AbRank_Fig2_split_sensitivity.pdf) · [3. Structural inputs](figures/AbRank_Fig3_structural_inputs.pdf) · [4. Cross-task agreement](figures/AbRank_Fig4_model_scatter.pdf)
