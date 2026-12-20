# Reference results

[Manuscript](../manuscript/AbRank_manuscript.pdf) · [Table values](paper_tables.json) · [Reproducibility notes](../docs/release.md) · [Earlier analyses](https://github.com/AI-SysBio/AbRank/tree/6ccec6a2df7c868cc4df7898067abff7e0a4bc0b/results/historical)

[Reports](reports/) · [Machine-readable results](json/) · [Fixed split](reports/UNSEEN_ANTIGEN_BASELINES.md) · [Figure S12 correlations](reports/UNIFIED_31MODEL_MATRIX.md#3-cross-task-rank-correlations)

The fixed development split uses the four replayed evaluations described in the [release notes](../docs/release.md). Tables 2 and 3 use independent evaluations.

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

Direct and target-only columns report median macro Ordinal AUC across matched trainable predictors. The final column uses the smaller set with a matched adapter. The denominator includes ties. See the [release notes](../docs/release.md) for the margins used by the public splits.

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

The [unified matrix](reports/UNIFIED_31MODEL_MATRIX.md) lists 20 sequence predictors, ten structural predictors and a random reference. The scalar pKd Ridge and MLP regressors are additional controls. Each report has an accompanying JSON file. The [machine-readable matrix](json/unified_31model_matrix.json) lists applicability across analyses.

| Analysis | Entries | Reports |
| --- | --- | --- |
| Development split and exposure | 31 or 30 without random | [Fixed split](reports/UNSEEN_ANTIGEN_BASELINES.md) ([JSON](json/unseen_ag_baselines.json)), [five splits](reports/LEAKAGE_LADDER.md) ([JSON](json/leakage_ladder.json)), [matched test](reports/MATCHED_CONTAMINATION_STATS.md) ([JSON](json/matched_contamination_stats.json)) |
| 1A and 2A | 31 plus controls where reported | [LOACO and screening](reports/LOACO_EVALUATION.md) ([JSON](json/loaco_evaluation.json)), [sensitivity](reports/THREE_STATE_VALIDATION.md) ([JSON](json/three_state_validation.json)), [region](reports/CDR_CONTACT_HOTSPOT_ANALYSIS.md) ([JSON](json/cdr_contact_hotspot_analysis.json)), [mutation side](reports/PARATOPE_VS_EPITOPE_MUTATIONS.md) ([JSON](json/paratope_vs_epitope_mutations.json)) |
| 1B and structural diagnostics | 10 structural predictors | [Bound and unbound](reports/LOACO_EVALUATION.md) ([JSON](json/loaco_evaluation.json)), [perturbations](reports/STRUCTURE_NOISE_SENSITIVITY.md) ([JSON](json/structure_noise_sensitivity.json)), [co-folding](reports/COFOLDING_BENCHMARK_EVALUATION.md) ([JSON](json/cofolding_all_methods_evaluation.json)) |
| 2B | 21 full, 31 matched, plus controls | [Design cohorts](reports/GENERATIVE_BINDER_BENCHMARK.md) ([JSON](json/generative_binder_benchmark.json)) |
| 3 | 31 or 21 direct, 19 or 14 target-only, 8 or 4 matched adapters | [Seven grouped comparisons](reports/GROUPED_TRANSFER_31MODELS.md) ([JSON](json/grouped_transfer_31models.json)) |

## Main figures

[1. Sampling](figures/AbRank_Fig1_sampling.pdf) · [2. Split sensitivity](figures/AbRank_Fig2_split_sensitivity.pdf) · [3. Structural inputs](figures/AbRank_Fig3_structural_inputs.pdf) · [4. Cross-task agreement](figures/AbRank_Fig4_model_scatter.pdf)
