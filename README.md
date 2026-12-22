# AbRank: A Benchmark for Generalizable Antibody–Antigen Binding Prediction

[![Zenodo DOI 10.5281/zenodo.25510667](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25510667-1682D4)](https://doi.org/10.5281/zenodo.25510667)
[![Manuscript and supplement (PDF)](https://img.shields.io/badge/Manuscript-PDF-d9534f)](manuscript/AbRank_manuscript.pdf)
[![Code license MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Python 3.10 or later](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)<br>
[![AbRank data v7 on Kaggle](https://img.shields.io/badge/Kaggle-abrank-55B6F2)](https://www.kaggle.com/datasets/aurlienplissier/abrank/versions/7)
[![Co-folded structures v1 on Kaggle](https://img.shields.io/badge/Kaggle-abrank--cofolded--3d-55B6F2)](https://www.kaggle.com/datasets/aurlienplissier/abrank-cofolded-3d/versions/1)
[![AI-SysBio/Abrank on Hugging Face](https://img.shields.io/badge/HuggingFace-AI--SysBio%2FAbrank-FFD54F)](https://huggingface.co/AI-SysBio/Abrank)

AbRank brings together **430,636 measurements from 24 resources**, covering **192 antigen groups** and **851 parental scaffolds**. The paired-chain affinity subset contains 120,721 measurements. Of the antigen groups, 47 have at least five core measurements. The 47 experimental scaffolds in Track 1B are a separate count.

![AbRank graphical abstract showing the three tasks and experimental coverage](results/figures/fig1_overview.png)

## Three benchmark tasks

| Task and track | Evaluation cohort | Evaluation suite |
| --- | --- | --- |
| 1A · Affinity maturation | 12,267 Local pairs. The 22 clusters with at least five pairs contain 12,257. Ordinal and Sign AUC have support in 20 clusters, Impact AUC in 19. | `maturation` |
| 1B · Matched structural inputs | 9,220 Local pairs in 19 clusters. Sign and Ordinal AUC cover 9,105 pairs in 18 clusters. | `maturation` (cohort filter required) |
| 2A · General screening | 1,237 candidates in 25 panels with a 20% budget. A separate diagnostic scores 3,210 of 3,211 distant pairs across 19 clusters. | `discovery` |
| 2B · Design verification | 1,354 assayed designs with 20 selection panels. The matched comparison uses 351 designs with 12 selection panels. Some candidates also occur in 2A. | `generative` |
| 3 · Transfer across formats and assays | Nanobody affinity, ELISA, SKEMPI and AbDesign ΔΔG, DMS, neutralization and escape. | `transfer` (partial coverage) |

The Local inventory includes 47 experimentally resolved parental scaffolds. Track 1B selects whole clusters. Of the 9,105 pairs contributing to directional ranking, 30 have only unbound inputs. The [release notes](docs/release.md) explain eligibility, panel ties and the distinction between the fixed development split and the main cross-validation results.

## Getting started

### Compare published models

Run these commands from the repository root with Python 3.10 or later. The comparison script reads stored results for the [models listed below](#model-directory). It needs no installation or data download.

```bash
python scripts/compare_models.py --list-models
python scripts/compare_models.py --task 1A --models logica_1d protein_mpnn_zs
python scripts/compare_models.py --task 1B --models protein_mpnn_zs gearbind_3d
python scripts/compare_models.py --task 2A --models gearbind_3d node_logica_3d
python scripts/compare_models.py --task 2B --models logica_1d gearbind_3d
python scripts/compare_models.py --task 3  --models logica_1d hybrid_bilinear
```

Omit `--models` to show all applicable models for a task. The output is tab-separated. `NA` marks unavailable comparisons. For example, the Track 2B command reports both models on the **351 matched designs**. Of these two models, only LogiCA-1D covers all 1,354 designs.

### Evaluate your own predictions

Install AbRank and unpack [Kaggle v7](https://www.kaggle.com/datasets/aurlienplissier/abrank/versions/7) into `data/benchmark/` so it contains `assays_kd.tsv` and `splits/`. You can also pass `--data-dir` to point to an existing copy.

```bash
python -m pip install -e .
```

The evaluator scores one model’s predictions per run. Replace the example paths below with your own TSV files.

- **Pointwise** files have columns `AbAgID` and `pred_score`. Higher scores rank first. Use this format for screening and panel metrics.
- **Pairwise** files have columns `pair_id` and `pred_diff` (first score minus second). Use the pair IDs from the corresponding split files.

```bash
# Task 1 · Local pairs across the train, validation and test partitions
python -m abrank.evaluate --suite maturation --preds predictions/logica_pairs.tsv --out results/development/logica_1a.json

# Task 2A · General screening
python -m abrank.evaluate --suite discovery --preds predictions/gearbind_scores.tsv --out results/development/gearbind_2a.json

# Task 2B · Design verification
python -m abrank.evaluate --suite generative --preds predictions/logica_designs.tsv --out results/development/logica_2b.json

# Task 3 · Transfer across assays and formats
python -m abrank.evaluate --suite transfer --preds predictions/hybrid_pairs.tsv --out results/development/hybrid_transfer.json
```

For learned models, use held-out predictions for each fold. Check coverage before comparing models. The maturation suite pools Local pairs, and `--track wt-3d` alone does not select the matched Track 1B cohort. Missing predictions can change the evaluated panels or pairs. The transfer suite reports up to three groups, while the paper compares seven targets. See the [evaluation notes](docs/release.md) for the paper protocols.

The [development guide](docs/development.md#development-scripts-and-model-resources) covers prerequisites for the baseline scripts, including [local ranking and screening](scripts/12_run_loaco_and_structure_ablation.py) and [design verification](scripts/18_run_generative_binder_benchmark.py). The [data notebook](notebooks/abrank_v2_quickstart.ipynb) and [structure notebook](notebooks/abrank_cofolded_3d_quickstart.ipynb) describe the inputs.

## Model directory

The benchmark includes **20 sequence predictors**, **10 structural predictors** and a **random reference**. Track 1B compares the ten structural predictors. ZS means zero-shot.

| Model | Input | Evaluation | ID for `--models` |
| --- | --- | --- | --- |
| Random Baseline | — | Reference | `random` |
| Biophys+AAC (Linear) | Sequence | Supervised | `biophys_aac` |
| k-mer Dipeptide (Ridge) | Sequence | Supervised | `kmer_ridge` |
| ESMC-300M Cosine (Zero-Shot) | Sequence | Zero-shot | `esmc_cosine_zs` |
| ESM2-150M (Zero-Shot) | Sequence | Zero-shot | `esm2_150m_zs` |
| AbLang2-Paired (Zero-Shot) | Sequence | Zero-shot | `ablang2_zs` |
| ESMC-300M (Zero-Shot) | Sequence | Zero-shot | `esmc_300m_zs` |
| ESMC+AbLang2 (Zero-Shot) | Sequence | Zero-shot | `esmc_ablang2_zs` |
| ESM2-150M (Binary Probe) | Sequence | Supervised | `esm2_150m_bin` |
| AbLang2-Paired (Binary Probe) | Sequence | Supervised | `ablang2_bin` |
| ESMC-300M (Raw-Diff Binary Probe) | Sequence | Supervised | `esmc_raw_bin` |
| ESMC-300M (Multi-Scale Binary) | Sequence | Supervised | `esmc_ms_bin` |
| ESMC+AbLang2+LLR (Two-Head Binary) | Sequence | Supervised | `hybrid_twohead_bin` |
| ESMC-300M (3-State Hurdle) | Sequence | Supervised | `esmc_3state_hurdle` |
| ESMC+AbLang2+LLR (3-State Hurdle) | Sequence | Supervised | `hybrid_3state_hurdle` |
| ESMC+AbLang2+LLR (3-State XGBoost) | Sequence | Supervised | `hybrid_xgboost` |
| ESMC+AbLang2+LLR (3-State Bilinear) | Sequence | Supervised | `hybrid_bilinear` |
| ESMC+AbLang2+LLR (3-State Siamese) | Sequence | Supervised | `hybrid_siamese` |
| MINT-650M (Multi-Chain ZS) | Sequence | Zero-shot | `mint_650m_zs` |
| MINT-650M (3-State Hurdle) | Sequence | Supervised | `mint_650m_3state` |
| LogiCA (1D Logit Cross-Attn) | Sequence | Supervised | `logica_1d` |
| SaProt-650M (3D-Token ZS) | 3D structure | Zero-shot | `saprot_650m_zs` |
| PRODIGY+SASA (3D Energy ZS) | 3D structure | Zero-shot | `prodigy_sasa_zs` |
| ProteinMPNN (3D Complex ZS) | 3D structure | Zero-shot | `protein_mpnn_zs` |
| AntiFold (3D Ab-Ag ZS) | 3D structure | Zero-shot | `antifold_zs` |
| ESM-IF1 (3D Complex ZS) | 3D structure | Zero-shot | `esm_if1_zs` |
| SaProt-650M (3-State Hurdle) | 3D structure | Supervised | `saprot_650m_3state` |
| ANTIPASTI (Normal-Mode 3D CNN) | 3D structure | Supervised | `antipasti_3d` |
| GearBind (3D Geometric GNN) | 3D structure | Supervised | `gearbind_3d` |
| WALLE-Affinity (3-State 3D Graph) | 3D structure | Supervised | `walle_affinity_3d` |
| Node-LogiCA (3D Logit Graph) | 3D structure | Supervised | `node_logica_3d` |

The [evaluation report](results/reports/LOACO_EVALUATION.md) also includes two scalar pKd regression controls, Ridge and MLP. These have no `--models` IDs.

## Main findings

Model rankings depend on how closely the test antibodies and antigens resemble those seen during training. A predictor that ranks mutations well within a single antibody family can perform near chance when screening a diverse panel. Across assays, the benefit of starting from affinity data varies with the target readout.

See the [benchmark tables](results/README.md) and [full model comparison](results/reports/UNIFIED_31MODEL_MATRIX.md). Run `python scripts/verify_release.py` to check the published aggregates and file hashes.

## Citation and licensing

Aurelien Pelissier, Chu'nan Liu, Akshay Nuthanapati, Yanjun Shao, Lilian Denzler, Andrew C.R. Martin, Brooks Paige and María R. Martínez. *AbRank: A Benchmark for Generalizable Antibody–Antigen Binding Prediction*. Zenodo preprint, 2026. [doi:10.5281/zenodo.25510667](https://doi.org/10.5281/zenodo.25510667). [Citation metadata](CITATION.cff).

The preprint is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kaggle lists CC BY-NC-SA 4.0 for AbRank data contributions. Each source retains its own terms. The MIT license applies to the software. See [LICENSE](LICENSE) and the source terms in Supplementary Table S36.

[Release manifest](metadata/release.json) · [Assay counts](data/benchmark/BENCHMARK_SUMMARY.md) · [Data sources](metadata/sources_manifest.yaml) · [Previous release](https://github.com/AI-SysBio/AbRank/tree/e02e3f91275eeb0ef5c167e7af81bbfdc280e6e0)
