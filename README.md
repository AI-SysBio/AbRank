# AbRank: A Benchmark for Generalizable Antibody–Antigen Binding Prediction

[![Zenodo DOI 10.5281/zenodo.25510667](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25510667-1682D4)](https://doi.org/10.5281/zenodo.25510667)
[![Manuscript and supplement (PDF)](https://img.shields.io/badge/Manuscript-PDF-d9534f)](manuscript/AbRank_manuscript.pdf)
[![Code license MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Python 3.10 or later](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml)<br>
[![AbRank data v7 on Kaggle](https://img.shields.io/badge/Kaggle-abrank-55B6F2)](https://www.kaggle.com/datasets/aurlienplissier/abrank/versions/7)
[![Co-folded structures v1 on Kaggle](https://img.shields.io/badge/Kaggle-abrank--cofolded--3d-55B6F2)](https://www.kaggle.com/datasets/aurlienplissier/abrank-cofolded-3d/versions/1)
[![AI-SysBio/Abrank on Hugging Face](https://img.shields.io/badge/HuggingFace-AI--SysBio%2FAbrank-FFD54F)](https://huggingface.co/AI-SysBio/Abrank)

[Graphical abstract (PDF)](results/figures/AbRank_overview.pdf) · [Reference results](results/README.md) · [Reproducibility notes](docs/release.md)

AbRank brings together **430,636 measurements from 24 resources**, covering **192 antigen groups** and **851 parental scaffolds**. The paired-chain affinity subset contains 120,721 measurements. Of the antigen groups, 47 have at least five core measurements. The 47 experimental scaffolds in Track 1B are a separate count.

![AbRank graphical abstract showing the three tasks and experimental coverage](results/figures/fig1_overview.png)

## Three benchmark tasks

| Task and track | Evaluation cohort | Existing CLI suite |
| --- | --- | --- |
| 1A · Affinity maturation | 12,267 Local pairs. The 22 clusters with at least five pairs contain 12,257. Ordinal and Sign AUC have support in 20 clusters, Impact AUC in 19. | `maturation` |
| 1B · Matched structural inputs | 9,220 Local pairs in 19 clusters. Sign and Ordinal AUC cover 9,105 pairs in 18 clusters. | `maturation` (see release notes) |
| 2A · General screening | 1,237 candidates in 25 panels with a 20% budget. A separate diagnostic scores 3,210 of 3,211 distant pairs across 19 clusters. | `discovery` |
| 2B · Design verification | 1,354 assayed designs with 20 selection panels. The matched comparison uses 351 designs with 12 selection panels. Some candidates also occur in 2A. | `generative` |
| 3 · Transfer across formats and assays | Nanobody affinity, ELISA, SKEMPI and AbDesign ΔΔG, DMS, neutralization and escape. | `transfer` (partial coverage) |

The Local inventory includes 47 experimentally resolved parental scaffolds. Track 1B selects whole clusters. Of the 9,105 pairs contributing to directional ranking, 30 have only unbound inputs. The [release notes](docs/release.md) explain eligibility, panel ties and the distinction between the fixed development split and the main cross-validation results.

## Getting started

From a checkout of this repository, run the following with Python 3.10 or later. No data download, accelerator or credentials are required.

```bash
python scripts/verify_release.py
```

This checks Tables 2, 3 and S29 and the fixed-split results against the stored aggregate results and verifies the files in the release manifest. It does not train predictors or recompute AUC from individual predictions.

For the data inventory, see the [quickstart notebook](notebooks/abrank_v2_quickstart.ipynb) and the [structural companion notebook](notebooks/abrank_cofolded_3d_quickstart.ipynb). The [development guide](docs/development.md) covers installation, data preparation, the evaluation CLI and baseline resources.

For installation in a Python environment, use `python -m pip install -e ".[dev,kaggle]"`. Dependency groups are defined in [pyproject.toml](pyproject.toml).

## Reference results

ProteinMPNN's Ordinal AUC is **0.616** with available parental inputs (1A) and **0.632** with bound versus **0.529** with unbound inputs on the matched cohort (1B). GearBind's **0.573** is Top-Binder AUC for general screening. Its **0.639** is Ordinal AUC on 351 matched designs. These metrics answer different questions.

On 3,032 fixed test pairs, changing training exposure reverses 132 of 435 predictor comparisons (30.3%). ProteinMPNN moves from rank 20 to rank 3 while scoring 0.580 in both settings. In the separate five-split analysis, WALLE-Affinity changes from 0.902 to 0.554.

[Table 3 and Supplementary Table S29](results/README.md#table-3-transfer-across-formats-and-assays) compare direct transfer, target-only training and adaptation. For neutralization, all four matched predictors improve on direct transfer with adaptation, but only two improve on target-only training. Run `python scripts/verify_release.py --print-transfer-tables` to reconstruct both tables from the grouped scores.

[Main tables and coverage](results/README.md) · [All 30 predictors and random reference](results/reports/UNIFIED_31MODEL_MATRIX.md) · [Model resources](docs/development.md)

## Citation and licensing

Aurelien Pelissier, Chu'nan Liu, Akshay Nuthanapati, Yanjun Shao, Lilian Denzler, Andrew C.R. Martin, Brooks Paige and María R. Martínez. *AbRank: A Benchmark for Generalizable Antibody–Antigen Binding Prediction*. Zenodo preprint, 2026. [doi:10.5281/zenodo.25510667](https://doi.org/10.5281/zenodo.25510667). [Citation metadata](CITATION.cff).

The preprint is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kaggle lists CC BY-NC-SA 4.0 for AbRank data contributions. Each source retains its own terms. The MIT license applies to the software. See [LICENSE](LICENSE) and the source terms in Supplementary Table S36.

[Release manifest](metadata/release.json) · [Assay counts](data/benchmark/BENCHMARK_SUMMARY.md) · [Data sources](metadata/sources_manifest.yaml) · [Previous release](https://github.com/AI-SysBio/AbRank/tree/e02e3f91275eeb0ef5c167e7af81bbfdc280e6e0)
