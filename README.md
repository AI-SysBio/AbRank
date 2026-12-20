# AbRank: A Benchmark for Generalizable Antibody–Antigen Binding Prediction

[Manuscript and supplement](manuscript/AbRank_manuscript.pdf) · [Reference results](results/README.md) · [Kaggle data v7](https://www.kaggle.com/datasets/aurlienplissier/abrank/versions/7) · [Co-folded structures v1](https://www.kaggle.com/datasets/aurlienplissier/abrank-cofolded-3d/versions/1)

AbRank brings together **430,636 measurements from 24 resources**, covering **192 antigen groups** and **851 parental scaffolds**. The paired-chain affinity subset contains 120,721 measurements. Of the antigen groups, 47 have at least five core measurements. The 47 experimental scaffolds in Track 1B are a separate count.

![AbRank graphical abstract showing the three tasks and experimental coverage](results/figures/fig1_overview.png)

> **Release note on Table S5.** Several assay margins printed in the supplement differ from the released labels. See the [readout audit](docs/release.md) before comparing transfer scores. This snapshot preserves the measured data and the reported scores.

## Three benchmark tasks

| Task and track | Evaluation cohort | Existing CLI suite |
| --- | --- | --- |
| 1A · Affinity maturation | 12,267 Local pairs. The 22 clusters with at least five pairs contain 12,257. Ordinal and Sign AUC have support in 20 clusters, Impact AUC in 19. | `maturation` |
| 1B · Matched structural inputs | Bound and unbound inputs for the same 47 wild-type scaffolds across 19 clusters, 18 with directional support. | `maturation` (see limitations below) |
| 2A · General screening | 1,237 candidates in 25 panels with a 20% budget. The 3,211 distant pairs in 19 clusters form a separate analysis. | `discovery` |
| 2B · Design verification | 1,354 assayed designs with 20 selection panels. The matched comparison uses 351 designs with 12 selection panels. Some candidates also occur in 2A. | `generative` |
| 3 · Transfer across formats and assays | Nanobody affinity, ELISA, SKEMPI and AbDesign ΔΔG, DMS, neutralization and escape. | `transfer` (partial coverage) |

## Getting started

From a checkout of this repository, run the following with Python 3.10 or later. No data download, accelerator or credentials are required.

```bash
python scripts/verify_release.py
```

This checks the paper tables against the stored aggregate results and verifies the files in the release manifest. It does not train predictors or recompute AUC from individual predictions.

For the data inventory, see the [quickstart notebook](notebooks/abrank_v2_quickstart.ipynb) and the [structural companion notebook](notebooks/abrank_cofolded_3d_quickstart.ipynb). The [original development guide](docs/development.md) covers installation, data preparation, the evaluation CLI and baseline resources.

## Dataset construction and evaluation

The fixed development test set contains 556 Local and 454 Global pairs. The paper uses leave-one-antigen-cluster-out (LOACO) evaluation for the main affinity comparisons, holding out antigen clusters and excluding related antibody lineages from training. In Task 3, folds are grouped by antigen cluster, antigen group or antibody lineage, depending on the readout. Nanobody evaluation uses 520 within-antigen pairs after excluding 293 Global pairs, before metric-specific filters.

The Local inventory contains 6,841 neutral and 5,426 impactful pairs. Balancing the orientation of impactful pairs controls how often the stronger binder appears first. It does not equalize the three class counts.

The suite names are compatibility aliases. The CLI pools Local pairs across partitions for both maturation options. Selecting `wt-3d` alone does not enforce Track 1B. The screening and design scorers can change cohort membership when predictions are missing, and the transfer command returns only three grouped outputs. Use these commands for exploratory scoring. A paper comparison requires the same members and out-of-fold predictions for learned models.

See [cohort membership and limitations](docs/release.md), [assay counts](data/benchmark/BENCHMARK_SUMMARY.md) and [source provenance](metadata/sources_manifest.yaml).

## Reference results

ProteinMPNN's Ordinal AUC is **0.616** with available parental inputs (1A) and **0.632** with bound versus **0.529** with unbound inputs on the matched cohort (1B). GearBind's **0.573** is Top-Binder AUC for general screening. Its **0.639** is Ordinal AUC on 351 matched designs. These metrics answer different questions.

On 3,032 fixed test pairs, changing training exposure reverses 132 of 435 predictor comparisons (30.3%). ProteinMPNN moves from rank 20 to rank 3 while scoring 0.580 in both settings. In the separate five-split analysis, WALLE-Affinity changes from 0.902 to 0.554.

[Main tables and coverage](results/README.md) · [All 30 predictors and random reference](results/UNIFIED_31MODEL_MATRIX.md) · [Model resources](docs/development.md)

## Citation and licensing

Aurelien Pelissier, Chu'nan Liu, Akshay Nuthanapati, Yanjun Shao, Lilian Denzler, Andrew C.R. Martin, Brooks Paige and María R. Martínez. *AbRank: A Benchmark for Generalizable Antibody–Antigen Binding Prediction*. Preprint, 2026. [Citation metadata](CITATION.cff).

Kaggle lists CC BY-NC-SA 4.0 for AbRank data contributions. Each source retains its own terms. The MIT license applies to the software. See [LICENSE](LICENSE) and the source terms in Supplementary Table S36.

The [release manifest](metadata/release.json) identifies the paper and data versions. The [previous snapshot](https://github.com/AI-SysBio/AbRank/tree/cb4d74127d89942cf240814c192c227c1fadaa42) preserves the earlier paper, reports and figures.
