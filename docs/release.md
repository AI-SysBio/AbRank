# Reproducing the AbRank tables

The [59-page manuscript](../manuscript/AbRank_manuscript.pdf) corresponds to source revision `649a5af`. The [release manifest](../metadata/release.json) records aggregate provenance and checksums. The paper used [AbRank v7](https://www.kaggle.com/datasets/aurlienplissier/abrank/versions/7) and [co-folded structures v1](https://www.kaggle.com/datasets/aurlienplissier/abrank-cofolded-3d/versions/1).

## Data licensing

[AbRank v8](https://www.kaggle.com/datasets/aurlienplissier/abrank/versions/8) updates the license information in `metadata/croissant.json` and `metadata/kaggle-dataset-metadata.json`. The other 1,862 files are identical to v7. The co-folded structures retain their original files and version number.

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) applies to the preprint and to the authors’ rights in the original AbRank compilation, annotations and documentation. The [code](../LICENSE) remains under MIT. The data license described in the manuscript reflects the earlier release.

Third-party materials retain their [source terms](../metadata/sources_manifest.yaml). These include research-only or noncommercial restrictions for IgDesign, Kothiwal, OVA and AbDesign. The [AlphaFold 3 output terms](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md) apply to AF3 predictions in both the raw and standardized archives.

## Which evaluation to use

The fixed development test set contains 556 Local and 454 Global pairs. The paper uses leave-one-antigen-cluster-out (LOACO) evaluation for the main affinity comparisons, holding out antigen clusters and excluding related antibody lineages from training. In Task 3, folds are grouped by antigen cluster, antigen group or antibody lineage, depending on the readout. Nanobody evaluation uses 520 within-antigen pairs after excluding 293 Global pairs, before metric-specific filters.

Tables 2 and 3 use the primary evaluations. For the [fixed development split](../results/reports/UNSEEN_ANTIGEN_BASELINES.md), Tables S14, S16, S17 and S35 incorporate replayed results for Hybrid siamese, LogiCA-1D, GearBind and Node-LogiCA. The remaining 26 predictors and random reference retain the original results. Fixed macro and pooled rankings have Spearman correlation 0.721 across 30 predictors. The LOACO value is 0.229. Figure S5 uses the revised GearBind panel mean of 0.518. Figure S12 uses all 17 evaluations in the [matrix](../results/json/unified_31model_matrix.json).

## Reconstructing Tables 3 and S29

Run `python scripts/verify_release.py --print-transfer-tables` from the repository root to print both tables as JSON. The command reads only the [grouped transfer scores](../results/json/grouped_transfer_31models.json). Running the verifier without options compares the output, including the column labels, with [paper_tables.json](../results/paper_tables.json).

For each target, pair each applicable ` (KD-Init Adapter)` entry with the direct and target-only entries of the same name after removing that suffix. This gives eight matched predictors, or four for neutralization and escape. Table 3 uses this set throughout. Table S29 also reports the direct and target-only comparison across all 19 eligible trainable predictors, or 14 for neutralization and escape.

Use the antigen-macro Ordinal AUCs at the three-decimal precision of Tables S30 and S31. Compute each adapted minus target-only difference before taking the median. Round median midpoints to three decimals with ties away from zero. Count only strict improvements and retain tied predictors in the denominator.

## Cohorts and denominators

| Evaluation | Inventory and scoring |
| --- | --- |
| [1A · Local](../metadata/cohorts/1a_local.tsv) | 12,267 pairs, including 5,426 impactful and 6,841 neutral. The 22 clusters with at least five pairs contain 12,257. Sign and Ordinal AUC use 12,115 pairs in 20 clusters. Impact AUC uses 19 clusters. |
| [1B · Matched inputs](../metadata/cohorts/1b_scaffolds.tsv) | The Local inventory includes 47 experimentally resolved parental scaffolds. Track 1B selects whole clusters. Of the 9,105 pairs contributing to directional ranking, 30 have only unbound inputs. Requiring resolved inputs for at least half the pairs in each eligible cluster retains 9,220 pairs in 19 clusters. Of these, 18 support directional ranking. The noise analysis includes an additional two-pair cluster with only one impactful example. |
| Distant comparison | The inventory contains 3,211 of 5,166 distant pairs. Excluding one neutral singleton leaves 1,402 impactful and 1,808 neutral pairs across 19 clusters. |
| [2A · Screening](../metadata/cohorts/2a_panels.tsv) | The 25 panels contain 1,367 records before feature filtering and 1,237 after it. Six panel sizes change. |
| [2B · Designs](../metadata/cohorts/2b_full.tsv) | The full set covers 1,354 designs, 5,069 pairs and 20 eligible panels. The structural subset covers 351 designs, 1,763 pairs and 12 eligible panels. For pairwise panel scoring, the largest panel uses 160 evenly spaced entries among 550 sorted identifiers. Scalar predictors use the full panel. |
| [3 · Transfer](../results/reports/GROUPED_TRANSFER_31MODELS.md) | Seven tracks cover 34,451 pairs and five grouped folds per track. The [v7 inventory](../metadata/cohorts/3_inventory.tsv) lists six distributed pair sets. The 2,419 SKEMPI comparisons are constructed separately from the affinity collection and excluded from affinity training for that evaluation. |

## Label margins and screening ties

Table S5 uses absolute differences on each readout’s score scale. Neutral and impactful margins are 0.30 and 1.00 for affinity, EC50, IC50 and affinity-derived SKEMPI. The corresponding margins are 0.15 and 0.50 for AbDesign ΔΔG, ELISA and display enrichment, 0.08 and 0.45 for interface DMS, and 0.02 and 0.45 for escape. See the [configuration](../configs/benchmark.yaml). The revised table describes existing labels. The [prior release](https://github.com/AI-SysBio/AbRank/tree/6ccec6a2df7c868cc4df7898067abff7e0a4bc0b/docs/release.md) records the earlier wording and audit.

Track 2A rounds 20% of panel size to the nearest integer with a minimum of one. Track 2B rounds up. For partially tied scores the selection retains input order. Tables S25 and S35 use the original AbLang2 binary precision of 0.190. On IFNGR1, 35 of 54 candidates tie across the cutoff for 11 selections. The original selection included two hits. Replaying stored scores in the public input order includes one and gives a mean of 0.186.

## Verification scope

Run `python scripts/verify_release.py` to check the published aggregate tables, rankings, cohort counts and file hashes. [Reports](../results/reports/) and [JSON](../results/json/) contain summary statistics. The public release omits private per-example predictions, model checkpoints and some training and validation assignments. It supports aggregate verification. Exact retraining and reconstruction of every cohort from public data alone remain unverified.

The suite names are compatibility aliases. The CLI pools Local pairs across partitions for both maturation options. Selecting `wt-3d` alone does not enforce Track 1B. The screening and design scorers can change cohort membership when predictions are missing, and the transfer command returns only three grouped outputs. Use these commands for exploratory scoring. A paper comparison requires the same members and out-of-fold predictions for learned models.
