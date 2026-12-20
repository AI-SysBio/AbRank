# AbRank manuscript release notes

The [60-page preprint](../manuscript/AbRank_manuscript.pdf) is built from the authors' source at revision `3e4e4dc`. The [manifest](../metadata/release.json) pins the data versions, paper, figures and numerical reports. This is a snapshot of the reported results. Individual out-of-fold predictions and the feature caches used to select some cohorts are absent.

## Table S5 and the released labels

The public configuration and the configuration in the results repository agree. The grouped evaluation reads the released cross-modal, nanobody and functional split tables. It builds the SKEMPI comparison separately from the affinity table. The [public configuration](../configs/benchmark.yaml) gives the thresholds below in neutral / impactful order.

| Readout | Table S5 | Released settings | Retained pairs | In the Table S5 exclusion interval |
| --- | ---: | ---: | ---: | ---: |
| ELISA | 0.08 / 0.30 | 0.15 / 0.50 | 2,517 | 391 |
| AbDesign ΔΔG | 0.22 / 0.73 | 0.15 / 0.50 | 938 | 161 |
| Display enrichment | 0.15 / 0.75 | 0.15 / 0.50 | 9,653 | 1,571 |
| DMS | 0.15 / 0.75 | 0.08 / 0.45 | 16,754 | 2,310 |
| Escape | 0.03 / 0.30 | 0.02 / 0.45 | 8,336 | 0 |
| EC50 | 0.30 / 1.00 | 0.30 / 1.00 | 17 | 0 |
| IC50 | 0.30 / 1.00 | 0.30 / 1.00 | 2,967 | 0 |
| Nanobody affinity, within antigen | 0.30 / 1.00 | 0.30 / 1.00 | 520 | 0 |
| SKEMPI ΔΔG | 0.22 / 0.73 for ΔΔG | 0.30 / 1.00 for affinity-derived pairs | 2,419 in the report | Unverified |

All audited v7 rows agree with the public margins and recorded label direction. Of those rows, **4,433** lie between the printed margins. This count describes exclusions among existing rows only. It cannot establish how many additional pairs a different sampling rule would admit. The enrichment inventory is outside the seven Table 3 comparisons.

The six directly available transfer inventories agree with the [grouped report](../results/GROUPED_TRANSFER_31MODELS.md) on neutral and impactful counts. [Pair and label checksums](../metadata/cohorts/3_inventory.tsv) use SHA-256 over sorted UTF-8 lines of pair ID, tab, integer label and LF. No archived final-run pair list was available for an independent identity check. SKEMPI uses the affinity margins in the evaluation scripts and excludes SKEMPI from affinity training. The 2,419 generated pair IDs are absent from the distributed split files.

This release retains the original PDF, labels and scores. Applying the printed margins would require a new cohort audit and new scores for affected evaluations.

## What can be reconstructed

| Track | Public evidence | Scope |
| --- | --- | --- |
| 1A | [Local pair IDs, labels and eligibility](../metadata/cohorts/1a_local.tsv) | Reconstructed from the three v7 partitions using cluster assignments in their pointwise tables. The antigen cluster identifies the LOACO holdout. Cluster sizes match the 22 reported clusters. The last three flags describe metric support for the cluster. Ten pairs lie outside those clusters. |
| 1B | [Experimental scaffold IDs](../metadata/cohorts/1b_scaffolds.tsv) | The Local tier of the structural manifest has 47 experimental and 47 other scaffolds. The list identifies the former. An exact per-pair scaffold map and trained-model folds still require the original evaluation artifacts. |
| 2A | [Panel identities and sizes](../metadata/cohorts/2a_panels.tsv) | The 25 group and source combinations contain 1,367 public rows versus 1,237 after feature coverage filtering. Six panels differ in size. The candidate ID mask cannot be inferred from counts. The 3,211 distant pairs are also a filtered subset of 5,166 public candidate pairs. |
| 2B | [All design IDs and provenance](../metadata/cohorts/2b_full.tsv) | The 1,354 designs are the full public inventory. The 351 matched IDs require the original structure coverage mask. Panel counts refer to panels eligible for selection. |
| 3 | [Grouped results](../results/grouped_transfer_31models.json) | Nanobody affinity uses antigen sequence clusters. ELISA, both ΔΔG datasets and DMS use antigen groups. Neutralization and escape use antibody lineages. The corresponding eligible antigen counts are 11, 7, 15, 11, 11, 2 and 1. Individual fold assignments are unavailable. |

## Reading scores

For a matched comparison, require unique, finite scores for every member of the frozen cohort. Report partial coverage separately. A change in membership can change the top 20% cutoff and the best observed candidate. Top-Binder AUC, Precision@20% and regret require candidate-level rankings. Pairwise differences alone do not specify those scores in the public CLI.

The [aggregate verification command](../scripts/verify_release.py) checks the 12 selected rows of Table 2 and all seven rows of Table 3, along with exposure and structure checks. At a rounding boundary, the stored aggregate can be half a printed unit away from the table. Table 3 uses paired trainable configurations and the eight matched adapters (four for sequence-only evaluations). The additional residual adapter and two L²-SP settings are excluded from the matched count. Ties remain in the denominator.
