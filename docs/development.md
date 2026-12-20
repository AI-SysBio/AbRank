# Development and baseline resources

These commands describe the development pipeline. The [release notes](release.md) describe the available evidence and limits of reproduction. Run commands from the repository root. Development reports go to `results/development/`. Published reports and aggregate data live in [reports](../results/reports/) and [json](../results/json/). Checkpoints stay in their existing locations. Where a development analysis reads the LOACO report, the packaged JSON is the fallback if the local report is absent.

## Getting the Data: Kaggle Quickstart and source curation

Large curated TSVs (`~802 MB` uncompressed) and wild-type 3D scaffolds (`~400 MB`) are hosted on **Kaggle** rather than GitHub so this repository stays lightweight.

### Option 1 (Recommended): Download Pre-Built Benchmark Directly from Kaggle

```bash
git clone https://github.com/AI-SysBio/AbRank.git
cd AbRank
pip install -e ".[dev,kaggle]"

# Downloads `aurlienplissier/abrank` from Kaggle and links `data/benchmark/` + `data/structures/`
python scripts/00_download_from_kaggle.py --dataset aurlienplissier/abrank
```

You can also evaluate directly against Kaggle or a custom directory without copying files into the repo:

```bash
python -m abrank.evaluate \
  --suite maturation \
  --kaggle-dataset aurlienplissier/abrank \
  --preds my_predictions.tsv
```

Or in Python (for external repos such as [`AI-SysBio/LogiCA`](https://github.com/AI-SysBio/LogiCA/tree/main/applications/antibodies-abrank)):

```python
from abrank.kaggle_io import resolve_benchmark_dir
import pandas as pd

bdir = resolve_benchmark_dir(kaggle_dataset="aurlienplissier/abrank")
assays_kd = pd.read_csv(bdir / "assays_kd.tsv", sep="\t")
test_pairs = pd.read_csv(bdir / "splits/unseen_ag/test.tsv", sep="\t")
```

### Option 2: Build development tables from Raw Public Sources

All public sources with direct URLs (`FLAb`, `AbBiBench`, `AIntibody 2026`, `Abbate-GFRAL`, `Germinal 2026`, `BoltzGen`, `AbAgym`, `Origin-1`, `MAGMA-seq`) are fetched automatically via `scripts/01_download_raw.py`. Archival tables (`CATNAP`, `RBD_Escape_Bloom`, `SAbDab`, `SKEMPIv2`, `IgDesign`, `HER2`, `OVA`, `AbCoV`, `Porebski`, `AbDesign`) are archived in the companion [AbRank Google Drive Archive](https://drive.google.com/drive/folders/1Cez3MwqMtw6BBCr0cI16RLnNhFlLmfgV) (full provenance, DOIs, and per-source licenses in [`metadata/sources_manifest.yaml`](../metadata/sources_manifest.yaml)):

```bash
# 1. Fetch and verify all 24 raw datasets
python scripts/01_download_raw.py
python scripts/01_download_raw.py --verify-only

# 2. Curate all sources into standardized 20-AA Fv/VHH + ectodomain tables (`data/benchmark/assays_*.tsv`)
python scripts/02_curate_all.py

# 3. Build deduplicated FASTAs & grouped 3-state splits (`unseen_ag/`, `generative/`, `cross_modal/`, `transfer/`, `vhh/`)
python scripts/03_build_benchmark.py

# 4. Regenerate summary inventory tables (`data/benchmark/BENCHMARK_SUMMARY.md` & JSON)
python scripts/04_summary_stats.py

# Optional: rebuild splits at custom impactful/neutral margins
python scripts/03_build_benchmark.py --m 0.5 --m-neutral 0.15

# 5. Verify schema, 3-state margins, symmetries & grouped assertions
pytest
```

---

## Development scripts and model resources

Install the optional baseline / 3D dependencies (`pip install -e ".[baselines,structures]"`), then consult the development commands below. Steps 07 and 10 generate legacy inputs that step 19 still reads. For Tables 3 and S29, use the [grouped transfer results](../results/reports/GROUPED_TRANSFER_31MODELS.md). The legacy evaluations use different cohorts.

```bash
# Sequence & PLM embedding extraction + 3-state unseen-antigen & transfer baselines
python scripts/05_extract_embeddings.py
python scripts/06_run_unseen_ag_baselines.py
python scripts/07_run_modality_transfer_finetuning.py

# Wild-type 3D scaffold resolution (340 RCSB co-crystals + 511 IgFold) & 3D inverse-folding / GNN features
python scripts/08_prepare_3d_structures.py
python scripts/09_extract_structure_and_multichain_features.py
python scripts/10_run_3d_dms_ddg_benchmarks.py

# Leakage ladder, 22-cluster LOACO + controlled bound vs. unbound ablation & statistical diagnostics
python scripts/11_run_leakage_ladder.py
python scripts/12_run_loaco_and_structure_ablation.py
python scripts/13_validate_3state_and_hit_selection.py
python scripts/14_run_matched_contamination_and_rank_stats.py
python scripts/15_run_cdr_and_contact_hotspot_analysis.py
python scripts/16_run_structure_noise_and_epitope_sensitivity.py

# Generative binder reranking & paratope (Ab-Mut) vs. epitope (Ag-Mut) analyses
python scripts/18_run_generative_binder_benchmark.py
python scripts/19_run_paratope_vs_epitope_mutation_analysis.py
```

### Multi-Method, 10-Pose Co-Folding Pipeline (`AF3`, `Boltz-2`, `Chai-1`, `Protenix`)

All **`34,040` precomputed template-free 10-pose WT complexes** (`851` scaffolds × `4` methods × `10` poses + `3,760` standardized `LOACO-Local` PDBs) are available for instant download on Kaggle at [**`aurlienplissier/abrank-cofolded-3d`**](https://www.kaggle.com/datasets/aurlienplissier/abrank-cofolded-3d) (`3.1 GB`, or pull individual methods):

```bash
# Skip GPU co-folding: download precomputed poses directly from Kaggle into data/structures/
python scripts/cofolding/00_download_cofolded_from_kaggle.py --methods boltz2 chai1 --include-standardized
# Or pull all 4 methods (AF3, Boltz-2, Chai-1, Protenix):
python scripts/cofolding/00_download_cofolded_from_kaggle.py --methods all
```

To regenerate the 10-pose predicted WT complexes from scratch on your own GPU cluster (`metadata/cofolding_manifest.tsv`) and evaluate `DockQ` + multi-pose `LOACO` strategies, follow [`scripts/cofolding/README.md`](../scripts/cofolding/README.md):

```bash
PYTHONPATH=src python3 scripts/cofolding/01_generate_cofolding_inputs.py --methods af3 boltz2 chai1 protenix --num-poses 10
bash scripts/cofolding/02_run_cofolding_worker.sh --method boltz2 --num-poses 10
PYTHONPATH=src python3 scripts/cofolding/03_ingest_and_evaluate_cofolded.py --method boltz2 --max-poses 10
```

### Companion `AbLang2-Paired + ESM-2` LogiCA Implementation

See the [LogiCA implementation](https://github.com/AI-SysBio/LogiCA/tree/main/applications/antibodies-abrank) and [model weights](https://huggingface.co/AI-SysBio/Abrank).
