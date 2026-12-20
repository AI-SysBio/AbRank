"""Offline verification of AbRank's published aggregate tables and inventory."""
import argparse
import csv
import hashlib
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def check(ok, name):
    if not ok:
        raise ValueError(name)


def load(name):
    base = ROOT / "results"
    if name != "paper_tables":
        base = base / "json"
    return json.loads((base / (name + ".json")).read_text(encoding="utf8"))


# The target labels and row order follow Tables 3 and S29.
TARGETS = {
    "vhh_kd": "Nanobody Kd",
    "elisa": "ELISA (AbDesign)",
    "ddg_skempiv2": "ΔΔG (SKEMPI)",
    "ddg_abdesign": "ΔΔG (AbDesign)",
    "ddg_abagym_dms": "DMS (AbAgym)",
    "ic50": "Neutralization (IC50)",
    "escape_bloom": "RBD escape",
}


def transfer_tables(tracks):
    """Reconstruct the matched and broader comparisons from the same grouped scores."""
    check(set(tracks) == set(TARGETS), "transfer tracks")
    tables = {
        "table3_columns": ["Antigens", "Kd only", "Target only", "Kd → target",
                           "Adapted > Kd only", "Adapted > target only"],
        "table3": [],
        "tableS29_columns": ["All · Direct", "All · Target only", "All · T > D",
                             "Matched · Target only", "Matched · Adapted",
                             "Matched · Median Δ", "Matched · A > T"],
        "tableS29": [],
    }

    def score(record):
        # Match the individual scores printed in Tables S30 and S31.
        return Decimal(f"{record['auc_ordinal']:.3f}")

    def midpoint(values, signed=False):
        value = median(values).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        prefix = "-" if value < 0 else "+" if signed else ""
        return prefix + format(abs(value), ".3f").removeprefix("0")

    def wins(left, right):
        return f"{sum(x > y for x, y in zip(left, right, strict=True))}/{len(left)}"

    for key, target in TARGETS.items():
        track = tracks[key]
        direct = track["direct_transfer_0pct"]
        scratch = track["target_scratch_100pct"]
        suffix = " (KD-Init Adapter)"
        adapters = {name.removesuffix(suffix): rec
                    for name, rec in track["kd_initialized_adaptation"].items()
                    if rec["applicable"] and name.endswith(suffix)}
        eligible = [n for n, rec in scratch.items() if rec["applicable"]]
        expected = (14, 4) if key in ("ic50", "escape_bloom") else (19, 8)
        check((len(eligible), len(adapters)) == expected, (key, "denominators"))
        check(adapters.keys() <= set(eligible), (key, "unmatched adapter"))
        check(all(direct[n]["applicable"] for n in eligible), (key, "direct coverage"))
        counts = {records[n]["n_antigens_evaluated"] for records in (direct, scratch)
                  for n in eligible} | {rec["n_antigens_evaluated"] for rec in adapters.values()}
        check(len(counts) == 1, (key, "antigen support"))
        d = [score(direct[n]) for n in eligible]
        t = [score(scratch[n]) for n in eligible]
        md = [score(direct[n]) for n in adapters]
        mt = [score(scratch[n]) for n in adapters]
        ma = [score(rec) for rec in adapters.values()]
        deltas = [a - b for a, b in zip(ma, mt, strict=True)]
        tables["table3"].append({
            "track": key, "target": target,
            "values": [str(counts.pop()), midpoint(md), midpoint(mt), midpoint(ma),
                       wins(ma, md), wins(ma, mt)],
        })
        tables["tableS29"].append({
            "track": key, "target": target,
            "values": [midpoint(d), midpoint(t), wins(t, d), midpoint(mt), midpoint(ma),
                       midpoint(deltas, signed=True), wins(ma, mt)],
        })
    return tables


def verify_tables():
    paper = load("paper_tables")
    local = load("loaco_evaluation")["models"]
    design = load("generative_binder_benchmark")["track_b_351_3d_resolved_generative_designs"]
    transfer = load("grouped_transfer_31models")["tracks"]
    check(len(paper["table2"]) == 12 and len(paper["table3"]) == 7, "paper coverage")
    for row in paper["table2"]:
        name = row["model"]
        a = local[name]["loaco_local_22_clusters"]
        b = local[name]["loaco_panels_22"]
        c = design[name]["best_of_n_funnel"]
        values = [
            a["auc_ordinal"], b["mean_top_binder_auc"], b["precision_at_top20_pct"],
            b["mean_top20_regret_pkd"], design[name]["pairwise_3state"]["auc_ordinal"],
            c["precision_at_top20_pct"], c["mean_top20_regret_pkd"],
        ]
        for expected, value in zip(row["scores"], values, strict=True):
            check(abs(float(expected) - value) <= 0.00050001, (name, expected, value))
        if row["ci"]:
            for expected, value in zip(row["ci"], a["ordinal"]["cluster_ci95"], strict=True):
                check(abs(float(expected) - value) <= 0.00500001, (name, "CI"))

    for name, rows in transfer_tables(transfer).items():
        check(paper[name] == rows, f"{name} differs from grouped transfer results")


def verify_fixed():
    from statistics import correlation

    matrix = load("unified_31model_matrix")
    models = matrix["models"]
    fixed = load("unseen_ag_baselines")
    check(len(fixed["models"]) == len(models) == 31, "fixed coverage")
    expected = {"gearbind_3d": .6345, "hybrid_siamese": .6195,
                "node_logica_3d": .6604, "logica_1d": .6277}
    check(set(fixed["reporting"]["models"]) == set(expected), "replay selection")
    nonrandom = []
    for row in fixed["models"]:
        name = row["name"]
        info = models[name]
        scores = info["fixed_unseen_ag"]
        loc = row["test_local_l1_l3"]
        panel = row["test_panels_unfiltered"]
        check(panel["n_panels"] == 6 and panel["n_variants_evaluated"] == 320, name)
        for key, value in {
            "local_sign": loc["auc_dir"], "local_impact": loc["auc_impact"],
            "local_ordinal": loc["auc_ordinal"], "local_pooled_ordinal": loc["pooled_auc_ordinal"],
            "local_ab_mut_ordinal": loc["ab_mut_auc_ordinal"],
            "local_ag_mut_ordinal": loc["ag_mut_auc_ordinal"],
            "panels_top_binder_auc": panel["mean_top_binder_auc"],
            "candidates_ordinal": row["test_candidates"]["auc_ordinal"],
            "global_ordinal": row["test_global"]["auc_ordinal"],
            "vhh_zs_ordinal": row["vhh_zeroshot_transfer"]["auc_ordinal"],
            "cross_modal_ordinal": row["cross_modal_unseen_ag"]["auc_ordinal"],
        }.items():
            check(scores[key] == value, (name, key))
        for level in ("L1", "L2", "L3"):
            check(row["test_overall"]["by_category"][level]["auc_ordinal"] ==
                  scores[f"local_{level.lower()}_ordinal"], (name, level))
        if info["model_id"] in expected:
            check(scores["local_ordinal"] == expected[info["model_id"]], name)
        if info["model_id"] != "random":
            nonrandom.append(scores)
    check(len(nonrandom) == 30, "rank denominator")

    def ranks(key):
        values = [row[key] for row in nonrandom]
        return [sum(x < y for x in values) + (values.count(y) + 1) / 2 for y in values]

    rho = correlation(ranks("local_ordinal"), ranks("local_pooled_ordinal"))
    stored = matrix["macro_vs_pooled_aggregation"]["fixed_unseen_ag_rank_corr"]
    check(round(rho, 3) == .721 and round(rho, 4) == stored["spearman_rho"], "Table S14")
    corr = matrix["cross_task_rank_correlations"]
    keys = [t["key"] for t in corr["tasks"]]
    check(len(set(keys)) == 17 and "tr_abdesign" in keys, "Figure S12 coverage")
    for i in keys:
        for j in keys:
            check(corr["pairwise"][i][j] == corr["pairwise"][j][i], (i, j))
    check(corr["pairwise"]["fixed_unseen_ag_ord"]["loaco_local_ord"]["spearman_rho"]
          == -.0013, "fixed versus LOACO")


def verify_coverage():
    models = load("unified_31model_matrix")["models"]
    check(len(models) == 31 and sum(m["requires_3d"] for m in models.values()) == 10, "roster")
    check(load("cofolding_all_methods_evaluation")["n_structural_models"] == 10, "co-folding")
    name = "ProteinMPNN (3D Complex ZS)"
    a = models[name]["loaco"]
    check([round(a[k], 3) for k in ("local_ordinal", "bound_18cl_ordinal",
                                    "unbound_18cl_ordinal")] == [.616, .632, .529], "1A / 1B")
    w = models["WALLE-Affinity (3-State 3D Graph)"]["leakage_ladder"]
    check(round(w["rung1_random_pair"], 3) == .902 and round(w["rung5_joint_ag_ab"], 3) == .554,
          "five splits")
    data = load("matched_contamination_stats")
    t = data["paired_inference_matched_3032_C3_vs_C0_total"]
    r = t["per_model"][name]
    check(data["n_matched_test_pairs"] == 3032 and len(t["per_model"]) == 30, "matched test")
    check((r["rank_leaky"], r["rank_clean"]) == (20, 3), "rank change")
    check(round(r["hi_mean"], 3) == round(r["lo_mean"], 3) == .580, "matched AUC")
    check(round(t["pairwise_discordance_all"]["obs"] * 435) == 132, "rank reversals")

    def cohort(key):
        with (ROOT / "metadata/cohorts" / (key + ".tsv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    local = cohort("1a_local")
    check(len(local) == len({x["pair_id"] for x in local}) == 12267, "1A inventory")
    check(sum(x["label"] == "0" for x in local) == 6841, "1A neutral")
    check(sum(int(x["eligible_cluster"]) for x in local) == 12257, "1A support")
    check(len({x["scaffold_id"] for x in cohort("1b_scaffolds")}) == 47, "1B")
    check(sum(int(x["ordinal"]) for x in local) == 12115, "1A directional")
    coverage = load("loaco_evaluation")["manuscript_coverage"]
    check(coverage["distant_evaluated"] == coverage["distant_inventory"] - 1 == 3210,
          "distant denominator")
    check(coverage["matched_directional_pairs"] == 9105 and
          coverage["matched_unbound_only_pairs"] == 30, "1B directional")
    panels = cohort("2a_panels")
    check(len(panels) == 25 and sum(int(x["paper_n"]) for x in panels) == 1237, "2A")
    check(len({x["AbAgID"] for x in cohort("2b_full")}) == 1354, "2B")
    for x in cohort("3_inventory"):
        t = load("grouped_transfer_31models")["tracks"][x["track"]]
        check([int(x[k]) for k in ("total", "neutral", "impactful")] ==
              [t[k] for k in ("n_pairs", "n_neutral", "n_impactful")], x["track"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-transfer-tables", action="store_true",
                        help="Print the reconstructed Tables 3 and S29 as JSON and exit.")
    if parser.parse_args().print_transfer_tables:
        data = transfer_tables(load("grouped_transfer_31models")["tracks"])
        print(json.dumps(data, indent=2))
        raise SystemExit
    verify_tables()
    verify_coverage()
    verify_fixed()
    manifest = json.loads((ROOT / "metadata/release.json").read_text(encoding="utf8"))
    for path, digest in manifest["sha256"].items():
        data = (ROOT / path).read_bytes()
        if path.endswith((".md", ".json", ".tsv", ".ipynb", ".cff", ".py", ".yaml")):
            data = data.replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == digest, path)
    print("Verified Tables 2, 3 and S29, fixed results, ranking checks, coverage and release hashes.")
