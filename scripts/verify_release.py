"""Offline verification of AbRank's published aggregate tables and inventory."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def check(ok, name):
    if not ok:
        raise ValueError(name)


def load(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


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

    for row in paper["table3"]:
        key = row["track"]
        t = transfer[key]
        n, direct, target, wins, adapted = row["values"]
        scratch = t["target_scratch_100pct"]
        trainable = [m for m, x in scratch.items() if x["applicable"]]
        check({scratch[m]["n_antigens_evaluated"] for m in trainable} == {int(n)}, key)
        d = [round(t["direct_transfer_0pct"][m]["auc_ordinal"], 3) for m in trainable]
        s = [round(scratch[m]["auc_ordinal"], 3) for m in trainable]
        for expected, values in [(direct, d), (target, s)]:
            check(abs(float(expected) - median(values)) <= 0.00050001, (key, expected))
        check(wins == f"{sum(y > x for x, y in zip(d, s))}/{len(s)}", (key, "target"))
        deltas = []
        for name, a in t["kd_initialized_adaptation"].items():
            if a["applicable"] and name.endswith(" (KD-Init Adapter)"):
                m = name.removesuffix(" (KD-Init Adapter)")
                deltas.append(round(a["auc_ordinal"], 3) - round(scratch[m]["auc_ordinal"], 3))
        check(adapted == f"{sum(x > 0 for x in deltas)}/{len(deltas)}", (key, "adapter"))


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
    panels = cohort("2a_panels")
    check(len(panels) == 25 and sum(int(x["paper_n"]) for x in panels) == 1237, "2A")
    check(len({x["AbAgID"] for x in cohort("2b_full")}) == 1354, "2B")
    for x in cohort("3_inventory"):
        t = load("grouped_transfer_31models")["tracks"][x["track"]]
        check([int(x[k]) for k in ("total", "neutral", "impactful")] ==
              [t[k] for k in ("n_pairs", "n_neutral", "n_impactful")], x["track"])


if __name__ == "__main__":
    verify_tables()
    verify_coverage()
    manifest = json.loads((ROOT / "metadata/release.json").read_text(encoding="utf8"))
    for path, digest in manifest["sha256"].items():
        data = (ROOT / path).read_bytes()
        if path.endswith((".md", ".json", ".tsv", ".ipynb", ".cff")):
            data = data.replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == digest, path)
    print("Verified Tables 2 and 3, coverage, reference comparisons and release hashes.")
