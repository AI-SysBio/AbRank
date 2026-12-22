"""Print published AbRank scores by task and model as tab-separated values."""
import argparse
import csv
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "json"

# Track, section of the model matrix, and (output column, stored field) pairs.
TRACKS = {
    "1A": ("loaco", [
        ("ordinal_auc", "local_ordinal"), ("sign_auc", "local_sign"),
        ("impact_auc", "local_impact"),
    ]),
    "1B": ("loaco", [
        ("bound_ordinal_auc", "bound_18cl_ordinal"),
        ("unbound_ordinal_auc", "unbound_18cl_ordinal"),
    ]),
    "2A": ("candidate_selection_25panels", [
        ("top_binder_auc", "top_binder_auc"), ("precision_at_20pct", "precision_at_20"),
        ("regret_pkd", "regret_top20_pkd"),
    ]),
    "2B": ("generative", [
        ("full_1354_ordinal_auc", "track_a_1354_ordinal"),
        ("matched_351_ordinal_auc", "track_b_351_ordinal"),
    ]),
}


def transfer_scores(track, name):
    """Use the same matched adapters as Tables 3 and S29."""
    direct = track["direct_transfer_0pct"][name]
    target = track["target_scratch_100pct"][name]
    adapter = track["kd_initialized_adaptation"].get(name + " (KD-Init Adapter)")
    return [r["auc_ordinal"] if r and r["applicable"] else None
            for r in (direct, target, adapter)]


def main():
    matrix = json.loads((RESULTS / "unified_31model_matrix.json").read_text(encoding="utf8"))
    models = {m["model_id"]: m for m in matrix["models"].values()}
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list-models", action="store_true", help="Print model IDs and names.")
    mode.add_argument("--task", type=str.upper, choices=[*TRACKS, "3"])
    parser.add_argument("--models", nargs="+", metavar="ID", help="Default: all applicable models.")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    if args.list_models:
        writer.writerow(["model_id", "name"])
        for key, model in models.items():
            writer.writerow([key, model["name"]])
        return

    selected = args.models or list(models)
    for key in selected:
        if key not in models:
            parser.error(f"Unknown model {key!r}. See --list-models for valid IDs.")
        if args.task == "1B" and args.models and not models[key]["requires_3d"]:
            parser.error(f"Track 1B requires a structural predictor. Got {key!r}.")

    if args.task == "3":
        grouped = json.loads((RESULTS / "grouped_transfer_31models.json").read_text(encoding="utf8"))
        writer.writerow(["model_id", "target", "direct_ordinal_auc", "target_only_ordinal_auc",
                         "adapted_ordinal_auc"])
        for target, track in grouped["tracks"].items():
            for key in selected:
                values = transfer_scores(track, models[key]["name"])
                writer.writerow([key, target, *["NA" if v is None else v for v in values]])
    else:
        section, columns = TRACKS[args.task]
        writer.writerow(["model_id", *[label for label, _ in columns]])
        for key in selected:
            if args.task == "1B" and not models[key]["requires_3d"]:
                continue
            scores = models[key][section]
            writer.writerow([key, *["NA" if scores[k] is None else scores[k] for _, k in columns]])


if __name__ == "__main__":
    main()
