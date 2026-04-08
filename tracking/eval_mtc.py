import argparse
import json
import os

import torch

import _init_paths
from lib.test.analysis.extract_results import extract_results
from lib.test.evaluation import get_dataset
from lib.test.evaluation.environment import env_settings
from lib.test.evaluation.tracker import Tracker


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate tracker results on the MTC validation split.")
    parser.add_argument("tracker_name", type=str, help="Tracker name, e.g. sutrack.")
    parser.add_argument("tracker_param", type=str, help="Tracker config name, e.g. sutrack_t224.")
    parser.add_argument("--runid", type=int, default=None, help="Optional tracker run id.")
    parser.add_argument("--dataset_name", type=str, default="mtc_val", help="Dataset alias to evaluate.")
    parser.add_argument(
        "--report_name",
        type=str,
        default=None,
        help="Report name under result_plots. Defaults to <dataset_name>_<tracker_name>_<tracker_param>.",
    )
    parser.add_argument("--skip_missing_seq", action="store_true", help="Skip sequences with missing tracker output.")
    parser.add_argument("--exclude_invalid_frames", action="store_true", help="Exclude invalid GT frames from normalization.")
    return parser.parse_args()


def main():
    args = parse_args()
    report_name = args.report_name or "{}_{}_{}".format(args.dataset_name, args.tracker_name, args.tracker_param)

    dataset = get_dataset(args.dataset_name)
    tracker = Tracker(args.tracker_name, args.tracker_param, args.dataset_name, args.runid)
    eval_data = extract_results(
        [tracker],
        dataset,
        report_name,
        skip_missing_seq=args.skip_missing_seq,
        exclude_invalid_frames=args.exclude_invalid_frames,
    )

    valid_sequence = torch.tensor(eval_data["valid_sequence"], dtype=torch.bool)
    overlap = torch.tensor(eval_data["ave_success_rate_plot_overlap"])[valid_sequence, 0, :]
    center_norm = torch.tensor(eval_data["ave_success_rate_plot_center_norm"])[valid_sequence, 0, :]
    center = torch.tensor(eval_data["ave_success_rate_plot_center"])[valid_sequence, 0, :]
    threshold_set_overlap = torch.tensor(eval_data["threshold_set_overlap"])

    auc_curve = overlap.mean(0) * 100.0
    auc = auc_curve.mean().item()
    norm_precision_curve = center_norm.mean(0) * 100.0
    norm_precision = norm_precision_curve[20].item()
    precision_curve = center.mean(0) * 100.0
    precision_20 = precision_curve[20].item()
    op50 = auc_curve[threshold_set_overlap == 0.50].item()
    op75 = auc_curve[threshold_set_overlap == 0.75].item()
    accuracy_score = 0.6 * auc + 0.4 * norm_precision

    summary = {
        "dataset_name": args.dataset_name,
        "report_name": report_name,
        "tracker_name": args.tracker_name,
        "tracker_param": args.tracker_param,
        "runid": args.runid,
        "num_sequences_total": len(dataset),
        "num_sequences_valid": int(valid_sequence.sum().item()),
        "AUC": auc,
        "NormPrecision": norm_precision,
        "Precision@20": precision_20,
        "OP50": op50,
        "OP75": op75,
        "AccuracyScore_0p6AUC_0p4NormPrecision": accuracy_score,
    }

    settings = env_settings()
    summary_dir = os.path.join(settings.result_plot_path, report_name)
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "mtc_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print("Wrote {}".format(summary_path))


if __name__ == "__main__":
    main()
