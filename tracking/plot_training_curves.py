import argparse
import csv
import json
import os
import re
from collections import OrderedDict

import _init_paths


def parse_args():
    parser = argparse.ArgumentParser(description="Plot training curves from structured SUTrack metrics.")
    parser.add_argument("--metrics_file", type=str, default=None, help="Path to the metrics JSONL file.")
    parser.add_argument("--save_dir", type=str, default=".", help="Training save directory used by run_training.py.")
    parser.add_argument("--script_name", type=str, default="sutrack", help="Training script name.")
    parser.add_argument("--config_name", type=str, required=True, help="Training config name.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory where CSV summaries and plots are written. Defaults to <save_dir>/plots/train/<script>/<config>.",
    )
    return parser.parse_args()


def sanitize_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def load_metrics(metrics_file):
    metrics_by_epoch = OrderedDict()
    with open(metrics_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            metrics_by_epoch[int(record["epoch"])] = record
    return list(metrics_by_epoch.values())


def flatten_metrics(records):
    rows = []
    metric_names = OrderedDict()
    for record in records:
        row = OrderedDict(epoch=int(record["epoch"]))
        for loader_name, loader_metrics in record.items():
            if loader_name == "epoch":
                continue
            for metric_name, metric_value in loader_metrics.items():
                key = "{}::{}".format(loader_name, metric_name)
                row[key] = float(metric_value)
                metric_names[key] = None
        rows.append(row)
    return rows, list(metric_names.keys())


def write_csv(rows, metric_names, output_path):
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch"] + metric_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def group_metrics(metric_names):
    grouped = OrderedDict()
    for metric_name in metric_names:
        loader_name, raw_metric_name = metric_name.split("::", 1)
        if raw_metric_name.startswith("Loss/"):
            group_name = "{}_losses".format(loader_name)
        elif raw_metric_name.startswith("LearningRate/"):
            group_name = "{}_learning_rate".format(loader_name)
        else:
            group_name = "{}_quality".format(loader_name)
        grouped.setdefault(group_name, []).append(metric_name)
    return grouped


def make_plots(rows, grouped_metrics, output_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping training plots.")
        return []

    epochs = [row["epoch"] for row in rows]
    written_plots = []

    for group_name, metric_names in grouped_metrics.items():
        plt.figure(figsize=(10, 6))
        for metric_name in metric_names:
            values = [row.get(metric_name) for row in rows]
            if not any(value is not None for value in values):
                continue
            label = metric_name.split("::", 1)[1]
            plt.plot(epochs, values, marker="o", linewidth=2, label=label)
        plt.xlabel("Epoch")
        plt.ylabel("Value")
        plt.title(group_name.replace("_", " ").title())
        plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
        plt.legend()
        plt.tight_layout()

        plot_path = os.path.join(output_dir, "{}.png".format(sanitize_name(group_name)))
        plt.savefig(plot_path, dpi=200)
        plt.close()
        written_plots.append(plot_path)

    return written_plots


def main():
    args = parse_args()
    metrics_file = args.metrics_file or os.path.join(
        os.path.realpath(args.save_dir),
        "logs",
        "{}-{}-metrics.jsonl".format(args.script_name, args.config_name),
    )
    if not os.path.isfile(metrics_file):
        raise FileNotFoundError("Metrics file not found: {}".format(metrics_file))

    output_dir = args.output_dir or os.path.join(
        os.path.realpath(args.save_dir),
        "plots",
        "train",
        args.script_name,
        args.config_name,
    )
    os.makedirs(output_dir, exist_ok=True)

    records = load_metrics(metrics_file)
    if not records:
        raise RuntimeError("No metrics found in {}".format(metrics_file))

    rows, metric_names = flatten_metrics(records)
    csv_path = os.path.join(output_dir, "metrics.csv")
    write_csv(rows, metric_names, csv_path)

    grouped_metrics = group_metrics(metric_names)
    plot_paths = make_plots(rows, grouped_metrics, output_dir)

    summary = {
        "metrics_file": metrics_file,
        "output_dir": output_dir,
        "csv_path": csv_path,
        "plot_paths": plot_paths,
        "epochs": [row["epoch"] for row in rows],
        "metric_names": metric_names,
    }
    summary_path = os.path.join(output_dir, "training_plot_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Wrote {}".format(csv_path))
    if plot_paths:
        print("Wrote {} plot(s) to {}".format(len(plot_paths), output_dir))
    print("Wrote {}".format(summary_path))


if __name__ == "__main__":
    main()
