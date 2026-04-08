import argparse
import csv
import os

import pandas

import _init_paths
from lib.mtc_utils import load_split_entries, normalize_sequence_key, read_bbox_file, resolve_annotation_path
from lib.test.evaluation.environment import env_settings


def parse_args():
    parser = argparse.ArgumentParser(description="Write an MTC submission CSV from tracker outputs.")
    parser.add_argument("tracker_name", type=str, help="Tracker name, e.g. sutrack.")
    parser.add_argument("tracker_param", type=str, help="Tracker config name, e.g. sutrack_t224.")
    parser.add_argument("--runid", type=int, default=None, help="Optional tracker run id.")
    parser.add_argument("--dataset_name", type=str, default="mtc_public_lb", help="Dataset alias. Only mtc_public_lb is supported.")
    parser.add_argument("--data_root", type=str, default=None, help="Override MTC data root.")
    parser.add_argument("--metadata_path", type=str, default=None, help="Override dataset_metadata.json path.")
    parser.add_argument("--sample_sub", type=str, default=None, help="Override sample_sub.csv path.")
    parser.add_argument("--results_dir", type=str, default=None, help="Override tracker results directory.")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path.")
    return parser.parse_args()


def load_prediction_boxes(result_path):
    boxes = pandas.read_csv(
        result_path,
        delimiter=r"[\t,]",
        engine="python",
        header=None,
        dtype="float32",
        na_filter=False,
    ).values
    return boxes.reshape(-1, 4)


def build_default_results_dir(settings, tracker_name, tracker_param, runid):
    if runid is None:
        return os.path.join(settings.results_path, tracker_name, tracker_param)
    return os.path.join(settings.results_path, tracker_name, "{}_{:03d}".format(tracker_param, runid))


def build_default_output_path(settings, tracker_name, tracker_param, dataset_name, runid):
    submission_dir = os.path.join(settings.prj_dir, "test", "submissions")
    os.makedirs(submission_dir, exist_ok=True)
    if runid is None:
        filename = "{}_{}_{}.csv".format(dataset_name, tracker_name, tracker_param)
    else:
        filename = "{}_{}_{}_{:03d}.csv".format(dataset_name, tracker_name, tracker_param, runid)
    return os.path.join(submission_dir, filename)


def main():
    args = parse_args()
    if args.dataset_name != "mtc_public_lb":
        raise ValueError("Only mtc_public_lb submission writing is supported, got {}".format(args.dataset_name))

    settings = env_settings()
    data_root = args.data_root or settings.mtc_dir
    metadata_path = args.metadata_path or settings.mtc_metadata_path
    sample_sub_path = args.sample_sub or os.path.join(data_root, "metadata", "sample_sub.csv")
    results_dir = args.results_dir or build_default_results_dir(settings, args.tracker_name, args.tracker_param, args.runid)
    output_path = args.output or build_default_output_path(settings, args.tracker_name, args.tracker_param, args.dataset_name, args.runid)

    entries = load_split_entries(metadata_path, "public_lb")
    sequence_boxes = {}
    for sequence_key, entry in entries.items():
        result_path = os.path.join(results_dir, *sequence_key.split("/")) + ".txt"
        if not os.path.isfile(result_path):
            raise FileNotFoundError("Missing tracker result for {} at {}".format(sequence_key, result_path))

        pred_boxes = load_prediction_boxes(result_path)
        expected_frames = int(entry["n_frames"])
        if pred_boxes.shape[0] != expected_frames:
            raise ValueError(
                "Prediction length mismatch for {}: got {}, expected {}".format(
                    sequence_key, pred_boxes.shape[0], expected_frames
                )
            )

        annotation_path = resolve_annotation_path(data_root, entry)
        if not annotation_path or not os.path.isfile(annotation_path):
            raise FileNotFoundError("Missing init annotation for {} at {}".format(sequence_key, annotation_path))
        init_boxes = read_bbox_file(annotation_path)
        if init_boxes.shape[0] < 1:
            raise ValueError("Empty init annotation for {}".format(sequence_key))

        pred_boxes[0] = init_boxes[0]
        sequence_boxes[normalize_sequence_key(sequence_key)] = pred_boxes

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(sample_sub_path, "r", encoding="utf-8", newline="") as src, open(
        output_path, "w", encoding="utf-8", newline=""
    ) as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=["id", "x", "y", "w", "h"])
        writer.writeheader()

        for row in reader:
            sample_id = row["id"]
            sequence_key, frame_idx_str = sample_id.rsplit("_", 1)
            frame_idx = int(frame_idx_str)
            if sequence_key not in sequence_boxes:
                raise KeyError("Unknown sequence in sample submission: {}".format(sequence_key))
            boxes = sequence_boxes[sequence_key]
            if frame_idx < 0 or frame_idx >= boxes.shape[0]:
                raise IndexError(
                    "Frame index {} out of range for {} with {} predictions".format(
                        frame_idx, sequence_key, boxes.shape[0]
                    )
                )
            x, y, w, h = boxes[frame_idx].tolist()
            writer.writerow(
                {
                    "id": sample_id,
                    "x": int(round(float(x))),
                    "y": int(round(float(y))),
                    "w": int(round(float(w))),
                    "h": int(round(float(h))),
                }
            )

    print("Wrote {}".format(output_path))


if __name__ == "__main__":
    main()
