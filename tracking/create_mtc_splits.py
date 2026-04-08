import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict

import _init_paths
from lib.mtc_utils import has_prepared_frames, load_split_entries


def parse_args():
    parser = argparse.ArgumentParser(description="Create deterministic MTC train/validation splits.")
    parser.add_argument("--data_root", type=str, required=True, help="Path to the MTC competition data root.")
    parser.add_argument(
        "--frames_dir",
        type=str,
        required=True,
        help="Path to the extracted MTC frames directory produced by prepare_mtc.py.",
    )
    parser.add_argument(
        "--metadata_path",
        type=str,
        default=None,
        help="Path to dataset_metadata.json. Defaults to <data_root>/metadata/dataset_metadata.json.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory where mtc_train_split.txt, mtc_val_split.txt, and the summary JSON are written.",
    )
    parser.add_argument("--val_ratio", type=float, default=0.2, help="Validation ratio per (dataset, fps) bucket.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for deterministic shuffling.")
    return parser.parse_args()


def select_val_count(group_size, val_ratio):
    if group_size <= 1:
        return 0
    val_count = int(round(group_size * val_ratio))
    return max(1, min(group_size - 1, val_count))


def summarize(entries):
    return {
        "dataset_counts": dict(Counter(entry["dataset"] for entry in entries.values())),
        "fps_counts": dict(Counter(entry["native_fps"] for entry in entries.values())),
    }


def main():
    args = parse_args()
    data_root = os.path.realpath(args.data_root)
    frames_dir = os.path.realpath(args.frames_dir)
    metadata_path = (
        os.path.realpath(args.metadata_path)
        if args.metadata_path is not None
        else os.path.join(data_root, "metadata", "dataset_metadata.json")
    )
    output_dir = (
        os.path.realpath(args.output_dir)
        if args.output_dir is not None
        else os.path.join(data_root, "metadata", "splits")
    )
    os.makedirs(output_dir, exist_ok=True)

    train_entries = load_split_entries(metadata_path, "train")

    prepared_entries = {}
    excluded_entries = {}
    for sequence_key, entry in train_entries.items():
        if has_prepared_frames(frames_dir, "train", sequence_key, entry["n_frames"]):
            prepared_entries[sequence_key] = entry
        else:
            excluded_entries[sequence_key] = entry

    if not prepared_entries:
        raise RuntimeError("No prepared MTC train sequences found in {}".format(frames_dir))

    buckets = defaultdict(list)
    for sequence_key, entry in prepared_entries.items():
        buckets[(entry["dataset"], entry["native_fps"])].append(sequence_key)

    rng = random.Random(args.seed)
    train_keys = []
    val_keys = []
    bucket_summary = []

    for bucket_key in sorted(buckets.keys()):
        bucket_items = sorted(buckets[bucket_key])
        rng.shuffle(bucket_items)
        val_count = select_val_count(len(bucket_items), args.val_ratio)
        val_bucket = sorted(bucket_items[:val_count])
        train_bucket = sorted(bucket_items[val_count:])
        val_keys.extend(val_bucket)
        train_keys.extend(train_bucket)
        bucket_summary.append(
            {
                "dataset": bucket_key[0],
                "native_fps": bucket_key[1],
                "total": len(bucket_items),
                "train": len(train_bucket),
                "val": len(val_bucket),
            }
        )

    train_keys = sorted(train_keys)
    val_keys = sorted(val_keys)

    train_split_path = os.path.join(output_dir, "mtc_train_split.txt")
    val_split_path = os.path.join(output_dir, "mtc_val_split.txt")
    with open(train_split_path, "w", encoding="utf-8") as f:
        f.write("\n".join(train_keys) + "\n")
    with open(val_split_path, "w", encoding="utf-8") as f:
        f.write("\n".join(val_keys) + "\n")

    train_entries_split = {sequence_key: prepared_entries[sequence_key] for sequence_key in train_keys}
    val_entries_split = {sequence_key: prepared_entries[sequence_key] for sequence_key in val_keys}

    summary = {
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "prepared_train_sequences": len(prepared_entries),
        "excluded_sequences": sorted(excluded_entries.keys()),
        "train_sequences": len(train_keys),
        "val_sequences": len(val_keys),
        "bucket_summary": bucket_summary,
        "prepared_summary": summarize(prepared_entries),
        "train_summary": summarize(train_entries_split),
        "val_summary": summarize(val_entries_split),
    }
    summary_path = os.path.join(output_dir, "mtc_split_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Prepared train sequences: {}".format(len(prepared_entries)))
    print("Excluded sequences: {}".format(len(excluded_entries)))
    print("Train split sequences: {}".format(len(train_keys)))
    print("Val split sequences: {}".format(len(val_keys)))
    print("Wrote {}".format(train_split_path))
    print("Wrote {}".format(val_split_path))
    print("Wrote {}".format(summary_path))


if __name__ == "__main__":
    main()
