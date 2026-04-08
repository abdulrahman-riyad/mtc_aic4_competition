import json
import os
from collections import OrderedDict

import pandas


def normalize_sequence_key(sequence_key):
    return sequence_key.replace("\\", "/").strip("/")


def load_split_entries(metadata_path, split, sequence_list=None, sequence_list_file=None):
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f, object_pairs_hook=OrderedDict)

    if split not in metadata:
        raise ValueError("Unknown MTC split: {}".format(split))

    entries = OrderedDict(
        (normalize_sequence_key(sequence_key), entry)
        for sequence_key, entry in metadata[split].items()
    )
    selected_keys = resolve_sequence_keys(entries, sequence_list=sequence_list, sequence_list_file=sequence_list_file)
    return OrderedDict((sequence_key, entries[sequence_key]) for sequence_key in selected_keys)


def resolve_sequence_keys(entries, sequence_list=None, sequence_list_file=None):
    if (sequence_list is not None) and (sequence_list_file is not None):
        raise ValueError("Set either sequence_list or sequence_list_file, not both.")

    if sequence_list_file is not None:
        with open(sequence_list_file, "r", encoding="utf-8") as f:
            sequence_list = [line.strip() for line in f.readlines() if line.strip()]

    if sequence_list is None:
        return list(entries.keys())

    normalized_keys = [normalize_sequence_key(sequence_key) for sequence_key in sequence_list]
    missing_keys = [sequence_key for sequence_key in normalized_keys if sequence_key not in entries]
    if missing_keys:
        raise ValueError("Unknown MTC sequence keys: {}".format(", ".join(missing_keys[:10])))
    return normalized_keys


def resolve_annotation_path(data_root, entry):
    annotation_path = entry.get("annotation_path")
    if annotation_path:
        return os.path.join(data_root, annotation_path.replace("/", os.sep))

    video_path = entry.get("video_path")
    if not video_path:
        return None

    inferred_path = os.path.join(
        data_root,
        os.path.dirname(video_path.replace("/", os.sep)),
        "annotation.txt",
    )
    if os.path.exists(inferred_path):
        return inferred_path
    return None


def read_bbox_file(annotation_path):
    boxes = pandas.read_csv(
        annotation_path,
        delimiter=",",
        header=None,
        dtype="float32",
        na_filter=False,
        low_memory=False,
    ).values
    return boxes.reshape(-1, 4)


def get_sequence_frame_dir(frames_dir, split, sequence_key):
    return os.path.join(frames_dir, split, *normalize_sequence_key(sequence_key).split("/"))


def get_frame_path(frame_dir, frame_id, extension=".jpg"):
    return os.path.join(frame_dir, "{:08d}{}".format(frame_id, extension))


def get_frame_paths(frames_dir, split, sequence_key, n_frames, extension=".jpg"):
    frame_dir = get_sequence_frame_dir(frames_dir, split, sequence_key)
    return [get_frame_path(frame_dir, frame_id, extension=extension) for frame_id in range(n_frames)]


def count_prepared_frames(frame_dir, extension=".jpg"):
    if not os.path.isdir(frame_dir):
        return 0
    extension = extension.lower()
    return len([name for name in os.listdir(frame_dir) if name.lower().endswith(extension)])


def has_prepared_frames(frames_dir, split, sequence_key, n_frames, extension=".jpg"):
    frame_dir = get_sequence_frame_dir(frames_dir, split, sequence_key)
    return count_prepared_frames(frame_dir, extension=extension) == n_frames
