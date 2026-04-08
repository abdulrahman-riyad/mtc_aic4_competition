import os

from lib.test.evaluation.data import BaseDataset, Sequence, SequenceList
from lib.mtc_utils import get_frame_paths, has_prepared_frames, load_split_entries, read_bbox_file, resolve_annotation_path


class MTCDataset(BaseDataset):
    """MTC-AIC4 evaluation dataset adapter for extracted frame folders."""

    def __init__(self, split="train", data_root=None, frames_dir=None, metadata_path=None, sequence_list_file=None):
        super().__init__()
        data_root = getattr(self.env_settings, "mtc_dir", None) if data_root is None else data_root
        frames_dir = getattr(self.env_settings, "mtc_frames_dir", None) if frames_dir is None else frames_dir
        metadata_path = getattr(self.env_settings, "mtc_metadata_path", None) if metadata_path is None else metadata_path

        if data_root is None or frames_dir is None or metadata_path is None:
            raise ValueError("MTC paths are not configured. Run tracking/create_default_local_file.py first.")

        self.data_root = data_root
        self.frames_dir = frames_dir
        self.metadata_path = metadata_path
        actual_split = split
        if split == "val":
            actual_split = "train"
            sequence_list_file = self.env_settings.mtc_val_split_path if sequence_list_file is None else sequence_list_file
        elif split == "train_subset":
            actual_split = "train"
            sequence_list_file = self.env_settings.mtc_train_split_path if sequence_list_file is None else sequence_list_file

        self.split = actual_split
        self.sequence_meta = load_split_entries(metadata_path, actual_split, sequence_list_file=sequence_list_file)
        if actual_split == "train":
            self.sequence_meta = self._filter_prepared_sequences(self.sequence_meta)
        self.sequence_list = list(self.sequence_meta.keys())

    def _filter_prepared_sequences(self, sequence_meta):
        filtered_meta = {}
        skipped = []
        for sequence_key, entry in sequence_meta.items():
            if has_prepared_frames(self.frames_dir, self.split, sequence_key, entry["n_frames"]):
                filtered_meta[sequence_key] = entry
            else:
                skipped.append(sequence_key)
        if skipped:
            print("Skipping {} MTC eval train sequences without complete extracted frames.".format(len(skipped)))
        return filtered_meta

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(sequence_key) for sequence_key in self.sequence_list])

    def _construct_sequence(self, sequence_key):
        entry = self.sequence_meta[sequence_key]
        frames = get_frame_paths(self.frames_dir, self.split, sequence_key, entry["n_frames"])
        if not frames or not os.path.isfile(frames[0]):
            raise FileNotFoundError(
                "Missing extracted frames for {}. Run tracking/prepare_mtc.py first.".format(sequence_key)
            )

        annotation_path = resolve_annotation_path(self.data_root, entry)
        object_class = entry["dataset"]

        if self.split == "train":
            if annotation_path is None or not os.path.isfile(annotation_path):
                raise FileNotFoundError("Missing MTC annotation for train sequence {}".format(sequence_key))
            ground_truth_rect = read_bbox_file(annotation_path)
            return Sequence(sequence_key, frames, "mtc", ground_truth_rect, object_class=object_class)

        if annotation_path is None or not os.path.isfile(annotation_path):
            raise FileNotFoundError(
                "Missing first-frame annotation for public leaderboard sequence {}".format(sequence_key)
            )
        init_bbox = read_bbox_file(annotation_path)[0].tolist()
        init_data = {0: {"bbox": init_bbox}}
        return Sequence(sequence_key, frames, "mtc", ground_truth_rect=None, init_data=init_data, object_class=object_class)

    def __len__(self):
        return len(self.sequence_list)
