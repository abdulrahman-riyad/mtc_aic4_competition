import os
import random
from collections import OrderedDict

import numpy as np
import torch

from .base_video_dataset import BaseVideoDataset
from lib.train.data import jpeg4py_loader
from lib.train.admin import env_settings
from lib.mtc_utils import count_prepared_frames, get_frame_path, get_sequence_frame_dir, load_split_entries, read_bbox_file, resolve_annotation_path


class MTC(BaseVideoDataset):
    """MTC-AIC4 dataset adapter for training on extracted frame folders."""

    def __init__(
        self,
        root=None,
        frames_dir=None,
        metadata_path=None,
        image_loader=jpeg4py_loader,
        split="train",
        sequence_list=None,
        sequence_list_file=None,
        data_fraction=None,
        multi_modal_vision=False,
        multi_modal_language=False,
        use_nlp=False,
    ):
        env = env_settings()
        root = getattr(env, "mtc_dir", None) if root is None else root
        frames_dir = getattr(env, "mtc_frames_dir", None) if frames_dir is None else frames_dir
        metadata_path = getattr(env, "mtc_metadata_path", None) if metadata_path is None else metadata_path

        if root is None or frames_dir is None or metadata_path is None:
            raise ValueError("MTC paths are not configured. Run tracking/create_default_local_file.py first.")

        actual_split = "train"
        if split == "val":
            sequence_list_file = getattr(env, "mtc_val_split_path", None) if sequence_list_file is None else sequence_list_file
        elif split == "train_split":
            sequence_list_file = getattr(env, "mtc_train_split_path", None) if sequence_list_file is None else sequence_list_file
        elif split != "train":
            raise ValueError("Unsupported MTC training split: {}".format(split))

        super().__init__("MTC", root, image_loader)
        self.frames_dir = frames_dir
        self.metadata_path = metadata_path
        self.split = actual_split

        self.sequence_meta = load_split_entries(
            metadata_path,
            actual_split,
            sequence_list=sequence_list,
            sequence_list_file=sequence_list_file,
        )
        self.sequence_meta = self._filter_prepared_sequences(self.sequence_meta)
        self.sequence_list = list(self.sequence_meta.keys())

        if data_fraction is not None:
            keep = max(1, int(len(self.sequence_list) * data_fraction))
            self.sequence_list = random.sample(self.sequence_list, keep)
            self.sequence_meta = OrderedDict(
                (sequence_key, self.sequence_meta[sequence_key]) for sequence_key in self.sequence_list
            )

        self.multi_modal_vision = multi_modal_vision
        self.multi_modal_language = multi_modal_language
        self.use_nlp = use_nlp

        self.class_list = sorted({entry["dataset"] for entry in self.sequence_meta.values()})
        self.seq_per_class = self._build_class_list()

    def _filter_prepared_sequences(self, sequence_meta):
        filtered_meta = OrderedDict()
        skipped = []
        for sequence_key, entry in sequence_meta.items():
            frame_dir = get_sequence_frame_dir(self.frames_dir, self.split, sequence_key)
            if count_prepared_frames(frame_dir) == entry["n_frames"]:
                filtered_meta[sequence_key] = entry
            else:
                skipped.append(sequence_key)
        if skipped:
            print("Skipping {} MTC train sequences without complete extracted frames.".format(len(skipped)))
        return filtered_meta

    def get_name(self):
        return "mtc"

    def has_class_info(self):
        return True

    def has_occlusion_info(self):
        return True

    def get_sequences_in_class(self, class_name):
        return self.seq_per_class[class_name]

    def _build_class_list(self):
        seq_per_class = {}
        for seq_id, sequence_key in enumerate(self.sequence_list):
            class_name = self.sequence_meta[sequence_key]["dataset"]
            seq_per_class.setdefault(class_name, []).append(seq_id)
        return seq_per_class

    def _get_entry(self, seq_id):
        return self.sequence_meta[self.sequence_list[seq_id]]

    def _get_sequence_frame_dir(self, seq_id):
        return get_sequence_frame_dir(self.frames_dir, self.split, self.sequence_list[seq_id])

    def _read_bb_anno(self, seq_id):
        entry = self._get_entry(seq_id)
        annotation_path = resolve_annotation_path(self.root, entry)
        if annotation_path is None or not os.path.isfile(annotation_path):
            raise FileNotFoundError("Missing MTC annotation for sequence {}".format(self.sequence_list[seq_id]))
        return torch.tensor(read_bbox_file(annotation_path))

    def get_sequence_info(self, seq_id):
        bbox = self._read_bb_anno(seq_id)
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid.clone().byte()
        return {"bbox": bbox, "valid": valid, "visible": visible}

    def _get_frame(self, seq_id, frame_id):
        frame_dir = self._get_sequence_frame_dir(seq_id)
        frame = self.image_loader(get_frame_path(frame_dir, frame_id))
        if self.multi_modal_vision:
            frame = np.concatenate((frame, frame), axis=-1)
        return frame

    def get_class_name(self, seq_id):
        return self._get_entry(seq_id)["dataset"]

    def get_frames(self, seq_id, frame_ids, anno=None):
        entry = self._get_entry(seq_id)
        frame_list = [self._get_frame(seq_id, frame_id) for frame_id in frame_ids]

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[frame_id, ...].clone() for frame_id in frame_ids]

        object_meta = OrderedDict(
            {
                "object_class_name": entry["dataset"],
                "motion_class": None,
                "major_class": None,
                "root_class": None,
                "motion_adverb": None,
            }
        )
        return frame_list, anno_frames, object_meta

    def get_annos(self, seq_id, frame_ids, anno=None):
        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[frame_id, ...].clone() for frame_id in frame_ids]
        return anno_frames
