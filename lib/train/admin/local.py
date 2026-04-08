import os
from pathlib import Path


class EnvironmentSettings:
    def __init__(self):
        workspace_dir = Path(__file__).resolve().parents[3]
        data_root = Path(os.environ.get("MTC_DATA_ROOT", workspace_dir / "data"))

        self.workspace_dir = str(workspace_dir)    # Base directory for saving network checkpoints.
        self.tensorboard_dir = str(workspace_dir / "tensorboard")    # Directory for tensorboard files.
        self.pretrained_networks = str(workspace_dir / "pretrained_networks")
        self.lasot_dir = str(data_root / "lasot")
        self.vasttrack_dir = str(data_root / "vasttrack")
        self.got10k_dir = str(data_root / "got10k" / "train")
        self.lasot_lmdb_dir = str(data_root / "lasot_lmdb")
        self.got10k_lmdb_dir = str(data_root / "got10k_lmdb")
        self.trackingnet_dir = str(data_root / "trackingnet")
        self.trackingnet_lmdb_dir = str(data_root / "trackingnet_lmdb")
        self.coco_dir = str(data_root / "coco")
        self.coco_lmdb_dir = str(data_root / "coco_lmdb")
        self.mtc_dir = str(data_root)
        self.mtc_frames_dir = str(data_root / "mtc_frames")
        self.mtc_metadata_path = str(data_root / "metadata" / "dataset_metadata.json")
        self.mtc_train_split_path = str(data_root / "metadata" / "splits" / "mtc_train_split.txt")
        self.mtc_val_split_path = str(data_root / "metadata" / "splits" / "mtc_val_split.txt")
        self.imagenet1k_dir = str(data_root / "imagenet1k")
        self.imagenet22k_dir = str(data_root / "imagenet22k")
        self.lvis_dir = ''
        self.sbd_dir = ''
        self.imagenet_dir = str(data_root / "vid")
        self.imagenet_lmdb_dir = str(data_root / "vid_lmdb")
        self.imagenetdet_dir = ''
        self.ecssd_dir = ''
        self.hkuis_dir = ''
        self.msra10k_dir = ''
        self.davis_dir = ''
        self.youtubevos_dir = ''
        self.depthtrack_dir = str(data_root / "depthtrack" / "train")
        self.lasher_dir = str(data_root / "lasher" / "trainingset")
        self.visevent_dir = str(data_root / "visevent" / "train")
        self.refcoco_dir = str(data_root / "refcoco")
        self.tnl2k_dir = str(data_root / "tnl2k" / "train")
        self.otb99_dir = str(data_root / "otb_lang")
