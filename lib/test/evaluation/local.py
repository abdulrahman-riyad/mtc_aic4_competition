import os
from pathlib import Path

from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()
    workspace_dir = Path(__file__).resolve().parents[3]
    data_root = Path(os.environ.get("MTC_DATA_ROOT", workspace_dir / "data"))

    # Set your local paths here.

    settings.davis_dir = ''
    settings.got10k_lmdb_path = str(data_root / 'got10k_lmdb')
    settings.got10k_path = str(data_root / 'got10k')
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.lasot_extension_subset_path = str(data_root / 'lasot_extension_subset')
    settings.lasot_lmdb_path = str(data_root / 'lasot_lmdb')
    settings.lasot_path = str(data_root / 'lasot')
    settings.lasotlang_path = str(data_root / 'lasot')
    settings.mtc_dir = str(data_root)
    settings.mtc_frames_dir = str(data_root / 'mtc_frames')
    settings.mtc_metadata_path = str(data_root / 'metadata' / 'dataset_metadata.json')
    settings.mtc_train_split_path = str(data_root / 'metadata' / 'splits' / 'mtc_train_split.txt')
    settings.mtc_val_split_path = str(data_root / 'metadata' / 'splits' / 'mtc_val_split.txt')
    settings.network_path = str(workspace_dir / 'test' / 'networks')    # Where tracking networks are stored.
    settings.nfs_path = str(data_root / 'nfs')
    settings.otb_path = str(data_root / 'OTB2015')
    settings.otblang_path = str(data_root / 'otb_lang')
    settings.prj_dir = str(workspace_dir)
    settings.result_plot_path = str(workspace_dir / 'test' / 'result_plots')
    settings.results_path = str(workspace_dir / 'test' / 'tracking_results')    # Where to store tracking results
    settings.save_dir = str(workspace_dir)
    settings.segmentation_path = str(workspace_dir / 'test' / 'segmentation_results')
    settings.tc128_path = str(data_root / 'TC128')
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = str(data_root / 'tnl2k' / 'test')
    settings.tpl_path = ''
    settings.trackingnet_path = str(data_root / 'trackingnet')
    settings.uav_path = str(data_root / 'UAV123')
    settings.vot_path = str(data_root / 'VOT2019')
    settings.youtubevos_dir = ''

    return settings

