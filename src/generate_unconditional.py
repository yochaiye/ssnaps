import csv
import pandas as pd
from functools import partial
from typing import List, Tuple
import os

import numpy as np
import torchaudio
from tqdm import tqdm
# os.environ['CUDA_VISIBLE_DEVICES'] = '2'
import warnings
warnings.filterwarnings("ignore")

import hydra
import pyrootutils
from torch.utils.data import DataLoader
from lightning import Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf
from argparse import ArgumentParser
from os.path import join, abspath
import yaml
from pathlib import Path
from glob import glob

import warnings
import torch
import os
from sklearn.model_selection import ParameterGrid
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio, permutation_invariant_training, pit_permutate
from pesq import pesq
from pystoi import stoi

pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/pyrootutils
# ------------------------------------------------------------------------------------ #

from src import utils
from src.models.lightning_model import Diffusion
from src.models.visual_encoders.avhubert import AVHubertFinetuned

log = utils.get_pylogger(__name__)


def generate(cfg: DictConfig) -> Tuple[dict, dict]:
    """Evaluates given checkpoint on a datamodule testset.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    Args:
        cfg (DictConfig): Configuration composed by Hydra.

    Returns:
        Tuple[dict, dict]: Dict with metrics and dict with all instantiated objects.
    """

    assert cfg.ckpt_path
    log.info(f"Loading checkpoint from {cfg.ckpt_path}")
    ema_model = torch.load(cfg.ckpt_path, map_location="cpu", weights_only=False)["ema"]
    ema_model = ema_model.cuda()
    ema_model.eval()
    ema_model.inplace_lerp = partial(ema_model.inplace_lerp.func, auto_move_device=True, coerce_dtype=False)
    ema_model.inplace_copy = partial(ema_model.inplace_copy.func, auto_move_device=True, coerce_dtype=False)
    log.info("Model loaded successfully!")


    # visual encoder
    audio_only = "av" not in cfg.model.diffusion_backbone._target_

    if cfg.model.video_encoder == "avhubert" and not audio_only:
        log.info(f"Instantiating visual encoder")
        visual_encoder, video_transform = AVHubertFinetuned()
    else:
        visual_encoder, video_transform = None, None
    
    log.info(f"Instantiating model")
    diffusion_backbone = ema_model
    
    cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = 5
    cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = 1e-5
    cfg["diffusion"]["inference"]["sampling_params"]["T"] = 401
    cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = 30

    model = Diffusion(diffusion_backbone, visual_encoder, cfg).cuda()
    outdir = os.path.join("test_results", "unconditional")
    os.makedirs(outdir, exist_ok=True)

    mouthroi_path = args.video_path.replace("/mp4", "/mouth_crops").replace(".mp4", ".npz")
    mouthroi = np.load(mouthroi_path)["data"][:100]
    mouthroi = video_transform(mouthroi)
    mouthroi = mouthroi.unsqueeze(0)


    # if video is None:
    #     audio_len=self.args.data.audio_len
    #     shape = (self.args.data.num_val_audio, audio_len)
    # else:

    video_len = mouthroi.size(2)
    audio_len = video_len * 640
    shape = (mouthroi.size(0), audio_len)
    
    # get visual embeddings
    vid_feat = model.get_visual_embeddings(mouthroi)

    # sample audio conditioned on video = 
    generated_audio = model.sampler.predict_unconditional(vid_feat, shape, model.device)
    generated_audio = generated_audio / 1.1 / generated_audio.abs().max()
    generated_audio = generated_audio / 1.1 / generated_audio.abs().max()

    generated_audio = generated_audio.cpu()
    torchaudio.save(os.path.join(outdir, "generated_audio.wav", generated_audio, 16000))

    print("Generation complete!")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run_name", type=str, default="/dsi/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/speech_prior_lrs3_concat/runs/2025-06-12_12-25-14/", required=False, help='Directory containing the run logs')
    parser.add_argument("--video_path", type=str, default="/dsi/gannot-lab2/datasets2/VoxCeleb2/dev/mp4/id00164/5sIXIsUtgf0/00025.mp4")
    # parser.add_argument("--exp_name", type=str, default="unconditional")


    args = parser.parse_args()

    # root_dir = pyrootutils.find_root(search_from=__file__, indicator=".project-root")
    # run_dir = join(root_dir, args.run_name)
    run_dir = args.run_name

    config_path = join(run_dir, ".hydra")
    ckpt_path = join(run_dir, "checkpoints")
    ckpt_path = glob(f"{ckpt_path}/epoch=*.ckpt")[0]

    cfg = yaml.safe_load(Path(join(config_path, "config.yaml")).read_text())
    hydra_cfg = yaml.safe_load(Path(join(config_path, "hydra.yaml")).read_text())
    hydra_cfg = OmegaConf.create(hydra_cfg["hydra"])

    cfg["ckpt_path"] = ckpt_path
    cfg["logger"] = None
     
    cfg["data"]["voxceleb2"] = None
    cfg["diffusion"]["inference"]["mode"] = "unconditional"
    # cfg["model"]["params"]["log_dir"] = run_dir
    # cfg["model"]["params"]["run_name"] = args.run_name

    # Resolve hydra config
    def hydra_resolver(x):
        elements = x.split(".")
        _hydra_cfg = hydra_cfg
        for element in elements:
            _hydra_cfg = _hydra_cfg[element]
        return _hydra_cfg
    OmegaConf.register_new_resolver("hydra", hydra_resolver)
    cfg = OmegaConf.create(cfg)

    generate(cfg)
    