import csv
import random
import subprocess
import time
from jax import config
import pandas as pd
from functools import partial
from typing import List, Tuple
import os

import numpy as np
import torchaudio
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import warnings

import torchvision
from tqdm import tqdm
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
from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio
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
from src.models.visual_encoders.avhubert import AVHubertFinetuned
from src.models.visual_encoders.braven import BRAVEn
from src.sde.edm import EDM
from src.testing.samplers.separation_with_noise.dps_new import EulerHeunSamplerDPS
from src.testing.samplers.separation_with_noise.daps_real_video.sampler import DAPS
from src.testing.samplers.separation_with_noise.daps_real_video.forward_operator import get_operator
from src.testing.compute_dnsmos import compute_dnnmos

log = utils.get_pylogger(__name__)

random.seed(42)

def load_model(ckpt_path):
    assert ckpt_path
    ema_model = torch.load(ckpt_path, map_location="cpu", weights_only=False)["ema"]
    ema_model = ema_model.cuda()
    ema_model.eval()
    ema_model.inplace_lerp = partial(ema_model.inplace_lerp.func, auto_move_device=True, coerce_dtype=False)
    ema_model.inplace_copy = partial(ema_model.inplace_copy.func, auto_move_device=True, coerce_dtype=False)
    log.info("Model loaded successfully!")
    return ema_model


def get_visual_embeddings(video, visual_encoder):
        """
        Get visual embeddings from the visual encoder
        Args:
            video (Tensor): (B,C,T,H,W) video tensor
        Returns:
            embedding (Tensor): (B, T, D) visual embeddings
        """
        if video is None:
            return
        if not torch.is_tensor(video):
            video = torch.tensor(video).float()
        if video.size(0) % 4 != 0:          # we need to make sure the video length is divisible by 4 for the integration with the audio in the denoiser network
            pad_size = 4 - video.size(0) % 4
            video = torch.nn.functional.pad(video, (0, 0, 0, 0, 0, pad_size), mode='constant', value=0)
            mask_false = torch.ones(1, video.size(0) - pad_size).bool()
            mask_true = torch.zeros(1, pad_size).bool()
            mask = torch.cat([mask_false, mask_true], dim=1).cuda()
            mask = mask.unsqueeze(1)
        else:
            mask = None
        video = video.unsqueeze(0)
        video = video.cuda()
        with torch.no_grad():
            # input video should have dimensions B, T, H, W
            embedding = visual_encoder(video.squeeze(1), mask, return_feats="all")
            embedding = embedding.permute(1, 0, 3, 2)
        return embedding


def read_audio(path):
    _, audio, metadata = torchvision.io.read_video(path, pts_unit='sec')
    assert metadata['audio_fps'] == 16000
    if audio.size(0) > 1:
        audio = audio.mean(axis=0, keepdim=True)
    return audio


def evaluate(args, speech_cfg: DictConfig, noise_cfg: DictConfig) -> Tuple[dict, dict]:
    """Evaluates given checkpoint on a datamodule testset.

    This method is wrapped in optional @task_wrapper decorator, that controls the behavior during
    failure. Useful for multiruns, saving info about the crash, etc.

    Args:
        cfg (DictConfig): Configuration composed by Hydra.

    Returns:
        Tuple[dict, dict]: Dict with metrics and dict with all instantiated objects.
    """

    # Load EMA checkpoint for speech prior
    assert speech_cfg.ckpt_path
    print(f"Loading speech prior checkpoint from {speech_cfg.ckpt_path}")
    speech_ema_model = load_model(speech_cfg.ckpt_path)
    print("Model loaded successfully!\n")

    # Load EMA checkpoint for noise prior
    assert noise_cfg.ckpt_path
    print(f"Loading noise prior checkpoint from {noise_cfg.ckpt_path}")
    noise_ema_model = load_model(noise_cfg.ckpt_path)
    print("Model loaded successfully!")


    # Visual encoder for speech prior
    audio_only = "av" not in speech_cfg.model.diffusion_backbone._target_

    if speech_cfg.model.video_encoder is None or audio_only:
        visual_encoder, video_transform = None, None
    elif speech_cfg.model.video_encoder == "avhubert":
        visual_encoder, video_transform = AVHubertFinetuned()
    elif speech_cfg.model.video_encoder == "braven":
        visual_encoder, video_transform = BRAVEn()
        visual_encoder.eval()
        visual_encoder.cuda()
    else:
        raise ValueError("Visual encoder unsupported.")
    

    # In reality the speech and noise constituents use the same SDE, but here we define two because
    # the speech and noise have different preconditioning (cskip etc) which are implemented in the SDE objects
    speech_sde = EDM(speech_cfg.diffusion.sde_hp)
    noise_sde = EDM(noise_cfg.diffusion.sde_hp)
    
    if args.inverse_sampler == 'dps':
        speech_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = 4
        speech_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = 1e-5
        speech_cfg["diffusion"]["inference"]["sampling_params"]["T"] = 401
        speech_cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = param_grid["Schurn"]
        noise_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = 4
        noise_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = 1e-5
        noise_cfg["diffusion"]["inference"]["sampling_params"]["T"] = 401
        noise_cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = 30
        zeta = 0.5
        if "wham" in noise_cfg.ckpt_path:
            cfg_weight = 0.5
        else:
            cfg_weight = 0.8

        sampler = EulerHeunSamplerDPS(speech_ema_model, noise_ema_model, speech_sde, noise_sde, speech_cfg, noise_cfg)

    elif args.inverse_sampler == 'daps':
        if args.num_spks == 1:
            config_path = '../configs_new/samplers/enh'
            config_file = 'daps_freq'
        elif args.num_spks == 2:
            config_path = '../configs_new/samplers/sep_enh'
            config_file = 'daps_freq_2_spk_new'
        elif args.num_spks == 3:
            config_path = '../configs_new/samplers/sep_enh'
            config_file = 'daps_freq_3_spk_new'
        else:
            raise ValueError("num_spks must be 1, 2, or 3.")
        speech_cfg.diffusion.inference.sampling_params.order = 1    
        noise_cfg.diffusion.inference.sampling_params.order = 1  
        if args.zero_schurn:
            speech_cfg.diffusion.inference.sampling_params.Schurn = 0
            noise_cfg.diffusion.inference.sampling_params.Schurn = 0
        with hydra.initialize(version_base=None, config_path=config_path):
            daps_cfg = hydra.compose(config_name=config_file)
            OmegaConf.set_struct(daps_cfg, False)
        cfg_weight = daps_cfg.cfg_weight
        speech_cfg.diffusion.inference.sampling_params.T = daps_cfg.diffusion_scheduler_config.num_steps
        speech_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = daps_cfg.diffusion_scheduler_config.sigma_min
        noise_cfg.diffusion.inference.sampling_params.T = daps_cfg.diffusion_scheduler_config.num_steps
        noise_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = daps_cfg.diffusion_scheduler_config.sigma_min
        opertator = get_operator("mix_" + args.loss_domain + "_loss")
        posterior_sampler = daps_cfg["posterior_sampler"]
        daps_cfg[posterior_sampler].mcmc_sampler_config.ct_sn_gain = args.ct_sn_gain
        sampler = DAPS(daps_cfg["annealing_scheduler_config"],
                        speech_cfg,
                        noise_cfg,
                        daps_cfg[posterior_sampler]["mcmc_sampler_config"])
                    

    mixture = read_audio(os.path.join(args.video_root, 'input.mp4'))
    mixture = mixture / 1.1 / mixture.abs().max()
    mixture = mixture.cuda()
    
    vis_feat = []
    for i in range(args.num_spks):
        video = np.load(os.path.join(args.video_root, f'mouthroi{i+1}.npz'))["data"]
        video = video_transform(video)
        num_frames = video.shape[0]
        vis_feat.append(get_visual_embeddings(video, visual_encoder))
    vis_feat = torch.cat(vis_feat, dim=0)
    num_speakers = vis_feat.size(0)

    if mixture.size(1) / 640 >= num_frames:
        mixture = mixture[:, :num_frames*640]
    else:
        mixture = torch.nn.functional.pad(mixture, (0, num_frames*640 - mixture.size(1)), mode='constant', value=0)

    start = time.time()
    if args.inverse_sampler == 'dps':
        est = sampler.separate(vis_feat, mixture, num_speakers, zeta, cfg_weight, vis_feat.device, None)
    elif args.inverse_sampler == 'daps':
        shape = (1, num_speakers+1, mixture.size(-1))
        init_sources = sampler.get_start(shape, vis_feat.device)
        # loss_domain = "time"
        mixture = mixture.unsqueeze(1)
        # clean_sources = {'speech': torch.stack((clean1, intrf_gain * clean2), dim=1).cuda(), 'noise': torch.zeros_like(noise.unsqueeze(1).cuda())}
        clean_sources = None
        est = sampler.sample(speech_ema_model, noise_ema_model, init_sources, opertator, mixture, vis_feat, cfg_weight, args.loss_domain, clean_sources, verbose=True)
    print(f"Sampling took {time.time() - start: .2f} seconds")
    est = est.cpu()
    est = est / 1.1 / est.abs().max(dim=-1, keepdim=True).values
    
    outdir = os.path.join(args.video_root ,"ssnaps")
    os.makedirs(outdir, exist_ok=True)
    for i in range(num_speakers):
        outaudio_path = os.path.join(outdir, f"enhanced{i+1}.wav")
        torchaudio.save(outaudio_path, est[:, i], 16000)
        outvid_path = os.path.join(outdir, f"enhanced{i+1}.mp4")
        spk_video_path = os.path.join(args.video_root, f'video_tracked{i+1}.mp4')
        subprocess.call(f"ffmpeg -loglevel error -y -i {spk_video_path} \
            -i {outaudio_path} \
            -c:v copy -map 0:v:0 -map 1:a:0 \
            {outvid_path}", shell=True)

    # if num_sources > num_speakers:
    noise = est[0, num_speakers:]
    torchaudio.save(os.path.join(outdir, f"estimated_noise.wav"), noise, 16000)


def load_cfg(args, model_type="speech", metric=None):
    assert model_type in ["speech", "noise"]
    if model_type == "speech":
        run_dir = args.speech_run_name
    else:
        run_dir = args.noise_run_name

    config_path = join(run_dir, ".hydra")
    ckpt_path = join(run_dir, "checkpoints")
    if metric in ["pesq", "sisdr"]:
        ckpt_path = glob(f"{ckpt_path}/{metric}*=*.ckpt")[0]
    else:
        ckpt_path = glob(f"{ckpt_path}/epoch=*.ckpt")[0]

    cfg = yaml.safe_load(Path(join(config_path, "config.yaml")).read_text())
    hydra_cfg = yaml.safe_load(Path(join(config_path, "hydra.yaml")).read_text())
    hydra_cfg = OmegaConf.create(hydra_cfg["hydra"])

    cfg["ckpt_path"] = ckpt_path
    cfg["logger"] = None
     
    # if model_type == "speech":
    #     cfg["data"]["voxceleb2"] = None
    cfg["diffusion"]["inference"]["mode"] = "separation"
    cfg["diffusion"]["inference"]["treshold_on_grads"] = False
    cfg["diffusion"]["inference"]["data_consistency"] = False
    cfg["diffusion"]["inference"]["rec_loss_domain"] = "freq"

    # Resolve hydra config
    def hydra_resolver(x):
        elements = x.split(".")
        _hydra_cfg = hydra_cfg
        for element in elements:
            _hydra_cfg = _hydra_cfg[element]
        return _hydra_cfg
    OmegaConf.register_new_resolver(f"{model_type}_hydra", hydra_resolver)
    cfg = OmegaConf.create(cfg)
    return cfg


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--speech_run_name", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/speech_prior_vox2_braven/runs/2025-07-29_03-36-18/", required=False, help='Directory containing the run logs')
    parser.add_argument("--noise_run_name", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/noise_prior_dnsmos_daps/runs/2025-11-27_04-11-31/", required=False, help='Directory containing the run logs')
    parser.add_argument("--video_root", type=str, default="real_videos/processed/cnn_1_cXO5vUUXmxE", help='directory of the noisy speech mixture video')
    parser.add_argument("--num_spks", type=int, default=2, help='number of speakers to separate (excluding noise)')
    parser.add_argument("--inverse_sampler", type=str, default="daps", choices=["dps", "daps"])
    parser.add_argument("--loss_domain", type=str, default="freq", choices=["time", "freq"])
    parser.add_argument("--zero_schurn", action='store_true', default=True)
    parser.add_argument("--ct_sn_gain", type=int, default=5, help='whether to drop video input')

    args = parser.parse_args()

    speech_cfg = load_cfg(args, "speech", "pesq")
    noise_cfg = load_cfg(args, "noise")

    evaluate(args, speech_cfg, noise_cfg)
    