import csv
import random
import pandas as pd
from functools import partial
from typing import List, Tuple
import os

import numpy as np
import torchaudio
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import warnings

from tqdm import tqdm
warnings.filterwarnings("ignore")

import hydra
import pyrootutils
from omegaconf import DictConfig, OmegaConf
from argparse import ArgumentParser
from os.path import join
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
from src.models.visual_encoders.braven import BRAVEn
from src.sde.edm import EDM
from src.testing.samplers.separation_with_noise.daps_offscreen_cross_corr_full.sampler import DAPS
from src.testing.samplers.separation_with_noise.daps_offscreen_cross_corr_full.forward_operator import get_operator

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
        video = video.unsqueeze(0)
        video = video.cuda()
        with torch.no_grad():
            # input video should have dimensions B, T, H, W
            embedding = visual_encoder(video.squeeze(1), None, return_feats="all")
            embedding = embedding.permute(1, 0, 3, 2)
        return embedding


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
    elif speech_cfg.model.video_encoder == "braven":
        visual_encoder, video_transform = BRAVEn()
        visual_encoder.eval()
        visual_encoder.cuda()
    else:
        raise ValueError("Visual encoder unsupported.")

    speech_cfg.diffusion.inference.sampling_params.order = 1    
    noise_cfg.diffusion.inference.sampling_params.order = 1
    speech_cfg.diffusion.inference.sampling_params.Schurn = 0
    noise_cfg.diffusion.inference.sampling_params.Schurn = 0
    with hydra.initialize(version_base=None, config_path=f"../../configs/samplers/sep_enh/offscreen/"):
        daps_cfg = hydra.compose(config_name=f"daps_{args.loss_domain}_3_spk_new")
    cfg_weight = daps_cfg.cfg_weight
    speech_cfg.diffusion.inference.sampling_params.T = daps_cfg.diffusion_scheduler_config.num_steps
    speech_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = daps_cfg.diffusion_scheduler_config.sigma_min
    noise_cfg.diffusion.inference.sampling_params.T = daps_cfg.diffusion_scheduler_config.num_steps
    noise_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = daps_cfg.diffusion_scheduler_config.sigma_min
    opertator = get_operator("mix_" + args.loss_domain + "_loss")
    posterior_sampler = daps_cfg["posterior_sampler"]
    daps_cfg[posterior_sampler].mcmc_sampler_config.speech_speech_loss = args.cos_sim_ss
    daps_cfg[posterior_sampler].mcmc_sampler_config.speech_noise_loss = args.cos_sim_sn
    sampler = DAPS(daps_cfg["annealing_scheduler_config"],
                    speech_cfg,
                    noise_cfg,
                    daps_cfg[posterior_sampler]["mcmc_sampler_config"])

    fieldnames = ["sisdr_est", "pesq_est", "estoi_est", 
                  "sisdr_mix", "pesq_mix", "estoi_mix",]
                    
    outdir = os.path.dirname(args.mixtures_dir)
    models_names = speech_cfg.ckpt_path.split('/')[-5] + "__" + noise_cfg.ckpt_path.split('/')[-5]
    if args.outdir_name == "":
        outdir = os.path.join(outdir, "results", args.loss_domain, models_names)
    else:
        outdir = os.path.join(outdir, "results", args.loss_domain+'_'+args.outdir_name, models_names)
    os.makedirs(outdir, exist_ok=True)
    
    results_filename1 = os.path.join(outdir, "results_s1.csv")
    results_filename2 = os.path.join(outdir, "results_s2.csv")
    results_filename3 = os.path.join(outdir, "results_s3.csv")

    mixtures_csv = os.path.join(args.mixtures_dir, "mixtures.csv")
    mixtures_info = []
    with open(mixtures_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mixtures_info.append(row)
    
    
    with open(results_filename1, 'a') as f1, open(results_filename2, 'a') as f2, open(results_filename3, 'a') as f3:
        writer1 = csv.DictWriter(f1, fieldnames=fieldnames)
        writer2 = csv.DictWriter(f2, fieldnames=fieldnames)
        writer3 = csv.DictWriter(f3, fieldnames=fieldnames)

        for i, (info) in tqdm(enumerate(mixtures_info)):

            outdir_mix = os.path.join(outdir, "separated_files", f"mix_{i+1}")
            if os.path.exists(outdir_mix) and len(os.listdir(outdir_mix)) > 0:
                continue
            if i == 0:
                writer1.writeheader()
                writer2.writeheader()
                writer3.writeheader()
            os.makedirs(outdir_mix, exist_ok=True)
            
            video1_path = os.path.join(args.mixtures_dir, "mixtures", f"mix_{i+1}", "mouthcrop1.npz")
            video2_path = os.path.join(args.mixtures_dir, "mixtures", f"mix_{i+1}", "mouthcrop2.npz")
            video3_path = os.path.join(args.mixtures_dir, "mixtures", f"mix_{i+1}", "mouthcrop3.npz")

            clean1, fs = torchaudio.load(info["clean1"])
            clean1 = clean1[:, int(info["clean1_start"]):int(info["clean1_end"])]
            clean1 = clean1 / 1.1 / clean1.abs().max()
            clean2, fs = torchaudio.load(info["clean2"])
            clean2 = clean2[:, int(info["clean2_start"]):int(info["clean2_end"])]
            clean3, fs = torchaudio.load(info["clean3"])
            clean3 = clean3[:, int(info["clean3_start"]):int(info["clean3_end"])]
            clean = torch.cat((clean1, clean2, clean3), dim=0)

            noise, fs = torchaudio.load(info["noise"])
            if noise.size(0) > 1:
                noise = noise.mean(dim=0, keepdim=True)
            noise = noise[:, int(info["noise_start"]):int(info["noise_end"])]
            noise = noise / 1.1 / noise.abs().max()

            sir = 0
            snr = float(info["snr"])
            intrf_gain2 = clean1.std() / clean2.std() * 10 ** (-sir/20)
            intrf_gain3 = clean1.std() / clean3.std() * 10 ** (-sir/20)
            noise_gain = clean1.std() / noise.std() * 10 ** (-snr/20)

            mixture = clean1 + intrf_gain2 * clean2 + intrf_gain3 * clean3 + noise_gain * noise
            mixture = mixture.cuda()

            video1 = np.load(video1_path)["data"]
            video1 = video_transform(video1)
            video2 = np.load(video2_path)["data"]
            video2 = video_transform(video2)
            video3 = np.load(video3_path)["data"]
            video3 = video_transform(video3)
            
            vis_feat1 = get_visual_embeddings(video1, visual_encoder)
            vis_feat2 = get_visual_embeddings(video2, visual_encoder)
            vis_feat3 = get_visual_embeddings(video3, visual_encoder)
            vis_feat = torch.cat([vis_feat1, vis_feat2], dim=0)
            # vis_feat = torch.cat([vis_feat1, vis_feat2, vis_feat3], dim=0)
            num_speakers = 3

            shape = (1, num_speakers+1, mixture.size(-1))
            init_sources = sampler.get_start(shape, vis_feat.device)
            mixture = mixture.unsqueeze(1)
            est = sampler.sample(speech_ema_model, noise_ema_model, init_sources, opertator, mixture, vis_feat, cfg_weight, args.loss_domain, verbose=True)
            est = est.squeeze(0)
            mixture = mixture.squeeze(1)
            est_n = est[-1:].cpu()
            est_n = est_n / 1.1 / est_n.abs().max()
            torchaudio.save(os.path.join(outdir_mix, f"est_n.wav"), est_n, 16000)
            est = est[:num_speakers].cpu()
            est = est / 1.1 / est.abs().max(dim=-1, keepdim=True).values
            mixture = mixture / 1.1 / mixture.abs().max()
            mixture = mixture.cpu()

            sisdr_est = scale_invariant_signal_distortion_ratio(est, clean).numpy()
            sisdr_mix = scale_invariant_signal_distortion_ratio(mixture.repeat(num_speakers, 1), clean).numpy()
            
            # torchaudio.save(os.path.join(outdir_mix, f"mix.wav"), mixture, 16000)
            for j in range(num_speakers):                
                # save estimated
                torchaudio.save(os.path.join(outdir_mix, f"est{j+1}.wav"), est[j:j+1], 16000)

            resample = torchaudio.transforms.Resample(16000, 8000)
            est = est.numpy()
            clean = clean.numpy()
            mixture = mixture.squeeze(0).numpy()
            pesq_mix = [pesq(16000, s, mixture) for s in clean]
            pesq_est = [pesq(16000, clean[i], est[i]) for i in range(num_speakers)]
            estoi_mix = [stoi(s, mixture, 16000, extended=True) for s in clean]
            estoi_est = [stoi(clean[i], est[i], 16000, extended=True) for i in range(num_speakers)]

            for j, (writer, f) in enumerate(zip([writer1, writer2, writer3], [f1, f2, f3])):
                writer.writerow({
                    "sisdr_est": f"{sisdr_est[j]: .2f}",
                    "pesq_est": f"{pesq_est[j]: .2f}",
                    "estoi_est": f"{estoi_est[j]: .2f}",
                    "sisdr_mix": f"{sisdr_mix[j]: .2f}",
                    "pesq_mix": f"{pesq_mix[j]: .2f}",
                    "estoi_mix": f"{estoi_mix[j]: .2f}",
                })
                f.flush()


def load_cfg(args, model_type="speech"):
    assert model_type in ["speech", "noise"]
    if model_type == "speech":
        run_dir = args.speech_run_name
    else:
        run_dir = args.noise_run_name

    config_path = join(run_dir, ".hydra")
    ckpt_dir = join(run_dir, "checkpoints")
    ckpt_path = glob(f"{ckpt_dir}/epoch=*.ckpt")[0]

    cfg = yaml.safe_load(Path(join(config_path, "config.yaml")).read_text())
    hydra_cfg = yaml.safe_load(Path(join(config_path, "hydra.yaml")).read_text())
    hydra_cfg = OmegaConf.create(hydra_cfg["hydra"])

    cfg["ckpt_path"] = ckpt_path
    cfg["logger"] = None
     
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
    # parser.add_argument("--noise_run_name", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/noise_prior_wham_res_block=2/runs/2025-06-30_14-47-08/", required=False, help='Directory containing the run logs')
    parser.add_argument("--mixtures_dir", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/3spk/vox2+dns/", help='directory with noisy speech mixtures')
    parser.add_argument("--loss_domain", type=str, default="freq", choices=["time", "freq"])
    parser.add_argument("--outdir_name", type=str, default="cos_sim_ss")
    parser.add_argument("--cos_sim_ss", action='store_true', default=False, help='whether to drop video input')
    parser.add_argument("--cos_sim_sn", action='store_true', default=False, help='whether to drop video input')

    args = parser.parse_args()

    speech_cfg = load_cfg(args, "speech")
    noise_cfg = load_cfg(args, "noise")

    evaluate(args, speech_cfg, noise_cfg)
    