import csv
import math
import pickle
import random
from matplotlib import pyplot as plt
import pandas as pd
from functools import partial
from typing import List, Tuple
import os

import numpy as np
import torchaudio
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import warnings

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

log = utils.get_pylogger(__name__)

random.seed(42)

def estimate_noise_level(x):
    window = torch.hann_window(510, periodic=True).to(x.device)
    X = torch.stft(x, n_fft=510, hop_length=160, return_complex=True, window=window)
    X = X.abs()**2
    estimated_sigma = torch.sqrt(X[:, -40:].mean(dim=[1, 2]) / (window**2).sum())
    return estimated_sigma

import torch
import torchaudio

def spectral_flatness(magnitude, eps=1e-12):
    """
    magnitude: Tensor [freq, frames]
    returns:   Tensor [frames]
    """
    geo_mean = torch.exp(torch.mean(torch.log(magnitude + eps), dim=0))
    arith_mean = torch.mean(magnitude, dim=0)
    return geo_mean / (arith_mean + eps)


def detect_white_noise(
    waveform,
    n_fft=400,
    hop_length=160,
    flatness_threshold=0.5,
    stationarity_threshold=0.02,
    device="cpu",
):
    """
    waveform: Tensor [1, T] or [T]
    returns: (noise_present, diagnostics)
    """

    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    waveform = waveform.to(device)

    # STFT
    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        window=torch.hann_window(n_fft, device=device),
        return_complex=True
    )

    magnitude = torch.abs(stft)[0]  # [freq, frames]

    # Spectral flatness per frame
    sfm = spectral_flatness(magnitude)

    # Statistics
    mean_sfm = sfm.mean().item()
    var_sfm = sfm.var(unbiased=False).item()

    # noise_present = (
    #     mean_sfm > flatness_threshold
    #     and var_sfm < stationarity_threshold
    # )

    noise_present = mean_sfm > flatness_threshold

    diagnostics = {
        "mean_spectral_flatness": mean_sfm,
        "var_spectral_flatness": var_sfm,
        "flatness_per_frame": sfm.detach().cpu(),
    }

    return noise_present, diagnostics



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


def evaluate(args, speech_cfg: DictConfig) -> Tuple[dict, dict]:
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
    model = load_model(speech_cfg.ckpt_path)
    print("Model loaded successfully!\n")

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
     

    T = 100
    t = torch.arange(0, T+1)
    sigma_max = 4
    sigma_min = 1e-5
    rho = 10
    speech_cfg.diffusion.sde_hp.sigma_max = sigma_max
    speech_cfg.diffusion.sde_hp.rho = rho
    sde = EDM(speech_cfg.diffusion.sde_hp)
    # sigma = (sigma_max**(1/rho) + t/(T-1) *(sigma_min**(1/rho) - sigma_max**(1/rho)))**rho
    # sigma = sigma.view(T+1, 1, 1)

    mixtures_info = []
    with open(args.mixtures_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mixtures_info.append(row)

    classifier_fg_weights = [0, 0.5, 0.8, 1, 2]
    sigmas = torch.tensor([0.01, 0.008, 0.005])
    # sigmas = torch.tensor([0.01, 0.008, 0.005, 0.003, 0.001])
    
    sisdr_orig = np.zeros((len(mixtures_info), args.num_spks))
    pesq_orig = np.zeros((len(mixtures_info), args.num_spks))
    estoi_orig = np.zeros((len(mixtures_info), args.num_spks))
    sisdr_est = np.zeros((len(mixtures_info), args.num_spks, len(classifier_fg_weights), len(sigmas)))
    pesq_est = np.zeros((len(mixtures_info), args.num_spks, len(classifier_fg_weights), len(sigmas)))
    estoi_est = np.zeros((len(mixtures_info), args.num_spks, len(classifier_fg_weights), len(sigmas)))
    is_there_gaussian_noise = []

    clean_root = args.mixtures_csv.replace('.csv', '')
    for i, batch in enumerate(mixtures_info):
        # if i < 25:
        #     continue
        info = mixtures_info[i]
        is_there_gaussian_noise.append([])
        clean = []
        est = []
        vis_feat = []
        resample = torchaudio.transforms.Resample(16000, 8000)
        for spk in range(args.num_spks):
            clean_path = os.path.join(clean_root, f'mix_{i+1}', f'clean{spk+1}.wav')
            enhanced_path = os.path.join(args.enhanced_dir, f'mix_{i+1}', f'est{spk+1}.wav')
            video_path = os.path.join(clean_root, f"mix_{i+1}", f"mouthcrop{spk+1}.npz")
            clean_spk, _ = torchaudio.load(clean_path)
            est_spk, _ = torchaudio.load(enhanced_path)
            video = np.load(video_path)["data"]
            video = video_transform(video)
            vis_feat_spk = get_visual_embeddings(video, visual_encoder)
            clean.append(clean_spk)
            est.append(est_spk)
            vis_feat.append(vis_feat_spk)
        clean = torch.stack(clean)
        clean_8k = resample(clean).squeeze(1).numpy()
        est = torch.stack(est).cuda()
        est_8k = resample(est.cpu()).squeeze(1).numpy()
        vis_feat = torch.cat(vis_feat).cuda()
        sigmas = sigmas.cuda()
        
        for spk in range(args.num_spks):
            est_spk = est[spk:spk+1]
            noise_present, _ = detect_white_noise(est_spk[0])
            is_there_gaussian_noise[i].append(noise_present)
            if args.detect_sigma and noise_present:
                actual_sigma = estimate_noise_level(est_spk[0]).item()
                updated_sigmas = actual_sigma * torch.ones_like(sigmas)
                sigmas_to_denoise = updated_sigmas
                est_noised = est_spk.repeat(len(sigmas), 1, 1)
                # updated_sigmas = sigmas.clone()
                # updated_sigmas[sigmas > measured_sigma] = sigmas[sigmas > measured_sigma] - measured_sigma
                # updated_sigmas[sigmas < measured_sigma] = measured_sigma - sigmas[sigmas < measured_sigma]
                # sigmas_to_denoise = updated_sigmas
                # est_noised = est_spk + updated_sigmas.view(len(sigmas), 1, 1) * torch.randn_like(est_spk)
            else:
                est_noised = est_spk + sigmas.view(len(sigmas), 1, 1) * torch.randn_like(est_spk)
                sigmas_to_denoise = sigmas
            est_cond = sde.denoiser(est_noised, vis_feat[spk:spk+1], model, sigmas_to_denoise)
            est_uncond = sde.denoiser(est_noised, vis_feat[spk:spk+1], model, sigmas_to_denoise, video_drop_prob=1)
            est_cond = est_cond.cpu()
            est_uncond = est_uncond.cpu()
            for j, w in enumerate(classifier_fg_weights):
                est_postprocessed = (1 + w) * est_cond - w * est_uncond
                est_postprocessed = est_postprocessed / 1.1 / est_postprocessed.abs().max(dim=-1, keepdim=True).values
                # for m in range(len(sigmas)):
                #     torchaudio.save(f'spk{spk+1}_w={w:.1f}_s={sigmas_to_denoise[m]:.3f}.wav', est_postprocessed[m], 16000)
                sisdr = scale_invariant_signal_distortion_ratio(est_postprocessed, clean[spk:spk+1].repeat(len(sigmas), 1, 1))
                sisdr_est[i, spk, j] = sisdr.squeeze().numpy()
                est_postprocessed = resample(est_postprocessed).squeeze().numpy()
                pesq_est[i, spk, j] = np.array([pesq(8000, clean_8k[spk], est_postprocessed[k], "nb") for k in range(len(sigmas))])
                estoi_est[i, spk, j] = np.array([stoi(clean_8k[spk], est_postprocessed[k], 8000, extended=True)  for k in range(len(sigmas))])
            sisdr_orig[i, spk] = scale_invariant_signal_distortion_ratio(est[spk:spk+1].cpu(), clean[spk:spk+1]).squeeze().numpy()
            pesq_orig[i, spk] = pesq(8000, clean_8k[spk], est_8k[spk], "nb")
            estoi_orig[i, spk] = stoi(clean_8k[spk], est_8k[spk], 8000, extended=True)

        print(f'After {i+1} mixtures: Originally sisdr={sisdr_orig[:i+1].mean():.2f}, pesq={pesq_orig[:i+1].mean():.2f}, estoi={estoi_orig[:i+1].mean():.2f}')
        print(f'Detected Gaussian noise: {noise_present}')
        for m in range(len(classifier_fg_weights)):
            for n in range(len(sigmas)):
                sisdr_mean = np.mean(sisdr_est[:i+1,:, m, n], axis=(0,1))
                pesq_mean = np.mean(pesq_est[:i+1,:, m, n], axis=(0,1))
                estoi_mean = np.mean(estoi_est[:i+1,:, m, n], axis=(0,1))
                print(f'After {i+1} mixtures: w={classifier_fg_weights[m]}, sig={sigmas.cpu()[n].item():.3f}, sisdr={sisdr_mean:.2f}, pesq={pesq_mean:.2f}, estoi={estoi_mean:.2f}')
        print('\n')

    outfile = 'postprocessing_grid_search'
    if args.detect_sigma:
        outfile += '_detect_sigma'
    outfile += '.pkl'
    with open(outfile, 'wb') as f:
        pickle.dump({'sisdr': sisdr_est, 'estoi': estoi_est, 'pesq': pesq_est, 'is_there_gaussian_noise': is_there_gaussian_noise}, f)

            # for j, (writer, f) in enumerate(zip([writer1, writer2], [f1, f2])):
            #     writer.writerow({
            #         "sisdr_est": f"{sisdr_est[j]: .2f}",
            #         "pesq_est": f"{pesq_est[j]: .2f}",
            #         "estoi_est": f"{estoi_est[j]: .2f}",
            #         # "sig_mos_est": f"{dnsmos[j]['sig_mos']: .2f}",
            #         # "bak_mos_est": f"{dnsmos[j]['bak_mos']: .2f}",
            #         # "ovr_mos_est": f"{dnsmos[j]['ovr_mos']: .2f}",
            #         "sisdr_mix": f"{sisdr_mix[j]: .2f}",
            #         "pesq_mix": f"{pesq_mix[j]: .2f}",
            #         "estoi_mix": f"{estoi_mix[j]: .2f}",
            #         # "sig_mos_mix": f"{dnsmos_mix['sig_mos']: .2f}",
            #         # "bak_mos_mix": f"{dnsmos_mix['bak_mos']: .2f}",
            #         # "ovr_mos_mix": f"{dnsmos_mix['ovr_mos']: .2f}",
            #     })
            #     f.flush()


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
    parser.add_argument("--mixtures_csv", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/sir=0dB.csv", help='csv file with noisy speech mixtures info')
    parser.add_argument("--clean_dir", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/sir=0dB/", help='directory with noisy speech mixtures')
    parser.add_argument("--enhanced_dir", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/results/sir=0dB/daps_freq/speech_prior_vox2_braven__noise_prior_dnsmos_daps/separated_files/", help='directory with noisy speech mixtures')
    parser.add_argument("--num_spks", type=int, default=2, help='number of speakers in a mixture')
    parser.add_argument("--detect_sigma", action='store_true', default=False)
    args = parser.parse_args()

    speech_cfg = load_cfg(args, "speech", "pesq")

    evaluate(args, speech_cfg)
    