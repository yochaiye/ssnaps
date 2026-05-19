import csv
import random
import pandas as pd
from functools import partial
from typing import List, Tuple
import os

import numpy as np
import torchaudio
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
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
from src.testing.samplers.separation_with_noise.dps_new import EulerHeunSamplerDPS
from src.testing.samplers.separation_with_noise.daps.sampler import DAPS
from src.testing.samplers.separation_with_noise.daps.forward_operator import get_operator
from src.testing.compute_dnsmos import compute_dnnmos

log = utils.get_pylogger(__name__)

random.seed(42)

def read_audio(path):
    audio, fs = torchaudio.load(path)
    if audio.size(0) > 1:
        audio = audio.mean(dim=0, keepdim=True)
    if fs != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
        audio = resampler(audio)
    # assert fs == 16000
    return audio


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
        speech_cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = 30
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
        speech_cfg.diffusion.inference.sampling_params.order = 1
        noise_cfg.diffusion.inference.sampling_params.order = 1  
        with hydra.initialize(version_base=None, config_path=f"../../configs_new/samplers/sep_enh"):
            daps_cfg = hydra.compose(config_name=f"daps_{args.loss_domain}_2_spk")
        cfg_weight = daps_cfg.cfg_weight
        speech_cfg.diffusion.inference.sampling_params.T = daps_cfg.diffusion_scheduler_config.num_steps
        speech_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = daps_cfg.diffusion_scheduler_config.sigma_min
        noise_cfg.diffusion.inference.sampling_params.T = daps_cfg.diffusion_scheduler_config.num_steps
        noise_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = daps_cfg.diffusion_scheduler_config.sigma_min
        opertator = get_operator("mix_" + args.loss_domain + "_loss")
        posterior_sampler = daps_cfg["posterior_sampler"]
        sampler = DAPS(daps_cfg["annealing_scheduler_config"],
                        speech_cfg,
                        noise_cfg,
                        daps_cfg[posterior_sampler]["mcmc_sampler_config"])

    fieldnames = ["sisdr_est", "pesq_est", "estoi_est", 
                #   "sig_mos_est", "bak_mos_est", "ovr_mos_est",
                  "sisdr_mix", "pesq_mix", "estoi_mix", 
                #   "sig_mos_mix", "bak_mos_mix", "ovr_mos_mix"
                  ]
                    

    outdir = os.path.dirname(args.mixtures_dir)
    models_names = speech_cfg.ckpt_path.split('/')[-5] + "__" + noise_cfg.ckpt_path.split('/')[-5]
    if 'vox2+dns' in args.mixtures_dir:
        outdir = os.path.dirname(outdir)
        sir_dir = os.path.basename(os.path.dirname(args.mixtures_dir))
        outdir = os.path.join(outdir, "results", sir_dir, args.inverse_sampler + "_" + args.loss_domain+'_post_proc', models_names)
    else:
        outdir = os.path.join(outdir, "results", args.inverse_sampler + "_" + args.loss_domain+'_post_proc', models_names)
    os.makedirs(outdir, exist_ok=True)
    
    results_filename1 = os.path.join(outdir, "results_s1.csv")
    results_filename2 = os.path.join(outdir, "results_s2.csv")

    if 'vox2+dns' in args.mixtures_dir:
        mixtures_csv = os.path.dirname(args.mixtures_dir) + ".csv"
    else:
        mixtures_csv = os.path.join(args.mixtures_dir, "mixtures.csv")
        args.mixtures_dir = os.path.join(args.mixtures_dir, "mixtures")
    mixtures_info = []
    with open(mixtures_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mixtures_info.append(row)
    
    
    with open(results_filename1, 'a') as f1, open(results_filename2, 'a') as f2:
        writer1 = csv.DictWriter(f1, fieldnames=fieldnames)
        writer2 = csv.DictWriter(f2, fieldnames=fieldnames)
        avg_metrics = {"sisdr_est": np.zeros(2), "pesq_est": np.zeros(2), "estoi_est": np.zeros(2), 
                       "sisdr_mix": np.zeros(2), "pesq_mix": np.zeros(2), "estoi_mix": np.zeros(2), 
                       }
        for i, (info) in tqdm(enumerate(mixtures_info)):

            outdir_mix = os.path.join(outdir, "separated_files", f"mix_{i+1}")
            if os.path.exists(outdir_mix) and len(os.listdir(outdir_mix)) > 0:
                continue
            if i == 0:
                writer1.writeheader()
                writer2.writeheader()
            if i < 25:
                continue
            os.makedirs(outdir_mix, exist_ok=True)
            
            mix_path = os.path.join(args.mixtures_dir, f"mix_{i+1}", "mix.wav")
            video1_path = os.path.join(args.mixtures_dir, f"mix_{i+1}", "mouthcrop1.npz")
            video2_path = os.path.join(args.mixtures_dir, f"mix_{i+1}", "mouthcrop2.npz")

            clean1 = read_audio(info["clean1"].replace('/dsi/', '/private/gannot-lab/'))
            clean1 = clean1[:, int(info["clean1_start"]):int(info["clean1_end"])]
            clean1 = clean1 / 1.1 / clean1.abs().max()
            clean2 = read_audio(info["clean2"].replace('/dsi/', '/private/gannot-lab/'))
            clean2 = clean2[:, int(info["clean2_start"]):int(info["clean2_end"])]
            clean2 = clean2 / 1.1 / clean2.abs().max()
            clean = torch.cat((clean1, clean2), dim=0)

            noise = read_audio(info["noise"].replace('/dsi/', '/private/gannot-lab/'))
            noise = noise[:, int(info["noise_start"]):int(info["noise_end"])]
            noise = noise / 1.1 / noise.abs().max()

            if 'sir=0dB' in args.mixtures_dir:
                sir = 0
            elif 'sir=5dB' in args.mixtures_dir:
                sir = 5
            else:
                sir = float(info['sir'])
            snr = float(info["snr"])
            intrf_gain = clean1.std() / clean2.std() * 10 ** (-sir/20)
            if sir > 0:
                # snr is with respect to the quieter speaker
                noise_gain = (intrf_gain*clean2).std() / noise.std() * 10 ** (-snr/20)
            else:
                noise_gain = clean1.std() / noise.std() * 10 ** (-snr/20)


            mixture = clean1 + intrf_gain * clean2 + noise_gain * noise
            mixture = mixture.cuda()
            

            # mixture, fs = torchaudio.load(mix_path)
            # assert fs == 16000
            # mixture = mixture.mean(dim=0, keepdim=True).cuda()     # mono

            video1 = np.load(video1_path)["data"]
            video1 = video_transform(video1)
            video2 = np.load(video2_path)["data"]
            video2 = video_transform(video2)
            
            vis_feat1 = get_visual_embeddings(video1, visual_encoder)
            vis_feat2 = get_visual_embeddings(video2, visual_encoder)
            vis_feat = torch.cat([vis_feat1, vis_feat2], dim=0)
            num_speakers = vis_feat.size(0)

            if args.inverse_sampler == 'dps':
                est = sampler.separate(vis_feat, mixture, num_speakers, zeta, cfg_weight, vis_feat.device, None)
            elif args.inverse_sampler == 'daps':
                shape = (1, num_speakers+1, mixture.size(-1))
                init_sources = sampler.get_start(shape, vis_feat.device)
                # loss_domain = "time"
                mixture = mixture.unsqueeze(1)
                clean_sources = {'speech': torch.stack((clean1, intrf_gain * clean2), dim=1).cuda(), 'noise': torch.zeros_like(noise.unsqueeze(1).cuda())}
                est = sampler.sample(speech_ema_model, noise_ema_model, init_sources, opertator, mixture, vis_feat, cfg_weight, args.loss_domain, clean_sources, verbose=True)

                daps_cfg.annealing_scheduler_config.sigma_max = daps_cfg.annealing_scheduler_config.sigma_min
                daps_cfg.annealing_scheduler_config.sigma_min = 1e-3
                daps_cfg.annealing_scheduler_config.num_steps = 10
                daps_cfg.langevin.mcmc_sampler_config.num_steps = 2
                daps_cfg.langevin.mcmc_sampler_config.tau = 0.05
                sampler = DAPS(daps_cfg["annealing_scheduler_config"],
                                speech_cfg,
                                noise_cfg,
                                daps_cfg[posterior_sampler]["mcmc_sampler_config"])
                init_sources = est + torch.randn_like(est) * daps_cfg.annealing_scheduler_config.sigma_max
                est = sampler.sample(speech_ema_model, noise_ema_model, init_sources, opertator, mixture, vis_feat, cfg_weight, args.loss_domain, clean_sources, verbose=True)
                est = est.squeeze(0)
                mixture = mixture.squeeze(1)
            est = est[:num_speakers].cpu()
            est = est / 1.1 / est.abs().max(dim=-1, keepdim=True).values
            mixture = mixture / 1.1 / mixture.abs().max()
            mixture = mixture.cpu()

            sisdr_est = scale_invariant_signal_distortion_ratio(est, clean).numpy()
            sisdr_mix = scale_invariant_signal_distortion_ratio(mixture.repeat(num_speakers, 1), clean).numpy()

            # dnsmos1 = compute_dnnmos(est[0].numpy(), 16000)
            # dnsmos2 = compute_dnnmos(est[1].numpy(), 16000)
            # dnsmos = [dnsmos1, dnsmos2]
            # dnsmos_mix = compute_dnnmos(mixture[0].numpy(), 16000)
            
            # torchaudio.save(os.path.join(outdir_mix, f"mix.wav"), mixture, 16000)
            for j in range(num_speakers):                
                # save estimated
                torchaudio.save(os.path.join(outdir_mix, f"est{j+1}.wav"), est[j:j+1], 16000)

            resample = torchaudio.transforms.Resample(16000, 8000)
            est = resample(est).numpy()
            clean = resample(clean).numpy()
            mixture = resample(mixture).squeeze(0).numpy()
            pesq_mix = [pesq(8000, s, mixture, "nb") for s in clean]
            pesq_est = [pesq(8000, clean[i], est[i], "nb") for i in range(num_speakers)]
            estoi_mix = [stoi(s, mixture, 8000, extended=True) for s in clean]
            estoi_est = [stoi(clean[i], est[i], 8000, extended=True) for i in range(num_speakers)]

            for j, (writer, f) in enumerate(zip([writer1, writer2], [f1, f2])):
                writer.writerow({
                    "sisdr_est": f"{sisdr_est[j]: .2f}",
                    "pesq_est": f"{pesq_est[j]: .2f}",
                    "estoi_est": f"{estoi_est[j]: .2f}",
                    # "sig_mos_est": f"{dnsmos[j]['sig_mos']: .2f}",
                    # "bak_mos_est": f"{dnsmos[j]['bak_mos']: .2f}",
                    # "ovr_mos_est": f"{dnsmos[j]['ovr_mos']: .2f}",
                    "sisdr_mix": f"{sisdr_mix[j]: .2f}",
                    "pesq_mix": f"{pesq_mix[j]: .2f}",
                    "estoi_mix": f"{estoi_mix[j]: .2f}",
                    # "sig_mos_mix": f"{dnsmos_mix['sig_mos']: .2f}",
                    # "bak_mos_mix": f"{dnsmos_mix['bak_mos']: .2f}",
                    # "ovr_mos_mix": f"{dnsmos_mix['ovr_mos']: .2f}",
                })
                f.flush()

            # avg_metrics["sisdr_est"] += np.array(sisdr_est)
            # avg_metrics["pesq_est"] += np.array(pesq_est)
            # avg_metrics["estoi_est"] += np.array(estoi_est)
            # avg_metrics["sisdr_mix"] += np.array(sisdr_mix)
            # avg_metrics["pesq_mix"] += np.array(pesq_mix)
            # avg_metrics["estoi_mix"] += np.array(estoi_mix)

        # for k in avg_metrics.keys():
        #     avg_metrics[k] /= len(mixtures_info)
        # with open(os.path.join(outdir, "avg_metrics.txt"), 'w') as f:
        #     for k in avg_metrics.keys():
        #         line = k + f': {avg_metrics[k]:.2f}\n'
        #         f.write(line)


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
    # parser.add_argument("--noise_run_name", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/noise_prior_dnsmos/runs/2025-06-25_15-38-15/", required=False, help='Directory containing the run logs')
    # parser.add_argument("--noise_run_name", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/noise_prior_wham_res_block=2/runs/2025-06-30_14-47-08/", required=False, help='Directory containing the run logs')
    parser.add_argument("--mixtures_dir", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/sir=0dB/", help='directory with noisy speech mixtures')
    parser.add_argument("--inverse_sampler", type=str, default="daps", choices=["dps", "daps"])
    parser.add_argument("--loss_domain", type=str, default="freq", choices=["time", "freq"])

    args = parser.parse_args()

    speech_cfg = load_cfg(args, "speech", "pesq")
    noise_cfg = load_cfg(args, "noise")

    evaluate(args, speech_cfg, noise_cfg)