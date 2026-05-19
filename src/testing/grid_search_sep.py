import csv
import random
import pandas as pd
from functools import partial
from typing import List, Tuple
import os

import numpy as np
import torchaudio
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
from src.models.visual_encoders.braven import BRAVEn
from src.sde.edm import EDM
from src.testing.samplers.separation.dps import EulerHeunSamplerDPS
from src.testing.samplers.separation.daps.sampler import DAPS
from src.testing.samplers.separation.daps.forward_operator import get_operator

log = utils.get_pylogger(__name__)
random.seed(42)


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
        with torch.no_grad():
            # input video should have dimensions B, T, H, W
            embedding = visual_encoder(video.squeeze(1), None, return_feats="all")
            embedding = embedding.permute(1, 0, 3, 2)
        return embedding


def evaluate(cfg: DictConfig) -> Tuple[dict, dict]:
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

    if cfg.model.video_encoder is None or audio_only:
        visual_encoder, video_transform = None, None
    elif cfg.model.video_encoder == "avhubert":
        visual_encoder, video_transform = AVHubertFinetuned()
    elif cfg.model.video_encoder == "braven":
        visual_encoder, video_transform = BRAVEn()
        visual_encoder.eval()
        visual_encoder.cuda()
    else:
        raise ValueError("Visual encoder unsupported.")

    log.info(f"Instantiating dataset")
    testset = hydra.utils.instantiate(cfg.data.val_dataset)
    testset = testset(video_transform=video_transform, audio_only=audio_only)
    testloader = DataLoader(testset, batch_size=10, shuffle=True, num_workers=1, generator=torch.Generator().manual_seed(1))
    
    log.info(f"Instantiating model")
    sde = EDM(cfg.diffusion.sde_hp)

    if args.inverse_sampler == "dps":
        param_grid = {"sigma_max": [4, 3, 2],
                    "sigma_min": [1e-5],
                    "cfg_weight": [0.5, 0.8, 1],
                    "T": [401],
                    "zeta": [0.4, 0.5, 0.6, 0.7],
                    "Schurn": [30, 40]
                    }
    elif args.inverse_sampler == "daps":
        if args.loss_domain == "time":
            # param_grid = {"sigma_max": [4, 3, 2],
            #             "sigma_min": [1e-2], #, 1e-3, 5e-4],
            #             "cfg_weight": [0.5, 0.8, 1],
            #             "steps_annealing": [200, 250, 300],
            #             "steps_ode": [2, 5],
            #             "steps_mcmc": [50, 100],
            #             "lr_min_ratio": [1e-2],
            #             "tau": [0.005, 0.01],
            #             "mcmc_lr": [1e-6, 5e-6, 1e-5],
            #             "Schurn": [0]
            #             }
            param_grid = {"sigma_max": [2, 3, 4],
                        "sigma_min": [1e-2], #, 1e-3, 5e-4],
                        "sigma_min_ode": [1e-5, 1e-4, 1e-3],
                        "cfg_weight": [0.5, 0.8],
                        "steps_annealing": [200, 250, 300],
                        "steps_ode": [2, 5],
                        "steps_mcmc": [100],
                        "lr_min_ratio": [1e-2],
                        "tau": [0.005, 0.01],
                        "mcmc_lr": [1e-6],
                        "Schurn": [0]
                        }
        else:
            param_grid = {"sigma_max": [4, 3, 2],
                        "sigma_min": [1e-2], #, 1e-3, 5e-4],
                        "sigma_min_ode": [1e-5],
                        "cfg_weight": [0.5, 0.8],
                        "steps_annealing": [200, 250, 300],
                        "steps_ode": [2, 5],
                        "steps_mcmc": [50, 100],
                        "tau": [5e-4, 1e-3, 5e-3],
                        "lr_min_ratio": [1e-2, 1e-3, 1e-1],
                        "mcmc_lr": [1e-6, 5e-6],
                        "Schurn": [0]
                        }
            # param_grid = {"sigma_max": [4, 3, 2],
            #             "sigma_min": [1e-1, 1e-2], #, 1e-3, 5e-4],
            #             "cfg_weight": [0.5, 0.8, 1],
            #             "steps_annealing": [200],
            #             "steps_ode": [10, 5],
            #             "steps_mcmc": [50, 100],
            #             "tau": [5e-3],
            #             "mcmc_lr": [1e-6, 5e-5, 1e-4],
            #             "Schurn": [0]
            #             }

    num_speakers = 2
    dirname = "grid_search_sep"
    model_name = cfg.ckpt_path.split("/")[-5]
    for i, batch in enumerate(testloader):
        if i == 1:
            break
    
        results_dir_8k = os.path.join(dirname, args.inverse_sampler+'_'+args.loss_domain+'_new', model_name, 'metrics_8k')
        results_dir_16k = os.path.join(dirname, args.inverse_sampler+'_'+args.loss_domain+'_new', model_name, 'metrics_16k')
        os.makedirs(results_dir_8k, exist_ok=True)
        os.makedirs(results_dir_16k, exist_ok=True)
        if len(os.listdir(results_dir_8k)) > 0:
            file = os.path.join(results_dir_8k, os.listdir(results_dir_8k)[0])
            with open(file, "r") as f:
                csv_reader = csv.DictReader(f)
                return_point = sum(1 for line in csv_reader)  # if the grid search was interrupted, continue from last point
        else:
            return_point = 0
        
        for j, hyperparams in enumerate(ParameterGrid(param_grid)):
            if j < return_point:
                continue
            
            cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = hyperparams["sigma_max"]
            cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = hyperparams["Schurn"]
            
            if args.inverse_sampler == "dps":
                cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = hyperparams["sigma_min"]
                cfg["diffusion"]["inference"]["sampling_params"]["T"] = hyperparams["T"]
                sampler = EulerHeunSamplerDPS(ema_model, sde, cfg)
            elif args.inverse_sampler == "daps":
                cfg.diffusion.inference.sampling_params.order = 1   #TODO: comment
                with hydra.initialize(version_base=None, config_path="../configs_new/samplers"):
                    # cfg = hydra.compose(config_name="daps", overrides=["database.user=new_user"])
                    daps_cfg = hydra.compose(config_name="daps")
                daps_cfg.annealing_scheduler_config.num_steps = hyperparams["steps_annealing"]
                daps_cfg.annealing_scheduler_config.sigma_max = hyperparams["sigma_max"]
                daps_cfg.annealing_scheduler_config.sigma_min = hyperparams["sigma_min"]
                cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = hyperparams["sigma_min_ode"]
                cfg.diffusion.inference.sampling_params.T = hyperparams["steps_ode"]
                if args.loss_domain == "time":
                    opertator = get_operator("mix_time_loss")
                    loss_domain = "time"
                else:
                    opertator = get_operator("mix_freq_loss")
                    loss_domain = "freq"
                posterior_sampler = daps_cfg["posterior_sampler"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.num_steps = hyperparams["steps_mcmc"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.tau = hyperparams["tau"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.lr = hyperparams["mcmc_lr"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.lr_min_ratio = hyperparams["lr_min_ratio"]
                sampler = DAPS(daps_cfg["annealing_scheduler_config"],
                                cfg,
                                daps_cfg[posterior_sampler]["mcmc_sampler_config"])

            vis_feat = get_visual_embeddings(batch["video"].cuda(), visual_encoder)
            B, C, T = batch["audio"].shape
            clean = batch["audio"].reshape(-1, num_speakers, C, T)
            # sir = [random.uniform(-5, 5) for _ in range(clean.size(0))]
            # sir = torch.FloatTensor(sir).unsqueeze(1)
            # intrf_gain = clean[:, 0].std(dim=-1) / clean[:, 1].std(dim=-1) * 10 ** (-sir/20)
            # mixture_weights = torch.cat([torch.ones(clean.size(0), 1), intrf_gain], dim=1)
            # mixture_weights = mixture_weights.view(*mixture_weights.shape, 1, 1)
            # mixture = (clean * mixture_weights).sum(dim=1).cuda()
            mixture = clean.sum(dim=1).cuda()
            cfg_weight = hyperparams["cfg_weight"]

            if args.inverse_sampler == "dps":
                zeta = hyperparams["zeta"]
                est = sampler.separate(vis_feat, mixture, num_speakers, zeta, cfg_weight, vis_feat.device)
            elif args.inverse_sampler == "daps":
                shape = (clean.size(0), num_speakers, mixture.size(-1))
                init_sources = sampler.get_start(shape, vis_feat.device)
                est = sampler.sample(ema_model, init_sources, opertator, mixture, vis_feat, cfg_weight, loss_domain, verbose=True)
                if torch.all(est == 0):
                    continue
            
            est = est.cpu()
            est = est.view(-1, num_speakers, T)
            for k in range(mixture.size(0)):
                mix = mixture[k] / 1.1 / mixture[k].abs().max()
                s_hat = est[k] / 1.1 / est[k].abs().max(dim=-1, keepdim=True).values
                s = clean[k]

                mix = mix.cpu()
                s_hat = s_hat.cpu().unsqueeze(0)
                s = s.permute(1, 0, 2)
                sisdr_est, perm = permutation_invariant_training(s_hat, s, scale_invariant_signal_distortion_ratio)
                sisdr_est = sisdr_est.item()
                s_hat = pit_permutate(s_hat, perm)
                sisdr_mix = scale_invariant_signal_distortion_ratio(mix.repeat(1, num_speakers, 1), s)
                sisdr_mix = sisdr_mix.mean().item()

                # torchaudio.save("mix.wav", mixture, 16000)
                # for i in range(num_speakers):
                #     # save clean
                #     torchaudio.save(f"clean{i+1}.wav", clean[:, i], 16000)
                    
                #     # save estimated
                #     torchaudio.save(f"est{i+1}.wav", est[:, i], 16000)

                # 16 KHz metrics
                s = s.squeeze(0)
                s_hat = s_hat.squeeze(0)
                mix = mix.squeeze(0)
                pesq_mix = np.mean([pesq(16000, sig.numpy(), mix.numpy(), "nb") for sig in s])
                pesq_est = np.mean([pesq(16000, s[q].numpy(), s_hat[q].numpy(), "nb") for q in range(num_speakers)])
                stoi_mix = np.mean([stoi(sig.numpy(), mix.numpy(), 16000) for sig in s])
                stoi_est = np.mean([stoi(s[q].numpy(), s_hat[q].numpy(), 16000) for q in range(num_speakers)])

                mix_filenames = "__".join([f for f in batch["filename"][k*num_speakers:(k+1)*num_speakers]]) + ".csv"
                results_filename = os.path.join(results_dir_16k, mix_filenames)
                fieldnames = list(param_grid.keys()) + ["sisdr_est", "pesq_est", "stoi_est", "sisdr_mix", "pesq_mix", "stoi_mix"]
                with open(results_filename, 'a') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")    
                    if j == 0:
                        writer.writeheader()
                    writer.writerow({**hyperparams,
                                        "sisdr_est": f"{sisdr_est: .2f}",
                                        "pesq_est": f"{pesq_est: .2f}",
                                        "stoi_est": f"{stoi_est: .2f}",
                                        "sisdr_mix": f"{sisdr_mix: .2f}",
                                        "pesq_mix": f"{pesq_mix: .2f}",
                                        "stoi_mix": f"{stoi_mix: .2f}"
                                        })
                    f.flush()

                # 8 KHz metrics
                resample = torchaudio.transforms.Resample(16000, 8000)
                s_hat = resample(s_hat).numpy()
                s = resample(s).numpy()
                mix = resample(mix).squeeze(0).numpy()
                pesq_mix = np.mean([pesq(8000, sig, mix, "nb") for sig in s])
                pesq_est = np.mean([pesq(8000, s[q], s_hat[q], "nb") for q in range(num_speakers)])
                stoi_mix = np.mean([stoi(sig, mix, 8000) for sig in s])
                stoi_est = np.mean([stoi(s[q], s_hat[q], 8000) for q in range(num_speakers)])

                results_filename = os.path.join(results_dir_8k, mix_filenames)
                with open(results_filename, 'a') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")    
                    if j == 0:
                        writer.writeheader()
                    writer.writerow({**hyperparams,
                                        "sisdr_est": f"{sisdr_est: .2f}",
                                        "pesq_est": f"{pesq_est: .2f}",
                                        "stoi_est": f"{stoi_est: .2f}",
                                        "sisdr_mix": f"{sisdr_mix: .2f}",
                                        "pesq_mix": f"{pesq_mix: .2f}",
                                        "stoi_mix": f"{stoi_mix: .2f}"
                                        })
                    f.flush()

                # df = pd.DataFrame(columns=fieldnames)
                # df.loc[len(df)] = {
                #     **hyperparams,
                #     "sisdr_est": sisdr_est,
                #     "pesq_est": pesq_est,
                #     "stoi_est": stoi_est,
                #     "sisdr_mix": sisdr_mix,
                #     "pesq_mix": pesq_mix,
                #     "stoi_mix": stoi_mix
                # }
                # print(df)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run_name", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/speech_prior_vox2_braven/runs/2025-07-29_03-36-18/", required=False, help='Directory containing the run logs')
    parser.add_argument("--inverse_sampler", type=str, default="daps", choices=["dps", "daps"])
    parser.add_argument("--loss_domain", type=str, default="time", choices=["time", "freq"])
    args = parser.parse_args()

    # root_dir = pyrootutils.find_root(search_from=__file__, indicator=".project-root")
    # run_dir = join(root_dir, args.run_name)
    run_dir = args.run_name

    config_path = join(run_dir, ".hydra")
    ckpt_path = join(run_dir, "checkpoints")
    ckpt_path = glob(f"{ckpt_path}/pesq*.ckpt")[0]

    cfg = yaml.safe_load(Path(join(config_path, "config.yaml")).read_text())
    hydra_cfg = yaml.safe_load(Path(join(config_path, "hydra.yaml")).read_text())
    hydra_cfg = OmegaConf.create(hydra_cfg["hydra"])

    cfg["ckpt_path"] = ckpt_path
    cfg["logger"] = None
     
    # cfg["data"]["voxceleb2"] = None

    # Resolve hydra config
    def hydra_resolver(x):
        elements = x.split(".")
        _hydra_cfg = hydra_cfg
        for element in elements:
            _hydra_cfg = _hydra_cfg[element]
        return _hydra_cfg
    OmegaConf.register_new_resolver("hydra", hydra_resolver)
    cfg = OmegaConf.create(cfg)

    evaluate(cfg)
    