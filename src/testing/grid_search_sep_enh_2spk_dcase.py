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
from src.testing.samplers.separation_with_noise.dps_new import EulerHeunSamplerDPS
from src.testing.samplers.separation_with_noise.daps.sampler import DAPS
from src.testing.samplers.separation_with_noise.daps.forward_operator import get_operator

log = utils.get_pylogger(__name__)

random.seed(42)


def read_audio(path):
    audio, fs = torchaudio.load(path)
    if fs != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
        audio = resampler(audio)
    # assert fs == 16000
    if audio.size(0) > 1:
        audio = audio.mean(dim=0, keepdim=True)
    return audio


def is_audio_long_enough(path, min_seg_len):
    audio = read_audio(path)
    if audio.size(1) >= min_seg_len:
        return True
    return False


def draw_audio(audio_files, segment_len):
    while True:
        audio_file = random.choice(audio_files)
        audio = read_audio(audio_file)
        if audio.size(1) < segment_len:
            continue
        elif audio.size(1) == segment_len:
            start = 0
            end = segment_len
        else:
            start = random.randrange(audio.size(1) - segment_len)
            end = start + segment_len
        audio = audio[:, start:end]
        if audio.std() > 0:
            audio = audio / audio.std()
            return audio_file, audio, start, end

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
        with torch.no_grad():
            # input video should have dimensions B, T, H, W
            embedding = visual_encoder(video.squeeze(1), None, return_feats="all")
            embedding = embedding.permute(1, 0, 3, 2)
        return embedding


def evaluate(speech_cfg: DictConfig, noise_cfg: DictConfig) -> Tuple[dict, dict]:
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

    if args.inverse_sampler == 'dps':
        batch_size_speech = args.num_speakers
        batch_size_noise = 1
    else:
        # DAPS uses less memory so we can increase batch size
        batch_size_speech = args.num_speakers * args.num_mixtures
        batch_size_noise = args.num_mixtures

    log.info(f"Instantiating speech dataset")
    speech_testset = hydra.utils.instantiate(speech_cfg.data.val_dataset)
    speech_testset = speech_testset(video_transform=video_transform, audio_only=audio_only)
    speech_testloader = DataLoader(speech_testset, batch_size=batch_size_speech, shuffle=True, num_workers=1, generator=torch.Generator().manual_seed(0))

    log.info(f"Instantiating noise dataset")
    audio_len = speech_cfg.data.val_dataset.audio_len
    noise_dir = "/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/audio/test"
    noise_filenames = glob(os.path.join(noise_dir, "*.wav"))
    noise_audios = torch.zeros(1, batch_size_noise, 1, audio_len)
    for i in range(batch_size_noise):
        _, noise_audios[0, i], _, _ = draw_audio(noise_filenames, audio_len)
    noise_audios = noise_audios / 1.1 / noise_audios.abs().max(dim=-1, keepdim=True).values
    noise_testloader = iter(noise_audios)

    # In reality the speech and noise constituents use the same SDE, but here we define two because
    # the speech and noise have different preconditioning (cskip etc) which are implemented in the SDE objects
    speech_sde = EDM(speech_cfg.diffusion.sde_hp)
    noise_sde = EDM(noise_cfg.diffusion.sde_hp)

    if args.inverse_sampler == "dps":
        # param_grid = {"sigma_max": [4, 3, 2, 1],
        #               "sigma_min": [1e-5],
        #               "cfg_weight": [0.5, 0.8, 1],
        #               "T": [401],
        #               "zeta": [0.5, 0.7, 0.9, 1],
        #               "Schurn": [30, 40]
        #               }
        param_grid = {"sigma_max": [4],
                    "sigma_min": [1e-5],
                    "cfg_weight": [0.8],
                    "T": [401],
                    "zeta": [0.5],
                    "Schurn": [30]
                    }
    elif args.inverse_sampler == "daps":
        if args.loss_domain == "time":
            param_grid = {"sigma_max": [2, 3, 4],
                        "sigma_min": [1e-2], #, 1e-3, 5e-4],
                        "sigma_min_ode": [1e-5],
                        "cfg_weight": [0.5, 0.8],
                        "steps_annealing": [300],
                        "steps_ode": [2, 5],
                        "steps_mcmc": [100],
                        "lr_min_ratio": [1e-2],
                        "tau": [0.005, 0.01],
                        "mcmc_lr": [1e-6],
                        "Schurn": [0]
                        }
        else:
            # param_grid = {"sigma_max": [4],
            #             "sigma_min": [1e-2, 1e-3],
            #             "sigma_min_ode": [1e-1, 1e-2, 1e-3, 1e-5],
            #             "cfg_weight": [0, 0.5, 0.8],
            #             "steps_annealing": [400],
            #             "steps_ode": [2, 5],
            #             "steps_mcmc": [100, 150],
            #             "tau": [1e-4, 5e-4, 1e-3],
            #             "lr_min_ratio": [1e-2, 1e-3, 1e-4],
            #             "mcmc_lr": [1e-6],
            #             "Schurn": [0]
            #             }
            param_grid = {"sigma_max": [3, 4, 5],
                        "sigma_min": [1e-2],
                        "sigma_min_ode": [1e-5],
                        "cfg_weight": [0, 0.5, 0.8],
                        "steps_annealing": [300, 400],
                        "steps_ode": [2, 5],
                        "steps_mcmc": [50, 100],
                        "tau": [5e-4, 1e-3, 5e-3],
                        "lr_min_ratio": [1e-2],
                        # "rho": [10],
                        "mcmc_lr": [1e-6],
                        "Schurn": [0]
                        }

    fieldnames = list(param_grid.keys()) + ["sisdr_est", "pesq_est", "stoi_est", "sisdr_mix", "pesq_mix", "stoi_mix"]

    models_names = speech_cfg.ckpt_path.split('/')[-5] + "__" + noise_cfg.ckpt_path.split('/')[-5]
    # if speech_cfg.warm_init:
    #     outdir = os.path.join("grid_search_dps_sep_enhance_warm_init", models_names)
    # else:
    #     outdir = os.path.join("grid_search_dps_sep_enhance_no_cross_attn_cfg_0.8", models_names)
    outdir = os.path.join("grid_search_sep_enhance", "2spk", args.inverse_sampler+'_'+args.loss_domain+'_new_noise_model_dcase', models_names)
    os.makedirs(outdir, exist_ok=True)
    # df = pd.DataFrame(columns=fieldnames)
    for i, (speech_batch, noise_batch) in enumerate(zip(speech_testloader, noise_testloader)):
        if i == args.num_mixtures and args.inverse_sampler == 'dps':
            break
        if i == 1 and args.inverse_sampler == 'daps':
            break

        # create mixtures
        B, C, T = speech_batch["audio"].shape
        clean = speech_batch["audio"].reshape(-1, args.num_speakers, C, T)
        mixture = torch.zeros(batch_size_noise, 1, T)
        for k in range(batch_size_noise):
            sir = random.uniform(-5, 5)
            snr = random.uniform(-3, 3)
            intrf_gain = clean[k][0].std() / clean[k][1].std() * 10 ** (-sir/20)
            mixture_weights = [1, intrf_gain]

            louder_speaker = 0 if sir >= 0 else 1
            if louder_speaker == 0:
                noise_gain = clean[k][0].std() / noise_batch[k].std() * 10 ** (-snr/20)
            else:
                noise_gain = (intrf_gain*clean[k][1]).std() / noise_batch[k].std() * 10 ** (-snr/20)
            mixture_weights.append(noise_gain)
            mixture_weights = torch.FloatTensor(mixture_weights)
            
            signals = torch.cat((clean[k], noise_batch[k:k+1]), dim=0)
            weighted_signals = signals * mixture_weights.view(len(mixture_weights), 1, 1)
            mixture[k] = weighted_signals.sum(dim=0)

        mixture = mixture.cuda()
        
        # results_filename = speech_batch["filename"][0] + ".csv"
        # results_filename = os.path.join(outdir, results_filename)
        if len(os.listdir(outdir)) > 0:
            file = os.path.join(outdir, os.listdir(outdir)[0])
            with open(file, "r") as f:
                csv_reader = csv.DictReader(f)
                return_point = sum(1 for line in csv_reader)  # if the grid search was interrupted, continue from last point
        else:
            return_point = 0

        vis_feat = get_visual_embeddings(speech_batch["video"].cuda(), visual_encoder)
        # B, C, T = speech_batch["audio"].shape
        # clean = speech_batch["audio"].reshape(-1, args.num_speakers, C, T)
        
        for j, hyperparams in enumerate(ParameterGrid(param_grid)):
            if j < return_point:
                continue

            speech_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = hyperparams["sigma_max"]
            speech_cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = hyperparams["Schurn"]
            noise_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = hyperparams["sigma_max"]
            noise_cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = hyperparams["Schurn"]
            cfg_weight = hyperparams["cfg_weight"]
            
            if args.inverse_sampler == "dps":
                speech_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = hyperparams["sigma_min"]
                speech_cfg["diffusion"]["inference"]["sampling_params"]["T"] = hyperparams["T"]
                noise_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = hyperparams["sigma_min"]
                noise_cfg["diffusion"]["inference"]["sampling_params"]["T"] = hyperparams["T"]
                zeta = hyperparams["zeta"]
                sampler = EulerHeunSamplerDPS(speech_ema_model, noise_ema_model, speech_sde, noise_sde, speech_cfg, noise_cfg)
            elif args.inverse_sampler == "daps":
                speech_cfg.diffusion.inference.sampling_params.order = 1
                noise_cfg.diffusion.inference.sampling_params.order = 1  
                with hydra.initialize(version_base=None, config_path="../configs_new/samplers"):
                    # cfg = hydra.compose(config_name="daps", overrides=["database.user=new_user"])
                    daps_cfg = hydra.compose(config_name="daps")
                daps_cfg.annealing_scheduler_config.num_steps = hyperparams["steps_annealing"]
                daps_cfg.annealing_scheduler_config.sigma_max = hyperparams["sigma_max"]
                daps_cfg.annealing_scheduler_config.sigma_min = hyperparams["sigma_min"]
                # daps_cfg.annealing_scheduler_config.rho = hyperparams["rho"]
                speech_cfg.diffusion.inference.sampling_params.T = hyperparams["steps_ode"]
                speech_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = hyperparams["sigma_min_ode"]
                noise_cfg.diffusion.inference.sampling_params.T = hyperparams["steps_ode"]
                noise_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = hyperparams["sigma_min_ode"]
                if args.loss_domain == "time":
                    opertator = get_operator("mix_time_loss")
                    # loss_domain = "time"
                else:
                    opertator = get_operator("mix_freq_loss")
                    # loss_domain = "freq"
                posterior_sampler = daps_cfg["posterior_sampler"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.num_steps = hyperparams["steps_mcmc"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.tau = hyperparams["tau"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.lr = hyperparams["mcmc_lr"]
                daps_cfg[posterior_sampler].mcmc_sampler_config.lr_min_ratio = hyperparams["lr_min_ratio"]
                sampler = DAPS(daps_cfg["annealing_scheduler_config"],
                                speech_cfg,
                                noise_cfg,
                                daps_cfg[posterior_sampler]["mcmc_sampler_config"])

            # warm_init = batch["audio"].clone().cuda()
            # warm_init = warm_init + 0.1 * batch["audio"].flip(dims=[0]).cuda()
            # warm_init = warm_init.squeeze(1)
            # if speech_cfg.warm_init:
            #     warm_init = mixture.repeat(num_speakers+1, 1)
            # else:
            warm_init = None
            if args.inverse_sampler == "dps":
                est = sampler.separate(vis_feat, mixture, args.num_speakers, zeta, cfg_weight, vis_feat.device, warm_init)
            elif args.inverse_sampler == "daps":
                shape = (mixture.size(0), args.num_speakers+1, T)
                init_sources = sampler.get_start(shape, vis_feat.device)
                est = sampler.sample(speech_ema_model, noise_ema_model, init_sources, opertator, mixture, vis_feat, cfg_weight, args.loss_domain, verbose=True)
                # if torch.all(est == 0):
                    # continue

            est = est[:, :args.num_speakers].cpu()
            # est = est.view(-1, args.num_speakers, T)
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
                sisdr_mix = scale_invariant_signal_distortion_ratio(mix.repeat(1, args.num_speakers, 1), s)
                sisdr_mix = sisdr_mix.mean().item()

                # torchaudio.save("mix.wav", mix, 16000)
                # for m in range(args.num_speakers):
                #     # save clean
                #     torchaudio.save(f"clean{m+1}.wav", s[:, m], 16000)
                    
                #     # save estimated
                #     torchaudio.save(f"est{m+1}.wav", s_hat[:, m], 16000)

                # 8 KHz metrics
                resample = torchaudio.transforms.Resample(16000, 8000)
                s_hat = resample(s_hat).squeeze(0).numpy()
                s = resample(s).squeeze(0).numpy()
                mix = resample(mix).squeeze(0).numpy()
                pesq_mix = np.mean([pesq(8000, sig, mix, "nb") for sig in s])
                pesq_est = np.mean([pesq(8000, s[q], s_hat[q], "nb") for q in range(args.num_speakers)])
                stoi_mix = np.mean([stoi(sig, mix, 8000) for sig in s])
                stoi_est = np.mean([stoi(s[q], s_hat[q], 8000) for q in range(args.num_speakers)])

                # mix_filenames = speech_batch["filename"][k*args.num_speakers] + ".csv"
                mix_filenames = "__".join([f for f in speech_batch["filename"][k*args.num_speakers:(k+1)*args.num_speakers]]) + ".csv"
                results_filename = os.path.join(outdir, mix_filenames)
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

                # torchaudio.save("mix.wav", mixture, 16000)
                # for i in range(num_speakers):
                #     # save clean
                #     torchaudio.save(f"clean{i+1}.wav", clean[:, i], 16000)
                    
                #     # save estimated
                #     torchaudio.save(f"est{i+1}.wav", est[:, i], 16000)


            # mixture_processed = mixture / 1.1 / mixture.abs().max()
            # est = est / 1.1 / est.abs().max(dim=-1, keepdim=True).values

            # mixture_processed = mixture_processed.cpu()
            # est = est[:args.num_speakers].cpu().unsqueeze(0)
            # clean = speech_batch["audio"].permute(1, 0, 2)
            # # clean_noise = noise_batch["audio"].permute(1, 0, 2)
            # sisdr_est, perm = permutation_invariant_training(est, clean, scale_invariant_signal_distortion_ratio)
            # sisdr_est = sisdr_est.item()
            # est = pit_permutate(est, perm)
            # sisdr_mix = scale_invariant_signal_distortion_ratio(mixture_processed.repeat(1, args.num_speakers, 1), clean)
            # sisdr_mix = sisdr_mix.mean().item()

            # torchaudio.save(os.path.join(outdir, "mix.wav"), mixture_processed, 16000)
            # for i in range(args.num_speakers):
            #     # save clean
            #     torchaudio.save(os.path.join(outdir, f"clean{i+1}.wav"), clean[:, i], 16000)
                
            #     # save estimated
            #     torchaudio.save(os.path.join(outdir, f"est{i+1}.wav"), est[:, i], 16000)

            # resample = torchaudio.transforms.Resample(16000, 8000)
            # est = resample(est).squeeze(0).numpy()
            # clean = resample(clean).squeeze(0).numpy()
            # mixture_processed = resample(mixture_processed).squeeze(0).numpy()
            # pesq_mix = np.mean([pesq(8000, s, mixture_processed, "nb") for s in clean])
            # pesq_est = np.mean([pesq(8000, clean[i], est[i], "nb") for i in range(args.num_speakers)])
            # estoi_mix = np.mean([stoi(s, mixture_processed, 8000, extended=True) for s in clean])
            # estoi_est = np.mean([stoi(clean[i], est[i], 8000, extended=True) for i in range(args.num_speakers)])

            # with open(results_filename, "w") as f:
            #     fieldnames = list(param_grid.keys()) + ["sisdr_est", "pesq_est", "estoi_est", "sisdr_mix", "pesq_mix", "estoi_mix"]
            #     writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            #     writer.writeheader()
            #     df = pd.DataFrame(columns=fieldnames)
            #     df.loc[len(df)] = {
            #         **hyperparams,
            #         "sisdr_est": sisdr_est,
            #         "pesq_est": pesq_est,
            #         "estoi_est": estoi_est,
            #         "sisdr_mix": sisdr_mix,
            #         "pesq_mix": pesq_mix,
            #         "estoi_mix": estoi_mix
            #     }

            #     print(df)

            #     writer.writerow({
            #         **hyperparams,
            #         "sisdr_est": f"{sisdr_est: .2f}",
            #         "pesq_est": f"{pesq_est: .2f}",
            #         "estoi_est": f"{estoi_est: .2f}",
            #         "sisdr_mix": f"{sisdr_mix: .2f}",
            #         "pesq_mix": f"{pesq_mix: .2f}",
            #         "estoi_mix": f"{estoi_mix: .2f}"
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
    cfg["warm_init"] = args.warm_init
     
    # if model_type == "speech":
    #     cfg["data"]["voxceleb2"] = None
    cfg["diffusion"]["inference"]["mode"] = "separation"
    cfg["diffusion"]["inference"]["treshold_on_grads"] = False
    cfg["diffusion"]["inference"]["data_consistency"] = False
    cfg["diffusion"]["inference"]["rec_loss_domain"] = "freq"
    # cfg["model"]["params"]["log_dir"] = run_dir
    # cfg["model"]["params"]["run_name"] = args.run_name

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
    parser.add_argument("--inverse_sampler", type=str, default="daps", choices=["dps", "daps"])
    parser.add_argument("--num_mixtures", type=int, default=5, help='number of mixtures to evaluate on')
    parser.add_argument("--num_speakers", type=int, default=2, help='number of mixtures to evaluate on')
    parser.add_argument("--loss_domain", type=str, default="freq", choices=["time", "freq", "freq_full"])
    # parser.add_argument("--noise_run_name", type=str, default="/dsi/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/noise_prior_wham_res_block=2/runs/2025-06-30_14-47-08/", required=False, help='Directory containing the run logs')
    # parser.add_argument("--treshold_on_grads", type=int, default=0, help='reconstruction gradients clipping threshold')
    # parser.add_argument("--data_consistency", default=False, action="store_true", help='enforce data consistency during inference')
    parser.add_argument("--warm_init", default=False, action="store_true", help='enforce data consistency during inference')

    args = parser.parse_args()

    speech_cfg = load_cfg(args, "speech", "pesq")
    noise_cfg = load_cfg(args, "noise")

    # # root_dir = pyrootutils.find_root(search_from=__file__, indicator=".project-root")
    # # run_dir = join(root_dir, args.run_name)
    # run_dir = args.run_name

    # config_path = join(run_dir, ".hydra")
    # ckpt_path = join(run_dir, "checkpoints")
    # ckpt_path = glob(f"{ckpt_path}/epoch=*.ckpt")[0]

    # cfg = yaml.safe_load(Path(join(config_path, "config.yaml")).read_text())
    # hydra_cfg = yaml.safe_load(Path(join(config_path, "hydra.yaml")).read_text())
    # hydra_cfg = OmegaConf.create(hydra_cfg["hydra"])

    # cfg["ckpt_path"] = ckpt_path
    # cfg["logger"] = None
     
    # cfg["data"]["voxceleb2"] = None
    # cfg["diffusion"]["inference"]["mode"] = "separation"
    # cfg["diffusion"]["inference"]["treshold_on_grads"] = args.treshold_on_grads
    # cfg["diffusion"]["inference"]["data_consistency"] = args.data_consistency
    # # cfg["model"]["params"]["log_dir"] = run_dir
    # # cfg["model"]["params"]["run_name"] = args.run_name

    # # Resolve hydra config
    # def hydra_resolver(x):
    #     elements = x.split(".")
    #     _hydra_cfg = hydra_cfg
    #     for element in elements:
    #         _hydra_cfg = _hydra_cfg[element]
    #     return _hydra_cfg
    # OmegaConf.register_new_resolver("hydra", hydra_resolver)
    # cfg = OmegaConf.create(cfg)

    evaluate(speech_cfg, noise_cfg)
    