import pandas as pd
from functools import partial
from typing import Tuple
import os

import numpy as np
import torchaudio
from tqdm import tqdm
# os.environ['CUDA_VISIBLE_DEVICES'] = '7'
import warnings
warnings.filterwarnings("ignore")

import hydra
import pyrootutils
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from argparse import ArgumentParser
from os.path import join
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
from models.visual_encoders.braven import BRAVEn
from src.sde.edm import EDM
from src.testing.samplers.separation_with_noise.dps_new import EulerHeunSamplerDPS

log = utils.get_pylogger(__name__)


def load_model(ckpt_path):
    assert ckpt_path
    ema_model = torch.load(ckpt_path, map_location="cpu", weights_only=False)["ema"]
    ema_model = ema_model.cuda()
    ema_model.eval()
    ema_model.inplace_lerp = partial(ema_model.inplace_lerp.func, auto_move_device=True, coerce_dtype=False)
    ema_model.inplace_copy = partial(ema_model.inplace_copy.func, auto_move_device=True, coerce_dtype=False)
    log.info("Model loaded successfully!")
    return ema_model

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
    assert speech_cfg.ckpt_path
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
    else:
        raise ValueError("Visual encoder unsupported.")

    log.info(f"Instantiating speech dataset")
    speech_testset = hydra.utils.instantiate(speech_cfg.data.val_dataset)
    speech_testset = speech_testset(video_transform=video_transform, audio_only=audio_only)
    speech_testloader = DataLoader(speech_testset, batch_size=1, shuffle=True, num_workers=1, generator=torch.Generator().manual_seed(1234))

    log.info(f"Instantiating noise dataset")
    audio_len = speech_cfg.data.val_dataset.audio_len
    from src.data.wham import WHAMDataset
    from src.data.audioset import AudioSetDataset
    noise_testset = WHAMDataset("/dsi/gannot-lab2/datasets2/wham_noise/",
                                audio_len, 0, True, False)
    # noise_testset = AudioSetDataset("/dsi/gannot-lab1/datasets/AudioSet_noise/test/",
    #                             audio_len, 0, True)
    # noise_testset = hydra.utils.instantiate(noise_cfg.data.wham, audio_len=audio_len, train_split=False)
    noise_testloader = DataLoader(noise_testset, batch_size=1, shuffle=True, num_workers=1, generator=torch.Generator().manual_seed(1234))

    # In reality the speech and noise constituents use the same SDE, but here we define two because
    # the speech and noise have different preconditioning (cskip etc) which are implemented in the SDE objects
    speech_sde = EDM(speech_cfg.diffusion.sde_hp)
    noise_sde = EDM(noise_cfg.diffusion.sde_hp)
    
    log.info(f"Instantiating model")
    diffusion_backbone = torch.nn.Module()
    # diffusion_backbone = hydra.utils.instantiate(speech_cfg.model.diffusion_backbone)

    
    param_grid = {"sigma_max": [2],
                  "sigma_min": [1e-5],
                  "cfg_weight": [0.8],
                  "T": [401],
                  "zeta": [0.5],
                  "Schurn": [40]
                  }

    # We define the speech model just because it makes it easier to handle the lip video encoding
    speech_model = Diffusion(diffusion_backbone, visual_encoder, speech_cfg).cuda()

    fieldnames = list(param_grid.keys()) + ["sisdr_est", "pesq_est", "stoi_est", "sisdr_mix", "pesq_mix", "stoi_mix"]
    for snr in [0]:
        outdir = os.path.join("test_results", "enhancement", f"snr={snr}")
        os.makedirs(outdir, exist_ok=True)
        print(f"Evaluating for SNR = {snr} dB")
        df = pd.DataFrame(columns=fieldnames)
        for i, (speech_batch, noise_batch) in enumerate(tqdm(zip(speech_testloader, noise_testloader), total=args.num_mixtures)):
            if i == args.num_mixtures:
                break
            
            for hyperparams in ParameterGrid(param_grid):
                speech_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = hyperparams["sigma_max"]
                speech_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = hyperparams["sigma_min"]
                speech_cfg["diffusion"]["inference"]["sampling_params"]["T"] = hyperparams["T"]
                speech_cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = hyperparams["Schurn"]
                noise_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = hyperparams["sigma_max"]
                noise_cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = hyperparams["sigma_min"]
                noise_cfg["diffusion"]["inference"]["sampling_params"]["T"] = hyperparams["T"]
                noise_cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = hyperparams["Schurn"]

                sampler = EulerHeunSamplerDPS(speech_ema_model, noise_ema_model, speech_sde, noise_sde, speech_cfg, noise_cfg)

                energy_speech = torch.linalg.vector_norm(speech_batch["audio"], ord=2, dim=-1) ** 2
                mixture_weights = [1]

                energy_noise = torch.linalg.vector_norm(noise_batch["audio"], ord=2, dim=-1) ** 2
                original_snr_db = 10 * (torch.log10(energy_speech[0]) - torch.log10(energy_noise))
                noise_gain = 10 ** ((original_snr_db - snr) / 20.0)
                mixture_weights.append(noise_gain.squeeze())
                mixture_weights = torch.FloatTensor(mixture_weights)
                
                signals = torch.cat((speech_batch["audio"], noise_batch["audio"]), dim=0)
                weighted_signals = signals * mixture_weights.view(len(mixture_weights), 1, 1)
                mixture = weighted_signals.sum(dim=0).cuda()
                vis_feat = speech_model.get_visual_embeddings(speech_batch["video"].cuda())
                num_speakers = vis_feat.size(0)
                cfg_weight = hyperparams["cfg_weight"]
                zeta = hyperparams["zeta"]

                # warm_init = batch["audio"].clone().cuda()
                # warm_init = warm_init + 0.1 * batch["audio"].flip(dims=[0]).cuda()
                # warm_init = warm_init.squeeze(1)
                warm_init = None
                mixture_weights = None # mixture_weights.cuda()
                est = sampler.separate(vis_feat, mixture, num_speakers, zeta, cfg_weight, speech_model.device, warm_init, mixture_weights)
                mixture = mixture / 1.1 / mixture.abs().max()
                est = est / 1.1 / est.abs().max(dim=-1, keepdim=True).values

                mixture = mixture.cpu()
                est = est[:num_speakers].cpu().unsqueeze(0)
                clean = speech_batch["audio"].permute(1, 0, 2)
                # clean_noise = noise_batch["audio"].permute(1, 0, 2)
                sisdr_est, perm = permutation_invariant_training(est, clean, scale_invariant_signal_distortion_ratio)
                sisdr_est = sisdr_est.item()
                est = pit_permutate(est, perm)
                sisdr_mix = scale_invariant_signal_distortion_ratio(mixture.repeat(1, num_speakers, 1), clean)
                sisdr_mix = sisdr_mix.mean().item()

                torchaudio.save(os.path.join(outdir, "mix.wav"), mixture, 16000)
                for i in range(num_speakers):
                    # save clean
                    torchaudio.save(os.path.join(outdir, f"clean{i+1}.wav"), clean[:, i], 16000)
                    
                    # save estimated
                    torchaudio.save(os.path.join(outdir, f"est{i+1}.wav"), est[:, i], 16000)

                resample = torchaudio.transforms.Resample(16000, 8000)
                est = resample(est).squeeze(0).numpy()
                clean = resample(clean).squeeze(0).numpy()
                mixture = resample(mixture).squeeze(0).numpy()
                pesq_mix = np.mean([pesq(8000, s, mixture, "nb") for s in clean])
                pesq_est = np.mean([pesq(8000, clean[i], est[i], "nb") for i in range(num_speakers)])
                stoi_mix = np.mean([stoi(s, mixture, 8000) for s in clean])
                stoi_est = np.mean([stoi(clean[i], est[i], 8000) for i in range(num_speakers)])

                df.loc[len(df)] = {
                    **hyperparams,
                    "sisdr_est": sisdr_est,
                    "pesq_est": pesq_est,
                    "stoi_est": stoi_est,
                    "sisdr_mix": sisdr_mix,
                    "pesq_mix": pesq_mix,
                    "stoi_mix": stoi_mix
                }
                print(df)

        print("Evaluation complete!")
        print("Average metrics:")
        print(f"SISDR_est = {df['sisdr_est'].mean():.2f}")
        print(f"PESQ_est = {df['pesq_est'].mean():.2f}")
        print(f"STOI_est = {df['stoi_est'].mean():.2f}")
        print(f"SISDR_mix = {df['sisdr_mix'].mean():.2f}")
        print(f"PESQ_mix = {df['pesq_mix'].mean():.2f}")
        print(f"STOI_mix = {df['stoi_mix'].mean():.2f}")
        outfile = speech_cfg.ckpt_path.split('/')[7] + "__" + noise_cfg.ckpt_path.split('/')[7]
        df.to_csv(os.path.join(outdir, outfile+'.csv'), index=False)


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
    cfg["diffusion"]["inference"]["treshold_on_grads"] = args.treshold_on_grads
    cfg["diffusion"]["inference"]["data_consistency"] = args.data_consistency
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
    parser.add_argument("--speech_run_name", type=str, default="/dsi/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/speech_prior_vox2_braven/runs/2025-07-29_03-36-18/", required=False, help='Directory containing the run logs')
    # parser.add_argument("--noise_run_name", type=str, default="/dsi/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/noise_prior_audioset_L/runs/2025-08-04_18-03-17/", required=False, help='Directory containing the run logs')
    parser.add_argument("--noise_run_name", type=str, default="/dsi/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/noise_prior_wham_res_block=2/runs/2025-06-30_14-47-08/", required=False, help='Directory containing the run logs')
    parser.add_argument("--num_mixtures", type=int, default=20, help='number of mixtures to evaluate on')
    parser.add_argument("--treshold_on_grads", type=int, default=0, help='reconstruction gradients clipping threshold')
    parser.add_argument("--data_consistency", default=False, action="store_true", help='enforce data consistency during inference')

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
    