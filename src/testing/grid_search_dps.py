import csv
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
from src.testing.samplers.separation.dps import EulerHeunSamplerDPS

log = utils.get_pylogger(__name__)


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
    else:
        raise ValueError("Visual encoder unsupported.")

    log.info(f"Instantiating dataset")
    testset = hydra.utils.instantiate(cfg.data.val_dataset)
    testset = testset(video_transform=video_transform, audio_only=audio_only)
    testloader = DataLoader(testset, batch_size=2, shuffle=True, num_workers=1, generator=torch.Generator().manual_seed(1))
    
    log.info(f"Instantiating model")
    diffusion_backbone = hydra.utils.instantiate(cfg.model.diffusion_backbone)

    param_grid = {"sigma_max": [4, 3, 2],
                  "sigma_min": [1e-5],
                  "cfg_weight": [0.5, 0.8, 1],
                  "T": [401],
                  "zeta": [0.4, 0.5, 0.6, 0.7],
                  "Schurn": [30, 40]
                  }
    
    # param_grid = {"sigma_max": [5],
    #               "sigma_min": [1e-5],
    #               "cfg_weight": [0],
    #               "T": [201],
    #               "zeta": [0.3],
    #               "Schurn": [20]
    #               }

    model = Diffusion(diffusion_backbone, visual_encoder, cfg).cuda()
    for i, batch in enumerate(testloader):
        if i == 5:
            break
        results_filename = "__".join([f for f in batch["filename"]]) + ".csv"
        dirname = "grid_search_braven_vox2"
        model_name = cfg.ckpt_path.split("/")[-5]
        results_filename = os.path.join(dirname, "dps", model_name, results_filename)
        os.makedirs(os.path.dirname(results_filename), exist_ok=True)
        
        with open(results_filename, "w") as f:
            fieldnames = list(param_grid.keys()) + ["sisdr_est", "pesq_est", "stoi_est", "sisdr_mix", "pesq_mix", "stoi_mix"]
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            df = pd.DataFrame(columns=fieldnames)
            for j, hyperparams in enumerate(ParameterGrid(param_grid)):
                cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = hyperparams["sigma_max"]
                cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = hyperparams["sigma_min"]
                cfg["diffusion"]["inference"]["sampling_params"]["T"] = hyperparams["T"]
                cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = hyperparams["Schurn"]

                sampler = EulerHeunSamplerDPS(ema_model, model.sde, cfg)

                mixture = batch["audio"].sum(dim=0).cuda()
                vis_feat = model.get_visual_embeddings(batch["video"].cuda())
                num_speakers = vis_feat.size(0)
                cfg_weight = hyperparams["cfg_weight"]
                zeta = hyperparams["zeta"]

                est = sampler.separate(vis_feat, mixture, num_speakers, zeta, cfg_weight, model.device)
                mixture = mixture / 1.1 / mixture.abs().max()
                est = est / 1.1 / est.abs().max(dim=-1, keepdim=True).values

                mixture = mixture.cpu()
                est = est.cpu().unsqueeze(0)
                clean = batch["audio"].permute(1, 0, 2)
                sisdr_est, perm = permutation_invariant_training(est, clean, scale_invariant_signal_distortion_ratio)
                sisdr_est = sisdr_est.item()
                est = pit_permutate(est, perm)
                sisdr_mix = scale_invariant_signal_distortion_ratio(mixture.repeat(1, num_speakers, 1), clean)
                sisdr_mix = sisdr_mix.mean().item()

                # torchaudio.save("mix.wav", mixture, 16000)
                # for i in range(num_speakers):
                #     # save clean
                #     torchaudio.save(f"clean{i+1}.wav", clean[:, i], 16000)
                    
                #     # save estimated
                #     torchaudio.save(f"est{i+1}.wav", est[:, i], 16000)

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

                writer.writerow({
                    **hyperparams,
                    "sisdr_est": f"{sisdr_est: .2f}",
                    "pesq_est": f"{pesq_est: .2f}",
                    "stoi_est": f"{stoi_est: .2f}",
                    "sisdr_mix": f"{sisdr_mix: .2f}",
                    "pesq_mix": f"{pesq_mix: .2f}",
                    "stoi_mix": f"{stoi_mix: .2f}"
                })
                f.flush()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run_name", type=str, default="/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/speech_prior_vox2_braven/runs/2025-07-29_03-36-18/", required=False, help='Directory containing the run logs')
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
    OmegaConf.register_new_resolver("hydra", hydra_resolver)
    cfg = OmegaConf.create(cfg)

    evaluate(cfg)
    