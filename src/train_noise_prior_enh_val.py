from functools import partial
from glob import glob
from pathlib import Path
import random
from typing import List, Tuple
import os
from os.path import join
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import warnings

import yaml
warnings.filterwarnings("ignore")

import torch
from torch.utils.data import ConcatDataset
import hydra
import pyrootutils
from lightning import LightningDataModule, LightningModule, Trainer, seed_everything
from pytorch_lightning.utilities.model_summary import ModelSummary
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, OmegaConf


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
from data.noise_datamodule import NoiseDataModule
from src.models.noise_lightning_model_with_enh import Diffusion
from src.models.visual_encoders.avhubert import AVHubertFinetuned
from models.visual_encoders.braven import BRAVEn

log = utils.get_pylogger(__name__)


def load_model(speech_cfg):
    assert speech_cfg.ckpt_path
    ema_model = torch.load(speech_cfg.ckpt_path, map_location="cpu", weights_only=False)["ema"]
    # ema_model = ema_model.cuda()
    ema_model.eval()
    ema_model.inplace_lerp = partial(ema_model.inplace_lerp.func, auto_move_device=True, coerce_dtype=False)
    ema_model.inplace_copy = partial(ema_model.inplace_copy.func, auto_move_device=True, coerce_dtype=False)
    log.info("Model loaded successfully!")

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
    return ema_model, visual_encoder, video_transform


def load_cfg(noise_inference_hp, model_type="speech", metric=None):
    assert model_type in ["speech", "noise"]
    run_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/experiments/speech_prior_vox2_braven/runs/2025-07-29_03-36-18/"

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
    cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = noise_inference_hp.sde_hp.sigma_max
    cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = noise_inference_hp.sde_hp.sigma_min
    cfg["diffusion"]["inference"]["sampling_params"]["T"] = noise_inference_hp["T"]
    cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = noise_inference_hp["Schurn"]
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


# @hydra.main(version_base="1.3", config_path="configs", config_name="train")
@hydra.main(config_path="configs_new", config_name="conf")
def train(cfg: DictConfig) -> Tuple[dict, dict]:

    OmegaConf.set_struct(cfg, False)  # Allow writing keys
    seed_everything(cfg.seed, workers=True)

    # Load EMA checkpoint for speech prior
    speech_cfg = load_cfg(cfg.diffusion.inference.sampling_params, "speech", "pesq")    
    log.info(f"Loading speech prior checkpoint from {speech_cfg.ckpt_path}")
    speech_ema_model, visual_encoder, video_transform = load_model(speech_cfg)
    log.info("Model loaded successfully!\n")

    log.info(f"Instantiating datamodule")
    dnsmos_trainset = hydra.utils.instantiate(cfg.data.dnsmos)
    wham_trainset = hydra.utils.instantiate(cfg.data.wham)
    audioset_trainset = hydra.utils.instantiate(cfg.data.audioset)
    trainset = [dnsmos_trainset, wham_trainset, audioset_trainset]
    trainset = [d for d in trainset if d is not None]
    trainset = ConcatDataset(trainset)
    datamodule = NoiseDataModule(trainset, **cfg.data, val_enhancement=True, speech_dataset_params=speech_cfg.data.val_dataset, video_transform=video_transform)

    log.info(f"Instantiating noise model")
    diffusion_backbone = hydra.utils.instantiate(cfg.model.diffusion_backbone)
    cfg.diffusion.inference.same_as_training = False
    model = Diffusion(diffusion_backbone, speech_ema_model, visual_encoder, cfg, speech_cfg)

    callbacks = utils.instantiate_callbacks(cfg.callbacks)

    run_id, ckpt_path = utils.get_wandb_run_id_and_ckpt_path(os.getcwd(), cfg.ckpt_path)
    if run_id:
        cfg.ckpt_path = ckpt_path
        if cfg.get("logger") is not None:
            cfg.logger.wandb.id = run_id
    
    log.info("Instantiating loggers...")
    logger: List[Logger] = utils.instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger, callbacks=callbacks)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)
    
    print(ModelSummary(model, max_depth=0))


    # Print options.
    print()
    print('Training options:')
    print()
    print(f'Output directory: {os.path.join(cfg.paths.log_dir, cfg.task_name)}')
    print(f'Batch size: {cfg.data.train_batch_size}')
    print()


    log.info("Starting training!")
    trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.ckpt_path)

    return


if __name__ == "__main__":
    train()
    