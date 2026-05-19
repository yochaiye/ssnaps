from typing import List, Tuple
import os

from data.speech_datamodule import AVDataModule
from models.visual_encoders.avhubert import AVHubertFinetuned
from models.visual_encoders.braven import BRAVEn
# os.environ['CUDA_VISIBLE_DEVICES'] = '2'
import warnings
warnings.filterwarnings("ignore")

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
from models.speech_lightning_model_with_sep import Diffusion

log = utils.get_pylogger(__name__)


# @hydra.main(version_base="1.3", config_path="configs", config_name="train")
@hydra.main(config_path="configs_new", config_name="conf")
def train(cfg: DictConfig) -> Tuple[dict, dict]:

    OmegaConf.set_struct(cfg, False)  # Allow writing keys
    seed_everything(cfg.seed, workers=True)

    # visual encoder
    log.info(f"Instantiating visual encoder")

    audio_only = "av" not in cfg.model.diffusion_backbone._target_

    if cfg.model.video_encoder is None or audio_only:
        visual_encoder, video_transform = None, None
    elif cfg.model.video_encoder == "avhubert":
        visual_encoder, video_transform = AVHubertFinetuned()
    elif cfg.model.video_encoder == "braven":
        visual_encoder, video_transform = BRAVEn()
    else:
        raise ValueError("Visual encoder unsupported.")

    log.info(f"Instantiating datamodule")
    lrs3_trainset = hydra.utils.instantiate(cfg.data.lrs3)
    voxceleb2_trainset = hydra.utils.instantiate(cfg.data.voxceleb2)
    valset = hydra.utils.instantiate(cfg.data.val_dataset)
    datamodule = AVDataModule(lrs3_trainset, 
                              voxceleb2_trainset, 
                              valset,
                              video_transform, 
                              audio_only,
                              cfg.data.train_batch_size,
                              cfg.data.num_val_audio,
                              cfg.data.num_workers)
    
    log.info(f"Instantiating model")
    diffusion_backbone = hydra.utils.instantiate(cfg.model.diffusion_backbone)
    # cfg.diffusion.inference.same_as_training = True

    # cfg_sep = cfg.copy()
    cfg.diffusion.inference.same_as_training = False
    cfg["diffusion"]["inference"]["rec_loss_domain"] = "freq"
    cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_max"] = 3
    cfg["diffusion"]["inference"]["sampling_params"]["sde_hp"]["sigma_min"] = 1e-5
    cfg["diffusion"]["inference"]["sampling_params"]["T"] = 301
    cfg["diffusion"]["inference"]["sampling_params"]["Schurn"] = 30
    cfg["diffusion"]["inference"]["treshold_on_grads"] = False
    cfg["diffusion"]["inference"]["data_consistency"] = False
    cfg["diffusion"]["inference"]["rec_loss_domain"] = "freq"

    model = Diffusion(diffusion_backbone, visual_encoder, cfg)

    callbacks = utils.instantiate_callbacks(cfg.callbacks)

    log.info("Instantiating loggers...")
    run_id, ckpt_path = utils.get_wandb_run_id_and_ckpt_path(os.getcwd(), cfg.ckpt_path)
    if run_id:
        cfg.ckpt_path = ckpt_path
        if cfg.get("logger") is not None:
            cfg.logger.wandb.id = run_id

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
    