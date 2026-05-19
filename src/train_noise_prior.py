from typing import List, Tuple
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '3'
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
from data.noise_datamodule import NoiseDataModule
from src.models.lightning_model import Diffusion

log = utils.get_pylogger(__name__)


# @hydra.main(version_base="1.3", config_path="configs", config_name="train")
@hydra.main(config_path="configs_new", config_name="conf")
def train(cfg: DictConfig) -> Tuple[dict, dict]:

    OmegaConf.set_struct(cfg, False)  # Allow writing keys
    seed_everything(cfg.seed, workers=True)

    log.info(f"Instantiating datamodule")
    dnsmos_trainset = hydra.utils.instantiate(cfg.data.dnsmos)
    wham_trainset = hydra.utils.instantiate(cfg.data.wham)
    audioset_trainset = hydra.utils.instantiate(cfg.data.audioset)
    trainset = [dnsmos_trainset, wham_trainset, audioset_trainset]
    trainset = [d for d in trainset if d is not None]
    trainset = ConcatDataset(trainset)
    datamodule = NoiseDataModule(trainset, **cfg.data)
    
    log.info(f"Instantiating model")
    diffusion_backbone = hydra.utils.instantiate(cfg.model.diffusion_backbone)
    cfg.diffusion.inference.same_as_training = True
    model = Diffusion(diffusion_backbone, None, cfg)

    callbacks = utils.instantiate_callbacks(cfg.callbacks)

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
    