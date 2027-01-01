import os
import random
from typing import Any, Dict, Optional, Callable
from functools import partial

import torch
from torch.utils.data import Dataset, ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from lightning import LightningDataModule


import pyrootutils
pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


class AVDataModule(LightningDataModule):
    """DataModule for audio-visual datasets.

    Args:
        data_dir (str, optional): Path to data directory. Defaults to "data/".
    """  
    def __init__(
        self,
        lrs3_trainset, 
        voxceleb2_trainset,
        valset,
        num_val_files,
        video_transform,
        audio_only,
        train_batch_size,
        val_batch_size,
        num_workers
    ):
        super().__init__()

        # trainset and testset are expected to be instantiated before passing to DataModule
        trainset = []
        if lrs3_trainset:
            self.lrs3_trainset = lrs3_trainset(video_transform=video_transform, audio_only=audio_only)
            trainset.append(self.lrs3_trainset)
        if voxceleb2_trainset:
            self.voxceleb2_trainset = voxceleb2_trainset(video_transform=video_transform)
            trainset.append(self.voxceleb2_trainset)
        self.trainset = ConcatDataset(trainset)
        self.valset = valset(video_transform=video_transform, audio_only=audio_only)
        self.valset.mouthcrop_filenames = random.choices(self.valset.mouthcrop_filenames, k=num_val_files)
        
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.num_workers = num_workers


        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)
        

    def train_dataloader(self):
        if torch.cuda.device_count() > 1 and torch.distributed.is_initialized():
            # Use DistributedSampler for distributed training
            sampler = DistributedSampler(self.trainset, shuffle=True)
            return DataLoader(self.trainset, 
                              batch_size=self.train_batch_size, 
                              num_workers=self.num_workers, 
                              sampler=sampler, 
                              drop_last=True)
        else:
            return DataLoader(self.trainset, 
                              batch_size=self.train_batch_size, 
                              num_workers=self.num_workers, 
                              shuffle=True, 
                              drop_last=True)


    def val_dataloader(self):
        if torch.cuda.device_count() > 1 and torch.distributed.is_initialized():
            # Use DistributedSampler for distributed training
            sampler = DistributedSampler(self.valset, shuffle=False, num_replicas=1, rank=0)
            return DataLoader(self.valset, 
                              batch_size=self.val_batch_size, 
                              num_workers=self.num_workers, 
                              sampler=sampler,
                              )
        else:
            return DataLoader(self.valset, 
                            batch_size=self.val_batch_size, 
                            num_workers=self.num_workers,
                            shuffle=False)
        
    def test_dataloader(self):
            return DataLoader(self.valset, 
                            batch_size=self.val_batch_size, 
                            num_workers=self.num_workers,
                            shuffle=False)


if __name__ == "__main__":
    pass
