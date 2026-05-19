import csv
from glob import glob
import os
import random
from typing import Any, Dict, Optional, Callable
from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from lightning import LightningDataModule


import pyrootutils
import torchaudio
pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


class ValDataset(Dataset):
    def __init__(self, num_val_audio, audio_len):
        super().__init__()
        self.num_val_audio = num_val_audio
        self.audio_len = audio_len

    def __len__(self):
        return self.num_val_audio
    
    def __getitem__(self, index):
        return {"audio": torch.randn(1, self.audio_len)}
    

class EnhancementTestDataset(Dataset):
    def __init__(self, val_dir, audio_len, norm_audio, video_transform, audio_only=False):
        self.audio_len = audio_len
        self.norm_audio = norm_audio
        self.video_transform = video_transform
        self.audio_only = audio_only

        self.rate_ratio = int(16000 / 25)  # 25 fps for video, 16000 Hz for audio
        mixtures_csv = os.path.join(val_dir, "mixtures.csv")
        self.mixtures_info = []
        with open(mixtures_csv, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.mixtures_info.append(row)

        mixtures_root = os.path.join(val_dir, 'vox2+dns')
        self.mixture_dir = sorted([os.path.join(mixtures_root, d) for d in os.listdir(mixtures_root)])
        # self.mouthcrop_filenames = random.choices(self.mouthcrop_filenames, k=num_files)

    def parse_csv(self, csv_filename, min_video_duration):
        video_filenames = []        

        # Open CSV file for reading
        with open(csv_filename, 'r') as csvfile:
            csv_reader = csv.DictReader(csvfile, delimiter='\t')
            
            # Iterate through each row in the CSV file
            for row in csv_reader:
                # if self.subset == "train" and "trainval" not in row["video"]:
                #     continue
                duration = int(row['num_frames'])
                video_path = os.path.join(self.speech_mouthcrops_dir, row['video']) + ".npz"
                if not os.path.exists(video_path):
                    continue
                if duration >= min_video_duration:
                    video_filenames.append(video_path)
        return video_filenames

    def __len__(self):
        return len(self.mixture_dir)
    
    def __getitem__(self, index):
        mix_dir = self.mixture_dir[index]

        info = self.mixtures_info[index]
        clean, fs = torchaudio.load(info["clean"])
        clean = clean[:, int(info["clean_start"]):int(info["clean_end"])]
        clean = clean / 1.1 / clean.abs().max()

        noise, fs = torchaudio.load(info["noise"])
        if noise.size(0) > 1:
            noise = noise.mean(dim=0, keepdim=True)
        noise = noise[:, int(info["noise_start"]):int(info["noise_end"])]
        noise = noise / 1.1 / noise.abs().max()

        snr = float(info["snr"])
        noise_gain = clean.std() / noise.std() * 10 ** (-snr/20)

        mixture = clean + noise_gain * noise
        
        if not self.audio_only:
            video_path = os.path.join(mix_dir, "mouthcrop.npz")
            video = np.load(video_path)["data"]

            video = self.video_transform(video)
            return {"video": video, "audio": clean, "noisy": mixture}
        else:
            return {"audio": clean, "noisy": mixture}


class NoiseDataModule(LightningDataModule):
    """DataModule for audio-visual datasets.

    Args:
        data_dir (str, optional): Path to data directory. Defaults to "data/".
    """  
    def __init__(
        self,
        trainset,
        train_batch_size,
        num_val_audio,
        audio_len,
        num_workers,
        val_enhancement=False,
        speech_dataset_params=None,
        video_transform=None,
        **kwargs
    ):
        super().__init__()

        # trainset and testset are expected to be instantiated before passing to DataModule
        self.trainset = trainset
        self.valset = ValDataset(num_val_audio, audio_len)
        self.val_enhancement = val_enhancement
        if val_enhancement:
            assert speech_dataset_params is not None
            val_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/val_files/enhancement/"
            self.val_enhancement = EnhancementTestDataset(val_dir, audio_len, True, video_transform, False)
            # num_mixtures = 4
            # self.val_enhancement.mouthcrop_filenames = random.choices(self.val_enhancement.mouthcrop_filenames, k=num_mixtures)
            # self.val_enhancement.noise_filenames = random.sample(self.val_enhancement.noise_filenames, k=num_mixtures)
        
        self.train_batch_size = train_batch_size
        self.val_batch_size = num_val_audio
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
            enh_sampler = DistributedSampler(self.val_enhancement, shuffle=False, num_replicas=1, rank=0)
            dataloader = DataLoader(self.val_enhancement, 
                                            batch_size=len(self.val_enhancement), 
                                            num_workers=self.num_workers, 
                                            sampler=enh_sampler,)
            
        else:
            dataloader = DataLoader(self.val_enhancement, 
                                            batch_size=len(self.val_enhancement), 
                                            num_workers=self.num_workers, 
                                            shuffle=False)
                
        return dataloader


    # def val_dataloader(self):
    #     if torch.cuda.device_count() > 1 and torch.distributed.is_initialized():
    #         # Use DistributedSampler for distributed training
    #         sampler = DistributedSampler(self.valset, shuffle=False, num_replicas=1, rank=0)
    #         dataloaders = [DataLoader(self.valset, batch_size=self.val_batch_size, num_workers=self.num_workers, sampler=sampler,)]

    #         if self.val_enhancement:
    #             enh_sampler = DistributedSampler(self.val_enhancement, shuffle=False, num_replicas=1, rank=0)
    #             dataloaders.append(DataLoader(self.val_enhancement, 
    #                                           batch_size=len(self.val_enhancement), 
    #                                           num_workers=self.num_workers, 
    #                                           sampler=enh_sampler,)
    #                                 )

            
    #     else:
    #         dataloaders = [DataLoader(self.valset, batch_size=self.val_batch_size, num_workers=self.num_workers, shuffle=False)]
    #         if self.val_enhancement:
    #             dataloaders.append(DataLoader(self.val_enhancement, 
    #                                           batch_size=len(self.val_enhancement), 
    #                                           num_workers=self.num_workers, 
    #                                           shuffle=False))
                
    #     return dataloaders


if __name__ == "__main__":
    pass
