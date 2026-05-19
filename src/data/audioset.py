import glob
import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset, IterableDataset
import numpy as np


class AudioSetDataset(Dataset):
    def __init__(self, audios_dir, audio_len, audio_std, norm_audio):
        self.train_files = glob.glob(os.path.join(audios_dir, "*/*.wav"))
        self.audio_std = audio_std
        self.audio_len = audio_len
        self.norm_audio = norm_audio
        

    def __len__(self):
        return len(self.train_files)
    
    def __getitem__(self, index):
        # audio_path = os.path.join(self.audios_dir, self.train_files[index])
        audio_path = self.train_files[index]

        # load audio
        audio, sample_rate = torchaudio.load(audio_path)
        assert sample_rate == 16000, f"Audio sample rate should be 16000, but got {sample_rate}"
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        if audio.shape[1] < self.audio_len:
            return self.__getitem__(random.randrange(len(self)))
        
        # select random segment
        start = random.randrange(0, audio.shape[1] - self.audio_len)
        end = start + self.audio_len

        audio = audio[:, start:end]
        if audio.std() == 0:
            return self.__getitem__(random.randrange(len(self)))
        if self.norm_audio:
            audio = audio / 1.1 / audio.abs().max()
            # audio = self.audio_std * audio / (audio.std() + 1e-8)

        return {"audio": audio}
        

# audios_dir = "/dsi/gannot-lab1/datasets/AudioSet_noise/train/"
# ds = AudioSetDataset(audios_dir, 64000, 0.139, True)
# ds[10]

        