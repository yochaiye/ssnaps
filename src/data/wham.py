import glob
import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset, IterableDataset
import numpy as np


class WHAMDataset(Dataset):
    def __init__(self, audios_dir, audio_len, audio_std, norm_audio, train_split=True):
        self.audios_dir = audios_dir if audios_dir[-1] == "/" else audios_dir + "/"
        self.audio_std = audio_std
        self.audio_len = audio_len
        self.norm_audio = norm_audio

        if train_split:
            train_dir = os.path.join(audios_dir, "tr", "*.wav")
            self.filenames = glob.glob(train_dir)

            val_dir = os.path.join(audios_dir, "cv", "*.wav")
            self.filenames += glob.glob(val_dir)
        else:
            test_dir = os.path.join(audios_dir, "tt", "*.wav")
            self.filenames = glob.glob(test_dir)

    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, index):
        # audio_path = os.path.join(self.audios_dir, self.filenames[index])
        audio_path = self.filenames[index]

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
    


# class VoxCeleb2Dataset_Iterable(IterableDataset):
#     def __init__(self, dataset: VoxCeleb2Dataset):
#         """
#         Args:
#             dataset (LRS3Dataset): The underlying dataset from which to sample.
#         """
#         super().__init__()
#         self.dataset = dataset

#     def __iter__(self):
#         while True:
#             # Randomly select an index from the dataset
#             idx = random.randint(0, len(self.dataset) - 1)
#             # Fetch the sample corresponding to the random index
#             yield self.dataset[idx]
        

# audios_dir = "/dsi/gannot-lab2/datasets2/dnsmos_noise"
# ds = DNSMOSDataset(audios_dir, 63840, 0.12, True)
# ds[10]

        