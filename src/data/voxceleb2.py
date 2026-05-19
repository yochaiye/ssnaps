import glob
import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset, IterableDataset
import numpy as np


def cut_or_pad(data, size, dim=0):
    """
    Pads or trims the data along a dimension.
    """
    if data.size(dim) < size:
        padding = size - data.size(dim)
        data = torch.nn.functional.pad(data, (0, 0, 0, padding), "constant")
        size = data.size(dim)
    elif data.size(dim) > size:
        data = data[:size]
    assert data.size(dim) == size
    return data


class VoxCeleb2Dataset(Dataset):
    def __init__(self, videos_dir, mouthcrops_dir, audios_dir, audio_len, audio_std, norm_audio, video_transform, audio_only=False):
        self.videos_dir = videos_dir if videos_dir[-1] == "/" else videos_dir + "/"
        self.mouthcrops_dir = mouthcrops_dir if mouthcrops_dir[-1] == "/" else mouthcrops_dir + "/"
        self.audios_dir = audios_dir if audios_dir[-1] == "/" else audios_dir + "/"
        self.audio_std = audio_std
        self.audio_len = audio_len
        self.norm_audio = norm_audio
        self.video_transform = video_transform

        self.mouthcrop_filenames = glob.glob(os.path.join(mouthcrops_dir, "*/*/*.npz"))
        self.mouthcrop_filenames = sorted(self.mouthcrop_filenames)

        self.rate_ratio = int(16000 / 25)  # 25 fps for video, 16000 Hz for audio

    def __len__(self):
        return len(self.mouthcrop_filenames)
    
    def __getitem__(self, index):
        mouthcrop_path = self.mouthcrop_filenames[index]
        path_without_ext = os.path.splitext(mouthcrop_path)[0]
        video_path = path_without_ext.replace(self.mouthcrops_dir, self.videos_dir) + ".mp4"
        audio_path = path_without_ext.replace(self.mouthcrops_dir, self.audios_dir) + ".wav"

        # load mouthcrop
        mouthcrop = np.load(mouthcrop_path)["data"]
        num_frames = mouthcrop.shape[0]
        if num_frames * self.rate_ratio < self.audio_len:
            return self.__getitem__(random.randrange(len(self)))
        mouthcrop = torch.from_numpy(mouthcrop).float()

        # load audio
        audio, sample_rate = torchaudio.load(audio_path)
        assert sample_rate == 16000, f"Audio sample rate should be 16000, but got {sample_rate}"
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        
        # select random segment
        while True:
            start = random.randrange(0, audio.shape[1] - self.audio_len)
            end = start + self.audio_len
            v_start = int(start / self.rate_ratio)
            v_end = v_start + int(self.audio_len / self.rate_ratio)
            if v_end <= num_frames:
                break

        audio = audio[:, start:end]
        if self.norm_audio:
            audio = audio / 1.1 / audio.abs().max()
            # audio = self.audio_std * audio / (audio.std() + 1e-8)

        mouthcrop = mouthcrop[v_start:v_end]
        mouthcrop = self.video_transform(mouthcrop)
        mouthcrop = mouthcrop.unsqueeze(0)

        video_id = "_".join(path_without_ext.split("/")[-3:])

        return {"video": mouthcrop, "audio": audio, 'filename': video_id}
    


class VoxCeleb2Dataset_Iterable(IterableDataset):
    def __init__(self, dataset: VoxCeleb2Dataset):
        """
        Args:
            dataset (LRS3Dataset): The underlying dataset from which to sample.
        """
        super().__init__()
        self.dataset = dataset

    def __iter__(self):
        while True:
            # Randomly select an index from the dataset
            idx = random.randint(0, len(self.dataset) - 1)
            # Fetch the sample corresponding to the random index
            yield self.dataset[idx]
        

# videos_dir = "/dsi/gannot-lab2/datasets2/VoxCeleb2/dev/mp4/"
# audios_dir = "/dsi/gannot-lab2/datasets2/VoxCeleb2/dev/audios/"
# mouthcrops_dir = "/dsi/gannot-lab2/datasets2/VoxCeleb2/dev/mouth_crops/"
# import sys
# sys.path.extend(["/home/dsi/yochai_yemini/PhD/Year6/av_hubert/avhubert", "/home/dsi/yochai_yemini/PhD/Year6/av_hubert/fairseq"])
# import utils as avhubert_utils
# transform = avhubert_utils.Compose([
#       avhubert_utils.Normalize(0.0, 255.0),
#       avhubert_utils.CenterCrop((88, 88)),
#       avhubert_utils.Normalize(0, 0.5)])
# ds = VoxCeleb2Dataset(videos_dir, mouthcrops_dir, audios_dir, audio_std=0.057, audio_len=16000*3, video_transform=transform)
# ds[10]

        