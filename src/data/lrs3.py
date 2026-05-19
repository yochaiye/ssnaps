import csv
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


class LRS3Dataset(Dataset):
    def __init__(self, videos_dir, mouthcrops_dir, audios_dir, audio_len, audio_std, norm_audio, video_transform, audio_only=False):
        self.videos_dir = videos_dir if videos_dir[-1] == "/" else videos_dir + "/"
        self.mouthcrops_dir = mouthcrops_dir if mouthcrops_dir[-1] == "/" else mouthcrops_dir + "/"
        self.audios_dir = audios_dir if audios_dir[-1] == "/" else audios_dir + "/"
        self.audio_std = audio_std
        self.audio_len = audio_len
        self.norm_audio = norm_audio
        self.video_transform = video_transform
        self.audio_only = audio_only

        video_lengths_csv = os.path.join(os.path.dirname(__file__), "split_files/LRS3/pretrain_trainval.csv")
        self.rate_ratio = int(16000 / 25)  # 25 fps for video, 16000 Hz for audio
        video_len = audio_len / self.rate_ratio
        self.mouthcrop_filenames = sorted(self.parse_csv(video_lengths_csv, video_len))

        self.rate_ratio = int(16000 / 25)  # 25 fps for video, 16000 Hz for audio

    def __len__(self):
        return len(self.mouthcrop_filenames)
    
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
                video_path = os.path.join(self.mouthcrops_dir, row['video']) + ".npz"
                if not os.path.exists(video_path):
                    continue
                if duration >= min_video_duration:
                    video_filenames.append(video_path)
        return video_filenames
    
    def __getitem__(self, index):
        mouthcrop_path = self.mouthcrop_filenames[index]
        path_without_ext = os.path.splitext(mouthcrop_path)[0]
        video_path = path_without_ext.replace(self.mouthcrops_dir, self.videos_dir) + ".mp4"
        audio_path = path_without_ext.replace(self.mouthcrops_dir, self.audios_dir) + ".wav"

        # load mouthcrop
        if not self.audio_only:
            mouthcrop = np.load(mouthcrop_path)["data"]
            num_frames = mouthcrop.shape[0]
            if num_frames * self.rate_ratio < self.audio_len:
                return self.__getitem__(random.randrange(len(self)))
            mouthcrop = torch.from_numpy(mouthcrop).float()
        else:
            num_frames = 0  # Dummy value for audio-only case

        # load audio
        audio, sample_rate = torchaudio.load(audio_path)
        assert sample_rate == 16000, f"Audio sample rate should be 16000, but got {sample_rate}"
        assert audio.shape[0] == 1, f"Audio should have 1 channel, but got {audio.shape[0]} channels"
        # if audio.shape[1] < self.audio_len:
        #     return self.__getitem__(np.random.randint(0, len(self)))
        
        # select random segment
        while True:
            start = random.randrange(0, audio.shape[1] - self.audio_len)
            end = start + self.audio_len
            v_start = int(start / self.rate_ratio)
            v_end = v_start + int(self.audio_len / self.rate_ratio)
            if v_end <= num_frames or self.audio_only:
                break

        audio = audio[:, start:end]
        if self.norm_audio:
            audio = audio / 1.1 / audio.abs().max()
            # audio = self.audio_std * audio / (audio.std() + 1e-8)

        if not self.audio_only:
            mouthcrop = mouthcrop[v_start:v_end]
            mouthcrop = self.video_transform(mouthcrop)
            mouthcrop = mouthcrop.unsqueeze(0)

            return {"video": mouthcrop, "audio": audio}
        else:
            return {"audio": audio}
    

class LRS3Dataset_Iterable(IterableDataset):
    def __init__(self, dataset: LRS3Dataset):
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
                

class LRS3TestDataset(Dataset):
    def __init__(self, videos_dir, mouthcrops_dir, audios_dir, audio_len, audio_std, norm_audio, video_transform, num_files, audio_only=False):
        self.videos_dir = videos_dir if videos_dir[-1] == "/" else videos_dir + "/"
        self.mouthcrops_dir = mouthcrops_dir if mouthcrops_dir[-1] == "/" else mouthcrops_dir + "/"
        self.audios_dir = audios_dir if audios_dir[-1] == "/" else audios_dir + "/"
        self.audio_std = audio_std
        self.audio_len = audio_len
        self.norm_audio = norm_audio
        self.video_transform = video_transform
        self.audio_only = audio_only

        video_lengths_csv = os.path.join(os.path.dirname(__file__), "split_files/LRS3/test.csv")
        self.rate_ratio = int(16000 / 25)  # 25 fps for video, 16000 Hz for audio
        video_len = audio_len / self.rate_ratio
        self.num_files = num_files
        self.mouthcrop_filenames = sorted(self.parse_csv(video_lengths_csv, video_len))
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
                video_path = os.path.join(self.mouthcrops_dir, row['video']) + ".npz"
                if not os.path.exists(video_path):
                    continue
                if duration >= min_video_duration:
                    video_filenames.append(video_path)
        return video_filenames

    def __len__(self):
        return len(self.mouthcrop_filenames)
    
    def __getitem__(self, index):
        mouthcrop_path = self.mouthcrop_filenames[index]
        path_without_ext = os.path.splitext(mouthcrop_path)[0]
        video_path = path_without_ext.replace(self.mouthcrops_dir, self.videos_dir) + ".mp4"
        audio_path = path_without_ext.replace(self.mouthcrops_dir, self.audios_dir) + ".wav"

        # load mouthcrop
        if not self.audio_only:
            mouthcrop = np.load(mouthcrop_path)["data"]
            num_frames = mouthcrop.shape[0]
            if num_frames * self.rate_ratio < self.audio_len:
                return self.__getitem__(random.randrange(len(self)))
            mouthcrop = torch.from_numpy(mouthcrop).float()
        else:
            num_frames = 0  # Dummy value for audio-only case

        # load audio
        audio, sample_rate = torchaudio.load(audio_path)
        assert sample_rate == 16000, f"Audio sample rate should be 16000, but got {sample_rate}"
        assert audio.shape[0] == 1, f"Audio should have 1 channel, but got {audio.shape[0]} channels"
        
        # select random segment
        while True:
            start = 0
            end = start + self.audio_len
            v_start = int(start / self.rate_ratio)
            v_end = v_start + int(self.audio_len / self.rate_ratio)
            if v_end <= num_frames or self.audio_only:
                break

        audio = audio[:, start:end]
        if self.norm_audio:
            audio = audio / 1.1 / audio.abs().max()
            # audio = self.audio_std * audio / (audio.std() + 1e-8)

        video_id = "_".join(path_without_ext.split("/")[-2:])
        if not self.audio_only:
            mouthcrop = mouthcrop[v_start:v_end]
            mouthcrop = self.video_transform(mouthcrop)
            mouthcrop = mouthcrop.unsqueeze(0)

            return {"video": mouthcrop, "audio": audio, "filename": video_id}
        else:
            return {"audio": audio, "filename": video_id}