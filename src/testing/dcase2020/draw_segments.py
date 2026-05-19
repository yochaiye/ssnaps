import os
import torch
import torchaudio
import random

from tqdm import tqdm

root_dir = "/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/"
audio_dir_in = os.path.join(root_dir, "audio", "test")
audio_dir_out = os.path.join(root_dir, "audio", "test_trunc_6s")
os.makedirs(audio_dir_out, exist_ok=True)

for filename in tqdm(os.listdir(audio_dir_in)):
    assert filename.endswith('.wav')
    filepath_in = os.path.join(audio_dir_in, filename)
    s, fs = torchaudio.load(filepath_in)
    seg_len = 6 * fs  # 4 seconds
    start_sample = random.randint(0, s.shape[1] - seg_len)
    s_trunc = s[:, start_sample:start_sample + seg_len]
    # pad_len = (s.size(1) - seg_len) // 2
    # s_trunc = torch.nn.functional.pad(s_trunc, (pad_len, pad_len), mode='reflect')
    filepath_out = os.path.join(audio_dir_out, filename)
    torchaudio.save(filepath_out, s_trunc, fs)