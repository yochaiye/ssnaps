import os
import random
import shutil
import numpy as np
import pandas as pd
import torchaudio
import librosa
import soundfile as sf

csv_file = '/home/dsi/yochai_yemini/PhD/Year6/DCASE2020_task1/task1a/10class/evaluation_setup/fold1_evaluate_correct_4s_resampled.csv'

indir = '/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/audio/test_4s'
outdir = '/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/audio/test_4s_subset'
os.makedirs(outdir, exist_ok=True)

df = pd.read_csv(csv_file, sep='\t')
for f in df['filename']:
    filename = f.split('/')[1]
    s, fs = sf.read(os.path.join(indir, filename))
    # s, fs = torchaudio.load(os.path.join(indir, filename))
    if fs != 16000:
        # s = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)(s)
        s = librosa.resample(s, orig_sr=fs, target_sr=16000)
        s = s / 1.1 / np.max(np.abs(s)) #.abs().max()
        sf.write(os.path.join(outdir, filename), s, 16000)
        # torchaudio.save(os.path.join(outdir, filename), s, 16000)
    else:
        shutil.copy(os.path.join(indir, f), os.path.join(outdir, f))