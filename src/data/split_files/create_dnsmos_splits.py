import os
import glob
from sklearn.model_selection import train_test_split
import soundfile as sf
from tqdm import tqdm

noise_files = glob.glob("/dsi/gannot-lab2/datasets2/dnsmos_noise/*.wav")
# for f in tqdm(noise_files):
#     s, fs = sf.read(f)
#     assert fs == 16000
train_files, val_test_files = train_test_split(noise_files, test_size=1100)
val_files, test_files = train_test_split(val_test_files, test_size=1000)

# save train
save_root_path = "/home/dsi/yochai_yemini/PhD/Year6/av_dps_separation/src/data/split_files/dnsmos"
with open(os.path.join(save_root_path, "train.txt"), "w") as f:
    f.writelines([name + "\n" for name in train_files])

with open(os.path.join(save_root_path, "val.txt"), "w") as f:
    f.writelines([name + "\n" for name in val_files])

with open(os.path.join(save_root_path, "test.txt"), "w") as f:
    f.writelines([name + "\n" for name in test_files])