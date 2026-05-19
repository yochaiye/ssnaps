import os
import shutil
from tqdm import tqdm

root_dir = "/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/"
audio_dir = os.path.join(root_dir, "audio")
test_dir = os.path.join(audio_dir, "test")
os.makedirs(test_dir, exist_ok=True)

test_csv = os.path.join(root_dir, "evaluation_setup", "fold1_test.csv")
with open(test_csv, 'r') as f:
    files = f.read().splitlines()[1:]

for f in tqdm(files):
    if os.path.exists(os.path.join(root_dir, f)):
        shutil.move(os.path.join(root_dir, f), os.path.join(test_dir, f.split('/')[-1]))

train_dir = os.path.join(audio_dir, "train")
os.makedirs(train_dir, exist_ok=True)
files = os.listdir(audio_dir)
for f in tqdm(files):
    if f.endswith('.wav'):
        shutil.move(os.path.join(audio_dir, f), os.path.join(train_dir, f))