import os
import random
import torchaudio

root_dir = "/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/"
audio_dir_in = os.path.join(root_dir, "audio", "test_trunc_4s")
audio_dir_out = os.path.join(root_dir, "audio", "test_4s_subset")
os.makedirs(audio_dir_out, exist_ok=True)


class_filenames = {}
for filename in os.listdir(audio_dir_in):
    assert filename.endswith('.wav')
    class_name = filename.split('-')[0]
    if class_name not in class_filenames:
        class_filenames[class_name] = []
    class_filenames[class_name].append(filename)

for class_name, filenames in class_filenames.items():
    subset = random.sample(filenames, k=50)
    print(f"Class {class_name}: selected {len(subset)} files.")
    for f in subset:
        filepath_in = os.path.join(audio_dir_in, f)
        s, fs = torchaudio.load(filepath_in)
        resample = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
        s = resample(s)
        filepath_out = os.path.join(audio_dir_out, f)
        torchaudio.save(filepath_out, s, 16000)
