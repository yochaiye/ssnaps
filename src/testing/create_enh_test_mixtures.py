import os
import glob
import csv
import numpy as np
import torchaudio
import random

from tqdm import tqdm

# Create test files for speech separation+enhancement


def read_audio(path):
    audio, fs = torchaudio.load(path)
    if fs != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
        audio = resampler(audio)
    # assert fs == 16000
    if audio.size(0) > 1:
        audio = audio.mean(dim=0, keepdim=True)
    return audio


def is_audio_long_enough(path, min_seg_len):
    audio = read_audio(path)
    if audio.size(1) >= min_seg_len:
        return True
    return False


def draw_audio(audio_files, segment_len):
    while True:
        audio_file = random.choice(audio_files)
        audio = read_audio(audio_file)
        if audio.size(1) < segment_len:
            continue
        elif audio.size(1) == segment_len:
            start = 0
            end = segment_len
        else:
            start = random.randrange(audio.size(1) - segment_len)
            end = start + segment_len
        audio = audio[:, start:end]
        if audio.std() > 0:
            audio = audio / audio.std()
            return audio_file, audio, start, end
        

def speaker_id_extractor(path):
    return os.path.basename(os.path.dirname(os.path.dirname(path)))


def get_mouthcrop(mouthcrop_filename, audio_start, audio_len):
    video = np.load(mouthcrop_filename)["data"]
    v_start = int(audio_start / 640)
    v_end = v_start + int(audio_len / 640)
    if v_end > len(video):
        raise IndexError("Video not long enough")
    return video[v_start:v_end]


noise_dataset = "dcase"
segment_len = 64000
num_mixtures = 500
outdir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/enhancement"
outdir = os.path.join(outdir, f"vox2+{noise_dataset}")
if noise_dataset == "wham":
    seed = 0
elif noise_dataset == "dns":
    seed = 42
else:
    seed = 1234
random.seed(seed)

if noise_dataset == "wham":
    noise_dir = "/private/gannot-lab/gannot-lab2/datasets2/wham_noise/tt/"
    noise_filenames = glob.glob(os.path.join(noise_dir, "*.wav"))
elif noise_dataset == "dns":
    with open("src/data/split_files/dnsmos/test.txt", "r") as f:
        noise_filenames = f.read().splitlines()
elif noise_dataset == "dcase":
    noise_dir = "/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/audio/test"
    noise_filenames = glob.glob(os.path.join(noise_dir, "*.wav"))

speech_dir = "/private/gannot-lab/gannot-lab2/datasets2/VoxCeleb2/test/mouth_crops/"
mouthcrops_filenames = glob.glob(os.path.join(speech_dir, "*/*/*.npz"))
# speech_dir = "/private/gannot-lab/gannot-lab2/datasets2/LRS3/mouth_crops/test/"
# mouthcrops_filenames = glob.glob(os.path.join(speech_dir, "*/*.npz"))
speech_filenames = [f.replace("/mouth_crops/", "/audios/").replace(".npz", ".wav") for f in mouthcrops_filenames]


# lrs2_videos_dir = "/private/gannot-lab/gannot-lab2/datasets2/LRS2/"
# videos_list_file = os.path.join(lrs2_videos_dir, "mvlrs_v1", "test.txt")
# lrs2_mouthcrops_filenames = []
# with open(videos_list_file, "r") as f:
#     _video_ids = f.readlines()
# for _vid in _video_ids:
#     mouthroi_file = os.path.join(lrs2_videos_dir, "mouth_crops", "main", _vid.strip("\n")+".npz")
#     mouthroi_file = mouthroi_file.replace(" NF", "").replace(" MV", "")
#     if os.path.isfile(mouthroi_file):
#         lrs2_mouthcrops_filenames.append(mouthroi_file)
# lrs2_mouthcrops_filenames.sort()
# lrs2_speech_filenames = [f.replace("/mouth_crops/", "/audios/").replace(".npz", ".wav") for f in lrs2_mouthcrops_filenames]
# mouthcrops_filenames += lrs2_mouthcrops_filenames
# speech_filenames += lrs2_speech_filenames


mixtures = []
i = 0
with tqdm(total=num_mixtures) as pbar:
    while i < num_mixtures:
    # for i in tqdm(range(num_mixtures)):
        noise_file, noise, noise_start, noise_end = draw_audio(noise_filenames, segment_len)
        assert noise.size(1) >= segment_len

        speech_file, clean, speech_start, speech_end = draw_audio(speech_filenames, segment_len)
        assert clean.size(1) >= segment_len

        try:
            video_path = speech_file.replace("/audios/", "/mouth_crops/").replace(".wav", ".npz")
            video = get_mouthcrop(video_path, speech_start, segment_len)
            
        except:
            # if video is too short, get a different mixture
            continue

        snr = random.uniform(-5, 10)
        
        # snr is determined with respect to the louder speaker
        gain_noise = 10 ** (-snr / 20)
        mix = clean + gain_noise * noise

        mixtures.append({
                            "clean": speech_file,
                            "clean_start": speech_start,
                            "clean_end": speech_end,
                            "noise": noise_file,
                            "noise_start": noise_start,
                            "noise_end": noise_end,
                            "snr": snr,
                            "gain_noise": gain_noise
                        })

        max_val = max([mix.abs().max(), clean.abs().max(), noise.abs().max()])
        mix = mix / 1.1 / max_val
        clean = clean / 1.1 / max_val
        noise = noise / 1.1 / max_val

        mix_dir = os.path.join(outdir, "mixtures", f"mix_{i+1}")
        os.makedirs(mix_dir, exist_ok=True)

        torchaudio.save(os.path.join(mix_dir, "mix.wav"), mix, 16000)
        torchaudio.save(os.path.join(mix_dir, "clean.wav"), clean, 16000)
        torchaudio.save(os.path.join(mix_dir, "noise.wav"), noise, 16000)
        np.savez(os.path.join(mix_dir, "mouthcrop.npz"), data=video)

        i += 1
        pbar.update(1)

csv_file = os.path.join(outdir, f"mixtures.csv")
with open(csv_file, "w") as f:
    csv_writer = csv.DictWriter(f, fieldnames=list(mixtures[0].keys()))
    csv_writer.writeheader()
    csv_writer.writerows(mixtures)