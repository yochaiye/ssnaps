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
sir = 0
outdir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/3spk"
outdir = os.path.join(outdir, f"vox2+{noise_dataset}")
seed = sir
if noise_dataset == "wham":
    seed += 1
elif noise_dataset == "dns":
    seed = 42
else:
    seed = 1234
random.seed(seed)
# random.seed(sir+40)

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
speech_filenames = [f.replace("/mouth_crops/", "/audios/").replace(".npz", ".wav") for f in mouthcrops_filenames]


mixtures = []
i = 0
with tqdm(total=num_mixtures) as pbar:
    while i < num_mixtures:
    # for i in tqdm(range(num_mixtures)):
        noise_file, noise, noise_start, noise_end = draw_audio(noise_filenames, segment_len)
        assert noise.size(1) >= segment_len

        speech_file1, clean1, speech_start1, speech_end1 = draw_audio(speech_filenames, segment_len)
        assert clean1.size(1) >= segment_len
        id1 = speaker_id_extractor(speech_file1)
        while True:
            speech_file2, clean2, speech_start2, speech_end2 = draw_audio(speech_filenames, segment_len)
            id2 = speaker_id_extractor(speech_file2)
            if id1 != id2:
                assert clean2.size(1) >= segment_len
                break

        while True:
            speech_file3, clean3, speech_start3, speech_end3 = draw_audio(speech_filenames, segment_len)
            id3 = speaker_id_extractor(speech_file3)
            if id3 != id1 and id3 != id2:
                assert clean3.size(1) >= segment_len
                break

        try:
            video1_path = speech_file1.replace("/audios/", "/mouth_crops/").replace(".wav", ".npz")
            video1 = get_mouthcrop(video1_path, speech_start1, segment_len)
            
            video2_path = speech_file2.replace("/audios/", "/mouth_crops/").replace(".wav", ".npz")
            video2 = get_mouthcrop(video2_path, speech_start2, segment_len)

            video3_path = speech_file3.replace("/audios/", "/mouth_crops/").replace(".wav", ".npz")
            video3 = get_mouthcrop(video3_path, speech_start3, segment_len)
        except:
            # if video is too short, get a different mixture
            continue

        snr = random.uniform(-3, 3)
        
        # snr is determined with respect to the louder speaker
        gain_noise = 10 ** (-snr / 20)
        mix = clean1 + clean2 + clean3 + gain_noise * noise

        mixtures.append({
                            "clean1": speech_file1,
                            "clean1_start": speech_start1,
                            "clean1_end": speech_end1,
                            "clean2": speech_file2,
                            "clean2_start": speech_start2,
                            "clean2_end": speech_end2,
                            "clean3": speech_file3,
                            "clean3_start": speech_start3,
                            "clean3_end": speech_end3,
                            "noise": noise_file,
                            "noise_start": noise_start,
                            "noise_end": noise_end,
                            "snr": snr,
                            "gain_noise": gain_noise
                        })

        signals = [mix, clean1, clean2, clean3, noise]
        max_val = max([s.abs().max() for s in signals])
        mix = mix / 1.1 / max_val
        clean1 = clean1 / 1.1 / max_val
        clean2 = clean2 / 1.1 / max_val
        clean3 = clean3 / 1.1 / max_val
        noise = noise / 1.1 / max_val

        mix_dir = os.path.join(outdir, "mixtures", f"mix_{i+1}")
        os.makedirs(mix_dir, exist_ok=True)

        torchaudio.save(os.path.join(mix_dir, "mix.wav"), mix, 16000)
        torchaudio.save(os.path.join(mix_dir, "clean1.wav"), clean1, 16000)
        torchaudio.save(os.path.join(mix_dir, "clean2.wav"), clean2, 16000)
        torchaudio.save(os.path.join(mix_dir, "clean3.wav"), clean3, 16000)
        torchaudio.save(os.path.join(mix_dir, "noise.wav"), noise, 16000)
        np.savez(os.path.join(mix_dir, "mouthcrop1.npz"), data=video1)
        np.savez(os.path.join(mix_dir, "mouthcrop2.npz"), data=video2)
        np.savez(os.path.join(mix_dir, "mouthcrop3.npz"), data=video3)

        i += 1
        pbar.update(1)

csv_file = os.path.join(outdir, f"mixtures.csv")
with open(csv_file, "w") as f:
    csv_writer = csv.DictWriter(f, fieldnames=list(mixtures[0].keys()))
    csv_writer.writeheader()
    csv_writer.writerows(mixtures)