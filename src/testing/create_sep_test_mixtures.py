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
    assert fs == 16000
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
    if "VoxCeleb2" in path:
        return os.path.basename(os.path.dirname(os.path.dirname(path)))
    elif "LRS3" in path:
        return os.path.basename(os.path.dirname(path))


def get_mouthcrop(mouthcrop_filename, audio_start, audio_len):
    video = np.load(mouthcrop_filename)["data"]
    v_start = int(audio_start / 640)
    v_end = v_start + int(audio_len / 640)
    if v_end > len(video):
        raise IndexError("Video not long enough")
    return video[v_start:v_end]


segment_len = 64000
num_mixtures = 200
# sir = 0
outdir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation"
outdir = os.path.join(outdir, "LRS3")
seed = 42
random.seed(seed)
# random.seed(sir+40)


speech_dir = "/private/gannot-lab/gannot-lab2/datasets2/LRS3/mouth_crops/test/"
mouthcrops_filenames = glob.glob(os.path.join(speech_dir, "*/*.npz"))
speech_filenames_pool = [f.replace("/mouth_crops/", "/audios/").replace(".npz", ".wav") for f in mouthcrops_filenames]
if "LRS3" in speech_filenames_pool:
    speech_filenames = []
    for f in speech_filenames_pool:
        if is_audio_long_enough(f, segment_len):
            speech_filenames.append(f)
else:
    speech_filenames = speech_filenames_pool

mixtures = []
i = 0
with tqdm(total=num_mixtures) as pbar:
    while i < num_mixtures:

        speech_file1, clean1, speech_start1, speech_end1 = draw_audio(speech_filenames, segment_len)
        assert clean1.size(1) >= segment_len
        id1 = speaker_id_extractor(speech_file1)
        while True:
            speech_file2, clean2, speech_start2, speech_end2 = draw_audio(speech_filenames, segment_len)
            id2 = speaker_id_extractor(speech_file2)
            if id1 != id2:
                assert clean2.size(1) >= segment_len
                break

        try:
            video1_path = speech_file1.replace("/audios/", "/mouth_crops/").replace(".wav", ".npz")
            video1 = get_mouthcrop(video1_path, speech_start1, segment_len)
            
            video2_path = speech_file2.replace("/audios/", "/mouth_crops/").replace(".wav", ".npz")
            video2 = get_mouthcrop(video2_path, speech_start2, segment_len)
        except:
            # if video is too short, get a different mixture
            continue

        # if sir == 0:
        #     snr = random.uniform(-3, 3)
        # else:
        #     snr = random.uniform(-3, 3)

        # gain_intrf = 10 ** (-sir / 20)
        
        # snr is determined with respect to the louder speaker
        # gain_noise = 10 ** (-snr / 20)
        # if sir > 0:
        #     gain_noise *= gain_intrf
        # mix = clean1 + gain_intrf * clean2 + gain_noise * noise
        clean1 = clean1 / 1.1 / clean1.abs().max()
        clean2 = clean2 / 1.1 / clean2.abs().max()
        mix = clean1 + clean2

        mixtures.append({
                            "clean1": speech_file1,
                            "clean1_start": speech_start1,
                            "clean1_end": speech_end1,
                            "clean2": speech_file2,
                            "clean2_start": speech_start2,
                            "clean2_end": speech_end2,
                        })

        max_val = max([mix.abs().max(), clean1.abs().max(), clean2.abs().max()])
        mix = mix / 1.1 / max_val
        clean1 = clean1 / 1.1 / max_val
        clean2 = clean2 / 1.1 / max_val

        mix_dir = os.path.join(outdir, f"mix_{i+1}")
        os.makedirs(mix_dir, exist_ok=True)

        torchaudio.save(os.path.join(mix_dir, "mix.wav"), mix, 16000)
        torchaudio.save(os.path.join(mix_dir, "clean1.wav"), clean1, 16000)
        torchaudio.save(os.path.join(mix_dir, "clean2.wav"), clean2, 16000)
        np.savez(os.path.join(mix_dir, "mouthcrop1.npz"), data=video1)
        np.savez(os.path.join(mix_dir, "mouthcrop2.npz"), data=video2)

        i += 1
        pbar.update(1)

csv_file = os.path.join(os.path.dirname(outdir), f"mixtures.csv")
with open(csv_file, "w") as f:
    csv_writer = csv.DictWriter(f, fieldnames=list(mixtures[0].keys()))
    csv_writer.writeheader()
    csv_writer.writerows(mixtures)