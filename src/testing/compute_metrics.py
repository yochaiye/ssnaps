import os
import csv
import numpy as np
import torchaudio
import warnings

from tqdm import tqdm
warnings.filterwarnings("ignore")

from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio
from pesq import pesq
from pystoi import stoi
import re

def atoi(text):
    return int(text) if text.isdigit() else text

def natural_keys(text):
    '''
    alist.sort(key=natural_keys) sorts in human order
    http://nedbatchelder.com/blog/200712/human_sorting.html
    (See Toothy's implementation in the comments)
    '''
    return [atoi(c) for c in re.split(r'(\d+)', text)]


def load_audio(file_path):
    s, fs = torchaudio.load(file_path)
    assert fs == 16000
    if s.size(0) > 1:
        s = s.mean(dim=0, keepdim=True)
    return s


def evaluate(clean, est, mixture):
    sisdr_est = scale_invariant_signal_distortion_ratio(est, clean)
    sisdr_est = sisdr_est.item()
    sisdr_mix = scale_invariant_signal_distortion_ratio(mixture, clean)
    sisdr_mix = sisdr_mix.mean().item()

    resample = torchaudio.transforms.Resample(16000, 8000)
    est_8k = resample(est).squeeze(0).numpy()
    clean_8k = resample(clean).squeeze(0).numpy()
    mixture_8k = resample(mixture).squeeze().numpy()
    pesq_mix = pesq(8000, clean_8k, mixture_8k, "nb")
    pesq_est = pesq(8000, clean_8k, est_8k, "nb")
    estoi_mix = stoi(clean_8k, mixture_8k, 8000, extended=True)
    estoi_est = stoi(clean_8k, est_8k, 8000, extended=True)
    stoi_mix = stoi(clean_8k, mixture_8k, 8000)
    stoi_est = stoi(clean_8k, est_8k, 8000)

    return {"sisdr_est": sisdr_est,
            "sisdr_mix": sisdr_mix,
            "pesq_est": pesq_est,
            "pesq_mix": pesq_mix,
            "stoi_est": stoi_est,
            "stoi_mix": stoi_mix,
            "estoi_est": estoi_est,
            "estoi_mix": estoi_mix,}


baseline = "visual_voice"
base_dir = "/dsi/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation_enhancement_audioset/"
mix_dir = os.path.join(base_dir, 'mixtures')
clean_dir = os.path.join(base_dir, 'clean')
est_dir = os.path.join(base_dir, 'baselines', baseline)
mixtures = sorted(os.listdir(mix_dir), key=natural_keys)
results_file = os.path.join(base_dir, 'results', baseline+'.csv')
os.makedirs(os.path.dirname(results_file), exist_ok=True)
avg_metrics = {"file": "average"}

with open(results_file, 'w') as f:
    writer = csv.DictWriter(f, fieldnames=['file', 'sisdr_est', 'sisdr_mix', 'pesq_est', 'pesq_mix', 'stoi_est', 'stoi_mix', 'estoi_est', 'estoi_mix'])
    writer.writeheader()

    for i, m in enumerate(tqdm(mixtures)):
        mixture = load_audio(os.path.join(mix_dir, m))
        clean = load_audio(os.path.join(clean_dir, m))
        est = load_audio(os.path.join(est_dir, m))
        metrics = evaluate(clean, est, mixture)
        metrics['file'] = m
        writer.writerow(metrics)
        for k, v in metrics.items():
            if k not in avg_metrics:
                avg_metrics[k] = 0
            if k != 'file':
                avg_metrics[k] += v
        f.flush()
    for k in avg_metrics.keys():
        if k != 'file':
            avg_metrics[k] /= (i+1)
    writer.writerow(avg_metrics)