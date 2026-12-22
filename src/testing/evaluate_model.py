import numpy as np
import torchaudio
import warnings
warnings.filterwarnings("ignore")

from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio, permutation_invariant_training, pit_permutate
from pesq import pesq
from pystoi import stoi


def evaluate(clean, est, mixture):
    num_speakers = clean.shape[1]
    sisdr_est, perm = permutation_invariant_training(est, clean, scale_invariant_signal_distortion_ratio)
    sisdr_est = sisdr_est.item()
    est = pit_permutate(est, perm)
    sisdr_mix = scale_invariant_signal_distortion_ratio(mixture.repeat(1, num_speakers, 1), clean)
    sisdr_mix = sisdr_mix.mean().item()

    resample = torchaudio.transforms.Resample(16000, 8000)
    est = est.squeeze(0).numpy()
    clean = clean.squeeze(0).numpy()
    mixture = mixture.squeeze().numpy()
    pesq_mix = np.mean([pesq(16000, s, mixture) for s in clean])
    pesq_est = np.mean([pesq(16000, clean[i], est[i]) for i in range(num_speakers)])
    estoi_mix = np.mean([stoi(s, mixture, 16000, extended=True) for s in clean])
    estoi_est = np.mean([stoi(clean[i], est[i], 16000, extended=True) for i in range(num_speakers)])

    return {"sisdr_est": sisdr_est,
            "sisdr_mix": sisdr_mix,
            "pesq_est": pesq_est,
            "pesq_mix": pesq_mix,
            "estoi_est": estoi_est,
            "estoi_mix": estoi_mix,}


def separate_and_evaluate(sampler, operator, speech_ema_model, noise_ema_model, vis_feat, mixture, num_speakers, cfg_weight, clean):
# def separate_and_evaluate(sampler, vis_feat, mixture, num_speakers, zeta, cfg_weight, clean):
    # vid_feat, mixture, num_speakers, zeta, cfg_weight, self.device, None
    device = vis_feat.device
    # est = sampler.separate(vis_feat, mixture, num_speakers, zeta, cfg_weight, device, None)
    shape = (1, num_speakers+1, mixture.size(-1))
    init_sources = sampler.get_start(shape, device)
    # loss_domain = "time"
    est = sampler.sample(speech_ema_model, noise_ema_model, init_sources, operator, mixture, vis_feat, cfg_weight, 'freq', verbose=False)
    est = est[:, :num_speakers].cpu()
    mixture = mixture / 1.1 / mixture.abs().max()
    est = est / 1.1 / est.abs().max(dim=-1, keepdim=True).values

    mixture = mixture.cpu()
    # est = est.cpu().unsqueeze(0)
    clean = clean.permute(1, 0, 2).cpu()

    # Deal with a mixture with noise
    if est.size(1) > num_speakers:
        est = est[:, :num_speakers]
        clean = clean[:, :num_speakers]

    metrics = evaluate(clean, est, mixture)

    return est, metrics