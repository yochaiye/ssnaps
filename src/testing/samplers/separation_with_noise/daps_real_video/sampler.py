import os
import time
from matplotlib import pyplot as plt
import torchaudio
import tqdm
import torch
import numpy as np
import torch.nn as nn
from .cores.trajectory import Trajectory
from .cores.scheduler import get_diffusion_scheduler
from src.sde.edm import EDM
from ...unconditional import EulerHeunSampler
from .cores.mcmc import MCMCSampler


def estimate_noise_level(x):
    window = torch.hann_window(510, periodic=True).to(x.device)
    X = torch.stft(x, n_fft=510, hop_length=160, return_complex=True, window=window)
    X = X.abs()**2
    estimated_sigma = torch.sqrt(X[:, -40:].mean(dim=[1, 2]) / (window**2).sum())
    return estimated_sigma


class DAPS(nn.Module):
    """
    Decoupled Annealing Posterior Sampling (DAPS) implementation.

    Combines diffusion models and MCMC updates for posterior sampling from noisy measurements.
    """

    def __init__(self, annealing_scheduler_config, speech_diffusion_scheduler_config, noise_diffusion_scheduler_config, mcmc_sampler_config):
        """
        Initializes the DAPS sampler with the provided scheduler and sampler configurations.

        Args:
            annealing_scheduler_config (dict): Configuration for annealing scheduler.
            diffusion_scheduler_config (dict): Configuration for diffusion scheduler.
            mcmc_sampler_config (dict): Configuration for MCMC sampler.
        """
        super().__init__()
        annealing_scheduler_config, diffusion_scheduler_config = self._check(annealing_scheduler_config,
                                                                             speech_diffusion_scheduler_config)
        self.annealing_scheduler = get_diffusion_scheduler(**annealing_scheduler_config)
        self.speech_cfg = speech_diffusion_scheduler_config
        self.noise_cfg = noise_diffusion_scheduler_config
        self.mcmc_sampler = MCMCSampler(**mcmc_sampler_config)

    def sample(self, speech_model, noise_model, x_start, operator, measurement, vis_feat=None, cfg_weight=1, loss_domain="time", clean_sources=None, verbose=False, **kwargs):
        """
        Performs sampling using the DAPS method.

        Args:
            speech_model (nn.Module): Diffusion speech_model.
            x_start (torch.Tensor): Initial tensor/state.
            operator (nn.Module): Measurement operator.
            measurement (torch.Tensor): Observed measurement tensor.
            evaluator (Evaluator, optional): Evaluator for performance metrics.
            record (bool, optional): If True, records the sampling trajectory.
            verbose (bool, optional): Enables progress bar and logs.
            **kwargs:
                gt (torch.Tensor, optional): Ground truth data for evaluation.

        Returns:
            torch.Tensor: Final sampled tensor/state.
        """
        
        pbar = tqdm.trange(self.annealing_scheduler.num_steps - 1) if verbose else range(self.annealing_scheduler.num_steps - 1)
        xt = {'speech': x_start[:, :-1], 'noise': x_start[:, -1:]}
        num_speakers = xt['speech'].size(1)
        T = xt['speech'].size(-1)
        # prior_loss_agg = []
        prior_loss_agg = {k: [] for k in xt}
        fitting_loss_agg = []
        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]
            # print(f"sigma: {sigma}")
            # 1. reverse diffusion
            with torch.no_grad():
                # In reality the speech and noise constituents use the same SDE, but here we define two because
                # the speech and noise have different preconditioning (cskip etc) which are implemented in the SDE objects
                speech_sde = EDM(self.speech_cfg.diffusion.sde_hp)
                noise_sde = EDM(self.noise_cfg.diffusion.sde_hp)
                self.speech_cfg.diffusion.inference.sampling_params.sde_hp.sigma_max = sigma.item()
                self.noise_cfg.diffusion.inference.sampling_params.sde_hp.sigma_max = sigma.item()
                uncond_speech_sampler = EulerHeunSampler(speech_model, speech_sde, self.speech_cfg, verbose=False)
                uncond_noise_sampler = EulerHeunSampler(noise_model, noise_sde, self.noise_cfg, verbose=False)
                x0hat = {}
                for k in xt.keys():
                    xt[k] = xt[k].contiguous().view(-1, T)
                    # est_sigma = estimate_noise_level(xt[k])
                    # print(f"Current sigma: {sigma.item():.6f} ")
                    # if k == 'speech':
                    #     print(f"Estimated sigma for {k}1, {k}2: {est_sigma[0].item():.6f}, {est_sigma[1].item():.6f}")
                    # if k == 'noise':
                    #     print(f"Estimated sigma for {k}: {est_sigma.item():.6f}")
                    if k == 'speech':
                        if vis_feat.size(0) < xt[k].size(0):
                            # We assume that only the last speaker might not have visual features
                            speech_reshaped = xt[k].view(-1, num_speakers, T)
                            num_mixtures = speech_reshaped.size(0)
                            xt_v = speech_reshaped[:, :-1].reshape(-1, T)
                            xt_nv = speech_reshaped[:, -1:].view(-1, T)
                            x0hat_v = uncond_speech_sampler.predict_unconditional(vis_feat, xt_v.shape, xt_v.device, cfg_weight, xt_v)
                            x0hat_nv = uncond_speech_sampler.predict_unconditional(vis_feat[:num_mixtures], xt_nv.shape, xt_nv.device, -1, xt_nv)
                            x0hat[k] = torch.zeros_like(xt[k]).view(-1, num_speakers, T)
                            x0hat[k][:, :-1] = x0hat_v.view(-1, num_speakers - 1, T)
                            x0hat[k][:, -1] = x0hat_nv
                            x0hat[k] = x0hat[k].view(-1, T)
                        else:
                            x0hat[k] = uncond_speech_sampler.predict_unconditional(vis_feat, xt[k].shape, xt[k].device, cfg_weight, xt[k])
                        xt[k] = xt[k].view(-1, num_speakers, T)
                        x0hat[k] = x0hat[k].view(-1, num_speakers, T)
                    else:
                        x0hat[k] = uncond_noise_sampler.predict_unconditional(None, xt[k].shape, xt[k].device, None, xt[k])
                        xt[k] = xt[k].view(-1, 1, T)
                        x0hat[k] = x0hat[k].view(-1, 1, T)

            # xt = xt.view(-1, num_speakers, T)
            # x0hat = x0hat.view(-1, num_speakers, T)

            # 2. MCMC update
            if step == self.annealing_scheduler.num_steps - 2:
                specs = False
            else:
                specs = False
            x0y, prior_loss, fitting_loss = self.mcmc_sampler.sample(xt, speech_model, noise_model, x0hat, operator, measurement, sigma, step / self.annealing_scheduler.num_steps, loss_domain, clean_sources, verbose=specs)
            # for k in prior_loss.keys():
            #     prior_loss_agg[k].extend(prior_loss[k])
            # prior_loss_agg.extend(prior_loss)
            # fitting_loss_agg.extend(fitting_loss)
            # outdir_root = "debug_outputs_daps"
            # os.makedirs(outdir_root, exist_ok=True)
            # if not os.path.exists(os.path.join(outdir_root, f"mix.wav")):
            #     torchaudio.save(os.path.join(outdir_root, f"mix.wav"), measurement[0].cpu(), 16000)
            # outdir = os.path.join(outdir_root, f'sigma_{sigma.item():.5f}')
            # os.makedirs(outdir, exist_ok=True)
            # for k in x0hat.keys():
            #     for i in range(x0hat[k].size(1)):
            #         x0hat_save = x0hat[k][:, i:i+1] / 1.1 / x0hat[k][:, i:i+1].abs().max()
            #         X = speech_model.ema_model.stft(x0hat_save)
            #         X = torch.log(X.abs() + 1e-5).squeeze().cpu()
            #         plt.figure()
            #         plt.imshow(X, origin='lower')
            #         plt.savefig(os.path.join(outdir, f"{k}0hat_{i+1}.png"))
            #         x0hat_save = x0hat_save[0].cpu()
            #         torchaudio.save(os.path.join(outdir, f"{k}0hat_{i+1}.wav"), x0hat_save, 16000)
            #     plt.close('all')

            #     for i in range(x0hat[k].size(1)):
            #         x0y_save = x0y[k][:, i:i+1] / 1.1 / x0y[k][:, i:i+1].abs().max()
            #         X = speech_model.ema_model.stft(x0y_save)
            #         X = torch.log(X.abs() + 1e-5).squeeze().cpu()
            #         plt.figure()
            #         plt.imshow(X, origin='lower')
            #         plt.savefig(os.path.join(outdir, f"{k}0y_{i+1}.png"))
            #         x0y_save = x0y_save[0].cpu()
            #         torchaudio.save(os.path.join(outdir, f"{k}0y_{i+1}.wav"), x0y_save, 16000)
            #     plt.close('all')

            # 3. forward diffusion
            if step != self.annealing_scheduler.num_steps - 1:
                for k in xt.keys():
                    xt[k] = x0y[k] + torch.randn_like(x0y[k]) * self.annealing_scheduler.sigma_steps[step + 1]
            else:
                xt = x0y

        # plot_losses(prior_loss_agg, 'prior_loss')
        # plot_losses(prior_loss_agg['speech'][-101*50:], 'prior_loss')
        # plot_losses(fitting_loss_agg[-101*50:], 'fitting_loss')
        
        xt = torch.cat([xt['speech'], xt['noise']], dim=1)
        return xt

    def _record(self, xt, x0y, x0hat, sigma, x0hat_results, x0y_results):
        """Records the intermediate states during sampling."""

        self.trajectory.add_tensor(f'xt', xt)
        self.trajectory.add_tensor(f'x0y', x0y)
        self.trajectory.add_tensor(f'x0hat', x0hat)
        self.trajectory.add_value(f'sigma', sigma)
        for name in x0hat_results.keys():
            self.trajectory.add_value(f'x0hat_{name}', x0hat_results[name])
        for name in x0y_results.keys():
            self.trajectory.add_value(f'x0y_{name}', x0y_results[name])

    def _check(self, annealing_scheduler_config, diffusion_scheduler_config):
        """Checks and updates the configurations for the schedulers."""

        # sigma_max of diffusion scheduler change each step
        if 'sigma_max' in diffusion_scheduler_config:
            diffusion_scheduler_config.pop('sigma_max')

        return annealing_scheduler_config, diffusion_scheduler_config

    def get_start(self, shape, device):
        """
        Generates initial random state tensors from the Gaussian prior.

        Args:
            shape (tuple): shape of initial states to generate.
            device: cpu or cuda.

        Returns:
            torch.Tensor: Random initial tensor.
        """
        x_start = torch.randn(*shape, device=device) * self.annealing_scheduler.get_prior_sigma()
        return x_start
    

def plot_losses(seq, plot_name):
    import matplotlib.pyplot as plt

    N = len(seq)
    block = 101

    t = np.arange(N)

    # ---- 1. Plot each 301-sample block with a different colour ----
    num_blocks = N // block  # should be exactly 101 blocks (30300 / 301)

    plt.figure()
    for i in range(num_blocks):
        start = i * block
        end = start + block
        plt.plot(t[start:end], seq[start:end],
                color=plt.cm.tab20(i % 20),   # cycles 20 colours
                linewidth=1)
        # plt.savefig(plot_name)

    # # ---- 2. Overlay decimated samples: seq[0::301] ----
    # t_dec = t[0::block]
    # seq_dec = seq[0::block]

    # plt.plot(t_dec, seq_dec, 'k--', linewidth=2, label='Decimated sequence')  # black dashed line
    # plt.scatter(t_dec, seq_dec, color='black')

    # plt.legend()
    plt.xlabel("Sample index")
    plt.ylabel("Value")
    plt.tight_layout()
    plt.savefig(plot_name)
