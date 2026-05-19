import os
import time
from matplotlib import pyplot as plt
import torchaudio
import tqdm
import torch
import numpy as np
import torch.nn as nn
from .cores.trajectory import Trajectory
from .cores.scheduler import get_diffusion_scheduler, DiffusionPFODE
from src.sde.edm import EDM
from ...unconditional import EulerHeunSampler
from .cores.mcmc import MCMCSampler


class DAPS(nn.Module):
    """
    Decoupled Annealing Posterior Sampling (DAPS) implementation.

    Combines diffusion models and MCMC updates for posterior sampling from noisy measurements.
    """

    def __init__(self, annealing_scheduler_config, diffusion_scheduler_config, mcmc_sampler_config):
        """
        Initializes the DAPS sampler with the provided scheduler and sampler configurations.

        Args:
            annealing_scheduler_config (dict): Configuration for annealing scheduler.
            diffusion_scheduler_config (dict): Configuration for diffusion scheduler.
            mcmc_sampler_config (dict): Configuration for MCMC sampler.
        """
        super().__init__()
        annealing_scheduler_config, diffusion_scheduler_config = self._check(annealing_scheduler_config,
                                                                             diffusion_scheduler_config)
        self.annealing_scheduler = get_diffusion_scheduler(**annealing_scheduler_config)
        self.cfg = diffusion_scheduler_config
        self.mcmc_sampler = MCMCSampler(**mcmc_sampler_config)

    def sample(self, model, x_start, operator, measurement, vis_feat=None, cfg_weight=1, loss_domain="time", evaluator=None, record=False, verbose=False, **kwargs):
        """
        Performs sampling using the DAPS method.

        Args:
            model (nn.Module): Diffusion model.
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
        if record:
            self.trajectory = Trajectory()
        pbar = tqdm.trange(self.annealing_scheduler.num_steps - 1) if verbose else range(self.annealing_scheduler.num_steps - 1)
        xt = x_start
        num_speakers = xt.size(1)
        T = xt.size(-1)
        for step in pbar:
            sigma = self.annealing_scheduler.sigma_steps[step]
            # print(f"sigma: {sigma}")
            # 1. reverse diffusion
            with torch.no_grad():
                # self.diffusion_scheduler_config
                sde = EDM(self.cfg.diffusion.sde_hp)
                self.cfg.diffusion.inference.sampling_params.sde_hp.sigma_max = sigma.item()
                uncond_sampler = EulerHeunSampler(model, sde, self.cfg, verbose=False)
                xt = xt.view(-1, T)
                x0hat = uncond_sampler.predict_unconditional(vis_feat, xt.shape, xt.device, cfg_weight, xt)

            # outdir = "./debug_outputs_daps/step_" + str(step)
            # os.makedirs(outdir, exist_ok=True)
            # for i in range(x0hat.size(0)):
            #     x0hat_save = x0hat[i:i+1] / 1.1 / x0hat[i:i+1].abs().max()
            #     X = model.ema_model.stft(x0hat_save.unsqueeze(0))
            #     X = torch.log(X.abs() + 1e-5).squeeze().cpu()
            #     plt.figure()
            #     plt.imshow(X, origin='lower')
            #     plt.savefig(os.path.join(outdir, f"x0hat_{i+1}.png"))
            #     x0hat_save = x0hat_save.cpu()
            #     torchaudio.save(os.path.join(outdir, f"x0hat_{i+1}.wav"), x0hat_save, 16000)
            xt = xt.view(-1, num_speakers, T)
            x0hat = x0hat.view(-1, num_speakers, T)

            # 2. MCMC update
            x0y = self.mcmc_sampler.sample(xt, model, x0hat, operator, measurement, sigma, step / self.annealing_scheduler.num_steps, loss_domain)
            x0y = x0y.view(-1, 1, T)
            # for i in range(x0hat.size(0)):
            #     x0y_save = x0y[i:i+1] / 1.1 / x0y[i:i+1].abs().max()
            #     X = model.ema_model.stft(x0y_save)
            #     X = torch.log(X.abs() + 1e-5).squeeze().cpu()
            #     plt.figure()
            #     plt.imshow(X, origin='lower')
            #     plt.savefig(os.path.join(outdir, f"x0y_{i+1}.png"))
            #     x0y_save = x0y_save.cpu()
            #     torchaudio.save(os.path.join(outdir, f"x0y_{i+1}.wav"), x0y_save, 16000)
            # plt.close('all')

            # 3. forward diffusion
            if step != self.annealing_scheduler.num_steps - 1:
                xt = x0y + torch.randn_like(x0y) * self.annealing_scheduler.sigma_steps[step + 1]
            else:
                xt = x0y

            # 4. evaluation
            x0hat_results = x0y_results = {}
            if evaluator and 'gt' in kwargs:
                with torch.no_grad():
                    gt = kwargs['gt']
                    x0hat_results = evaluator(gt, measurement, x0hat)
                    x0y_results = evaluator(gt, measurement, x0y)

                # record
                if verbose:
                    main_eval_fn_name = evaluator.main_eval_fn_name
                    pbar.set_postfix({
                        'x0hat' + '_' + main_eval_fn_name: f"{x0hat_results[main_eval_fn_name].item():.2f}",
                        'x0y' + '_' + main_eval_fn_name: f"{x0y_results[main_eval_fn_name].item():.2f}",
                    })
            if record:
                self._record(xt, x0y, x0hat, sigma, x0hat_results, x0y_results)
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