import tqdm
import torch
import numpy as np
import torch.nn as nn
from .trajectory import Trajectory


class MCMCSampler(nn.Module):
    """
    Monte Carlo sampler class for diffusion processes.

    Supports Langevin dynamics, Hamiltonian Monte Carlo (HMC) and Metropolis-Hastings (MH) methods.

    Attributes:
        num_steps (int): Number of sampling steps.
        lr (float): Initial learning rate.
        tau (float): Standard deviation for data-fitting term.
        lr_min_ratio (float): Minimum learning rate ratio.
        prior_solver (str): Method to compute prior score ('gaussian', 'exact', 'score-t', 'score-min').
        prior_sigma_min (float): Minimum sigma for prior computation.
        mc_algo (str): Monte Carlo algorithm ('langevin', 'mh', or 'hmc').
        momentum (float): Momentum coefficient for HMC.
    """

    def __init__(self, num_steps, lr, tau=0.01, lr_min_ratio=0.01, prior_solver='gaussian', prior_sigma_min=1e-2,
                 mc_algo='langevin', momentum=0.9, cross_corr_coeff=0):
        super().__init__()
        self.num_steps = num_steps
        self.lr = lr
        self.tau = tau
        self.lr_min_ratio = lr_min_ratio
        self.prior_solver = prior_solver
        self.prior_sigma_min = prior_sigma_min
        self.mc_algo = mc_algo
        self.momentum = momentum
        self.cross_corr_coeff = cross_corr_coeff

    def orthogonalize_gradients(self, grads_dict, model, threshold=0.2):
        T = grads_dict['speech'].size(-1)
        gs_spec = model.stft(grads_dict['speech'])
        gn_spec = model.stft(grads_dict['noise'])
        eps = 1e-8
        dot_product = torch.sum(gs_spec * torch.conj(gn_spec), dim=-1)
        norm_s = torch.sum(gs_spec.abs()**2, dim=-1) + 1e-8
        norm_n = torch.sum(gn_spec.abs()**2, dim=-1) + 1e-8
        # cosine_sim = torch.sum(gs * gn, dim=-1) / (norm_s * norm_n + eps)
        # If the gradients are pointing in similar directions (leakage risk)
        threshold = 0.2
        for k in grads_dict.keys():
        # if cosine_sim.max() > threshold:
            if k == 'speech':
                # Calculate projection of grad_speech onto grad_noise
                # Formula: (gs·gn / ||gn||^2) * gn
                projection = (dot_product / norm_n).unsqueeze(-1) * gn_spec.repeat(1, gs_spec.size(1), 1, 1)
                # projection[:, (cosine_sim < threshold).squeeze()] = 0 
                
                # Orthogonalized speech gradient: Subtract the component that is noise-like
                grads_dict['speech'] = model.istft(gs_spec - 0.*projection, T)
            elif k == 'noise':
                projection = (dot_product / norm_s).unsqueeze(-1) * gs_spec
                # projection[:, (cosine_sim < threshold).squeeze()] = 0 
                projection = projection.mean(dim=1, keepdim=True)
                
                # Orthogonalized speech gradient: Subtract the component that is noise-like
                # projection[:,0] = 0.5*projection[:,0]
                # projection[:,1] = 0.8*projection[:,1]
                grads_dict['noise'] = model.istft(gn_spec - 1*projection, T)
        return grads_dict

    def score_fn(self, it, x, x0hat, model, xt, operator, measurement, sigma, loss_domain="time"):
        """
        Computes the conditional score function \nabla_x \log p(x_0 = x | x_t, y).

        Returns:
            Tuple containing:
                - Current score estimate.
                - Data-fitting loss.
        """

        if loss_domain == "time":
            data_fitting_grad, data_fitting_loss = operator.gradient(x, measurement, return_loss=True)
        elif loss_domain == "freq":
            if sigma < 0.25:
                cross_corr_coeff = 1
            else:
                cross_corr_coeff = 0
            data_fitting_grad, data_fitting_loss = operator.gradient(x, measurement, model.ema_model.stft, cross_corr_coeff, return_loss=True)
        
        # data_fitting_grad = decouple_gradient_dict(data_fitting_grad, sigma, model.ema_model)
            # data_fitting_grad = self.orthogonalize_gradients(data_fitting_grad, model.ema_model, threshold=0.2)
            # gs = data_fitting_grad['speech']
            # gn = data_fitting_grad['noise']
            # eps = 1e-8
            # norm_s = torch.norm(gs, dim=-1)
            # norm_n = torch.norm(gn, dim=-1)
            # cosine_sim = torch.sum(gs * gn, dim=-1) / (norm_s * norm_n + eps)
            # # If the gradients are pointing in similar directions (leakage risk)
            # threshold = 0.2
            # for k in data_fitting_grad.keys():
            #     if cosine_sim.max() > threshold:
            #         if k == 'speech':
            #             # Calculate projection of grad_speech onto grad_noise
            #             # Formula: (gs·gn / ||gn||^2) * gn
            #             projection = (torch.sum(gs * gn, dim=-1, keepdim=True) / (norm_n**2 + eps)) * gn.repeat(1, gs.size(1), 1)
            #             projection[:, (cosine_sim < threshold).squeeze()] = 0 
                        
            #             # Orthogonalized speech gradient: Subtract the component that is noise-like
            #             # weight = min(1, )
            #             data_fitting_grad['speech'] = gs - 0.6*projection
            #         elif k == 'noise':
            #             projection = (torch.sum(gs * gn, dim=-1, keepdim=True) / (norm_s.unsqueeze(-1)**2 + eps)) * gs
            #             projection[:, (cosine_sim < threshold).squeeze()] = 0 
            #             projection = projection.sum(dim=1, keepdim=True)
                        
            #             # Orthogonalized speech gradient: Subtract the component that is noise-like
            #             data_fitting_grad['noise'] = gn - 0.3*projection
        prior_grad = {}
        prior_grad['speech'] = self.get_prior_grad(x['speech'], x0hat['speech'], model, loss_domain)
        prior_grad['noise'] = self.get_prior_grad(x['noise'], x0hat['noise'], model, loss_domain)

        posterior = {}
        for k in x.keys():                    
            data_term = -data_fitting_grad[k] / self.tau ** 2
            # prior_grad = self.get_prior_grad(x[k], x0hat[k], model, loss_domain)

            prior_term = -prior_grad[k] / sigma ** 2
            posterior[k] = prior_term + data_term
        return posterior, data_fitting_loss
        # xt_term = (xt - x) / sigma ** 2
        # prior_term = self.get_prior_score(x, x0hat, xt, model, sigma)
        # return data_term + xt_term + prior_term, data_fitting_loss

    def get_prior_grad(self, x, x0hat, model, loss_domain):
        # if loss_domain == "time":
        prior_grad = x - x0hat
        # else:
        #     x_tmp = x.clone().detach().requires_grad_(True)
        #     prior_loss = self.compute_rec_loss(x0hat, x_tmp, model).sum()
        #     prior_grad = torch.autograd.grad(prior_loss, x_tmp)[0]
        return prior_grad

    def get_prior_score(self, x, x0hat, xt, model, sigma):
        if self.prior_solver == 'score-min' or self.prior_solver == 'score-t' or self.prior_solver == 'gaussian':
            prior_score = self.prior_score
        elif self.prior_solver == 'exact':
            prior_score = model.score(x, torch.tensor(self.prior_sigma_min).to(x.device)).detach()
        else:
            raise NotImplementedError
        return prior_score

    def prepare_prior_score(self, x0hat, xt, model, sigma):
        """
        Precomputes the prior score based on the specified solver method.
        """
        if self.prior_solver == 'score-min':
            self.prior_score = model.score(x0hat, self.prior_sigma_min).detach()

        elif self.prior_solver == 'score-t':
            self.prior_score = model.score(xt, sigma).detach()

        elif self.prior_solver == 'gaussian':
            self.prior_score = {}
            for k in x0hat.keys():
                self.prior_score = (x0hat[k] - xt[k]).detach() / sigma ** 2

        elif self.prior_solver == 'exact':
            pass

        else:
            raise NotImplementedError

    def mc_prepare(self, x0hat, xt, model, operator, measurement, sigma):
        """Prepares the sampler state before starting Monte Carlo sampling."""
        if self.mc_algo == 'hmc':
            self.velocity = {k: torch.randn_like(x0hat[k]) for k in x0hat.keys()}

    def mc_update(self, x, cur_score, lr, epsilon):
        """ Performs a single Monte Carlo update step (Langevin or HMC)."""
        x_new = {}
        for k in x.keys():
            if self.mc_algo == 'langevin':
                x_new[k] = x[k] + lr * cur_score[k] + np.sqrt(2 * lr) * epsilon[k]
            elif self.mc_algo == 'hmc':  # (damping) hamiltonian monte carlo
                step_size = np.sqrt(lr)
                self.velocity[k] = self.momentum * self.velocity[k] + step_size * cur_score[k] + np.sqrt(2 * (1 - self.momentum)) * epsilon[k]
                x_new[k] = x[k] + self.velocity[k] * step_size
            else:
                raise NotImplementedError
        return x_new

    def sample_mh(self, xt, model, x0hat, operator, measurement, sigma, ratio, record=False, verbose=False):
        if record:
            self.trajectory = Trajectory()
        
        lr = self.get_lr(ratio)
        x = x0hat.clone().detach()
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        for _ in pbar:
            # Gaussain proposal
            x_new = x + torch.randn_like(x) * np.sqrt(lr)
            # compute acceptance ratio
            loss_new = operator.loss(x_new, measurement)
            loss_old = operator.loss(x, measurement)
            log_data_ratio = (loss_old - loss_new) / (2 * self.tau ** 2)
            # compute prior p(x_0 | x_t)
            prior_loss_new = (x_new - x0hat).pow(2).flatten(1).sum(-1) 
            prior_loss_old = (x - x0hat).pow(2).flatten(1).sum(-1)
            log_prior_ratio = (prior_loss_old - prior_loss_new) / (2 * sigma ** 2)
            # compute acceptance probability
            log_accept_prob= log_data_ratio + log_prior_ratio
            accept = torch.rand_like(log_accept_prob).log() < log_accept_prob
            accept = accept.view(-1, *[1] * len(x.shape[1:]))
            # update: accept new sample
            x = torch.where(accept, x_new, x)
        return x.detach()

    def compute_rec_loss(self, y, den_rec, model, loss_domain="freq", compression_factor=0.667):
        if loss_domain == "time":
            if len(y.shape) == 3:
                dim = (1,2)
            elif len(y.shape) == 2:
                dim = 1
            loss = torch.linalg.norm(y-den_rec, dim=dim, ord=2)
        elif loss_domain == "freq":
            y_spec = model.ema_model.stft(y)
            x_spec = model.ema_model.stft(den_rec)
            assert compression_factor is not None and compression_factor > 0. and compression_factor <= 1., f"Compression factor weird: {compression_factor}"
            y_spec_comp =  (y_spec.abs()+1e-8)**compression_factor * torch.exp(1j*y_spec.angle())
            x_spec_comp= (x_spec.abs()+1e-8)**compression_factor * torch.exp(1j*x_spec.angle())
            loss_sum = torch.sum((y_spec_comp - x_spec_comp).abs()**2, dim=-2)  # sum on freq axis
            loss = torch.mean(loss_sum, dim=-1) # average over time axis
        else:
            raise ValueError("Unimplemented reconstruction loss function")
        return loss

    def sample(self, xt, speech_model, noise_model, x0hat, operator, measurement, sigma, ratio, loss_domain, clean_sources=None, record=False, verbose=False):
        """
        Main method for performing MCMC sampling.

        Args:
            xt (torch.Tensor): Current noisy latent tensor.
            model (nn.Module): Diffusion model providing the score function.
            x0hat (torch.Tensor): Initial estimate of x0 from PF-ODE.
            operator (Operator): Measurement operator.
            measurement (torch.Tensor): Measurement data.
            sigma (float): Noise scale at current timestep.
            ratio (float): Ratio to adjust learning rate scheduling.
            record (bool): Whether to record trajectory.
            verbose (bool): Verbosity flag.

        Returns:
            torch.Tensor: Sampled latent tensor.
        """
        if self.mc_algo == 'mh':
            return self.sample_mh(xt, model, x0hat, operator, measurement, sigma, ratio, record, verbose)
        if record:
            self.trajectory = Trajectory()
        lr = self.get_lr(ratio)
        self.mc_prepare(x0hat, xt, speech_model, operator, measurement, sigma)
        self.prepare_prior_score(x0hat, xt, speech_model, sigma)

        x = {k: x0hat[k].clone().detach() for k in x0hat.keys()}
        pbar = tqdm.trange(self.num_steps) if verbose else range(self.num_steps)
        from torchmetrics.functional.audio import scale_invariant_signal_distortion_ratio
        prior_loss_agg = 0
        fitting_loss_agg = 0
        # prior_loss_agg = {k: [((x[k]-clean_sources[k])**2).sum().item()] for k in x.keys()}
        # prior_loss_agg = [scale_invariant_signal_distortion_ratio(x['speech'], clean_sources['speech']).mean().item()]
        # fitting_loss_agg = [((measurement - x['speech'] - x['noise'])**2).sum().item()]

        for j, _ in enumerate(pbar):
            if verbose:
                import os
                import torchaudio
                outdir = os.path.join("mcmc_debug_outputs",f'step_{j+1:03d}')
                os.makedirs(outdir, exist_ok=True)
                import matplotlib.pyplot as plt
                prior_error_speech = x['speech'] - x0hat['speech']
                prior_error_noise = x['noise'] - x0hat['noise']
                fitting_error = measurement - x['speech'].sum(dim=1, keepdim=True) - x['noise']
                for i in range(x['speech'].size(1)):
                    x_save = x['speech'][:, i:i+1] / 1.1 / x['speech'][:, i:i+1].abs().max()
                    X = speech_model.ema_model.stft(x_save)
                    X = torch.log(X.abs() + 1e-5).squeeze().cpu()
                    plt.figure()
                    plt.imshow(X, origin='lower')
                    plt.colorbar()
                    plt.savefig(os.path.join(outdir, f"x_{i+1}.png"))
                    x_save = x_save[0].cpu()
                    torchaudio.save(os.path.join(outdir, f"x_{i+1}.wav"), x_save, 16000)

                    X = speech_model.ema_model.stft(prior_error_speech[:, i:i+1])
                    X = torch.log(X.abs() + 1e-5).squeeze().cpu()
                    plt.figure()
                    plt.imshow(X, origin='lower')
                    plt.colorbar()
                    plt.savefig(os.path.join(outdir, f"prior_error_speech{i+1}.png"))

                X = speech_model.ema_model.stft(fitting_error)
                X = torch.log(X.abs() + 1e-5).squeeze().cpu()
                plt.figure()
                plt.imshow(X, origin='lower')
                plt.colorbar()
                plt.savefig(os.path.join(outdir, f"fitting_error.png"))

                X = speech_model.ema_model.stft(prior_error_noise)
                X = torch.log(X.abs() + 1e-5).squeeze().cpu()
                plt.figure()
                plt.imshow(X, origin='lower')
                plt.colorbar()
                plt.savefig(os.path.join(outdir, f"prior_error_noise.png"))
                plt.close('all')

            cur_score, fitting_loss = self.score_fn(j, x, x0hat, speech_model, xt, operator, measurement, sigma, loss_domain)
            epsilon = {k: torch.randn_like(x[k]) for k in x.keys()}

            x = self.mc_update(x, cur_score, lr, epsilon)
            # for k in x.keys():
            #     prior_loss_agg[k].append(((x[k]-clean_sources[k])**2).sum().item())
            # prior_loss_agg.append(scale_invariant_signal_distortion_ratio(x['speech'], clean_sources['speech']).mean().item())
            # fitting_loss_agg.append(((measurement - x['speech'] - x['noise'])**2).sum().item())

            # # early stopping with NaN
            # if torch.isnan(x).any():
            #     return torch.zeros_like(x) 

            # record
            if record:
                self._record(x, epsilon, fitting_loss.sqrt())
        return {k: x[k].detach() for k in x.keys()}, prior_loss_agg, fitting_loss_agg

    def _record(self, x, epsilon, loss):
        """
            Records the intermediate states during sampling.
        """
        self.trajectory.add_tensor(f'xi', x)
        self.trajectory.add_tensor(f'epsilon', epsilon)
        self.trajectory.add_value(f'loss', loss)

    def get_lr(self, ratio):
        """
            Computes the learning rate based on the given ratio.
        """
        p = 1
        multiplier = (1 ** (1 / p) + ratio * (self.lr_min_ratio ** (1 / p) - 1 ** (1 / p))) ** p
        return multiplier * self.lr

    def summary(self):
        print('+' * 50)
        print('MCMC Sampler Summary')
        print('+' * 50)
        print(f"Prior Solver    : {self.prior_solver}")
        print(f"MCMC Algorithm  : {self.mc_algo}")
        print(f"Num Steps       : {self.num_steps}")
        print(f"Learning Rate   : {self.lr}")
        print(f"Tau             : {self.tau}")
        print(f"LR Min Ratio    : {self.lr_min_ratio}")
        print('+' * 50)
