from tqdm import tqdm
import torch

# from src.testing.samplers.base_sampler import Sampler

class EulerRK4Sampler():

    def __init__(self, model, sde, args, verbose=False):
        self.model = model

        self.sde = sde # same as training, useful if we need to apply a wrapper or something
        self.args=args

        if self.args.diffusion.inference.same_as_training:
            self.sde_hp = sde.sde_hp
        else:
            self.sde_hp = self.args.diffusion.inference.sampling_params.sde_hp

        self.T = self.args.diffusion.inference.sampling_params.T
        self.step_counter = 0

        #stochasticity parameters
        self.Schurn = self.args.diffusion.inference.sampling_params.Schurn
        self.Snoise = self.args.diffusion.inference.sampling_params.Snoise
        self.Stmin = self.args.diffusion.inference.sampling_params.Stmin
        self.Stmax = self.args.diffusion.inference.sampling_params.Stmax

        #order of the sampler
        self.order = self.args.diffusion.inference.sampling_params.order
        self.verbose=verbose

    def create_schedule(self, sigma_min=None, sigma_max=None, rho=None, T=None):
        """
        EDM schedule by default
        """
        if sigma_min is None:
            sigma_min = self.sde_hp.sigma_min
        if sigma_max is None:
            sigma_max = self.sde_hp.sigma_max
        if rho is None:
            rho = self.sde_hp.rho
        if T is None:
            T=self.T

        a = torch.arange(0, T+1)
        if T == 1:
            t = torch.tensor([sigma_max, 0.0])
            return t
        t = (sigma_max**(1/rho) + a/(T-1) *(sigma_min**(1/rho) - sigma_max**(1/rho)))**rho
        t[-1] = 0
        return t

    def Tweedie2score(self, tweedie, xt, t):
        return self.sde.Tweedie2score(tweedie, xt, t)

    def get_Tweedie_estimate(self, x, t_i, vis_feat, video_drop_prob=0):
        x_hat = self.sde.denoiser(x.unsqueeze(1), vis_feat, self.model, t_i, video_drop_prob).squeeze(1)
        return x_hat

    def initialize_x(self, shape, device, schedule):
        x = schedule[0] * torch.randn(shape).to(device)
        return x
    
    def get_gamma(self, t):
        """
        Get the parameter gamma that defines the stochasticity of the sampler
        Args
            t (Tensor): shape: (N_steps, ) Tensor of timesteps, from which we will compute gamma
        """
        N = t.shape[0]
        gamma = torch.zeros(t.shape).to(t.device)
        
        #If desired, only apply stochasticity between a certain range of noises Stmin is 0 by default and Stmax is a huge number by default. (Unless these parameters are specified, this does nothing)
        indexes = torch.logical_and(t>self.Stmin , t<self.Stmax)
         
        #We use Schurn=5 as the default in our experiments
        gamma[indexes] = gamma[indexes] + torch.min(torch.Tensor([self.Schurn/N, 2**(1/2) -1]))
        
        return gamma

    def stochastic_timestep(self, x, t, gamma, Snoise=1):
        t_hat = t + gamma*t #if gamma_sig[i]==0 this is a deterministic step, make sure it doed not crash
        epsilon = torch.randn(x.shape).to(x.device) * Snoise #sample Gaussiannoise, Snoise is 1 by default
        x_hat = x + ((t_hat**2 - t**2)**(1/2)) * epsilon #Perturb data
        return x_hat, t_hat

    def step(self, x_i, t_i, t_iplus1, gamma_i, vis_feat=None, cfg_weight=-1):

        with torch.no_grad():
            x_hat, t_hat = self.stochastic_timestep(x_i, t_i, gamma_i)
    
            if cfg_weight != -1:
                x_den = self.get_Tweedie_estimate(x_hat, t_hat, vis_feat)
    
            if vis_feat is not None and cfg_weight != 0:
                x_den_uncond = self.get_Tweedie_estimate(x_hat, t_hat, vis_feat, video_drop_prob=1)
                if cfg_weight == -1:
                    x_den = x_den_uncond
                else:
                    x_den = (1 + cfg_weight) * x_den - cfg_weight * x_den_uncond
            score = self.Tweedie2score(x_den, x_hat, t_hat)
    
            ode_integrand = self.sde._ode_integrand(x_hat, t_hat, score)
            dt = t_iplus1 - t_hat

            if t_iplus1 !=0 and self.order==2: #second order correction
                t_prime = t_iplus1
                x_prime = x_hat + dt * ode_integrand

                if cfg_weight != -1:
                    x_den = self.get_Tweedie_estimate(x_prime, t_prime, vis_feat)
                if vis_feat is not None and cfg_weight != 0:
                    x_den_uncond = self.get_Tweedie_estimate(x_prime, t_prime, vis_feat, video_drop_prob=1)
                    if cfg_weight == -1:
                        x_den = x_den_uncond
                    else:
                        x_den = (1 + cfg_weight) * x_den - cfg_weight * x_den_uncond
                score = self.Tweedie2score(x_den, x_prime, t_prime)
                ode_integrand_next = self.sde._ode_integrand(x_prime, t_prime, score)
                ode_integrand_midpoint = .5 * (ode_integrand + ode_integrand_next)
                x_iplus1 = x_hat + dt * ode_integrand_midpoint

            else:
                x_iplus1 = x_hat + dt * ode_integrand
    
            return x_iplus1, x_den

    def predict(
        self,
        vis_feat,
        shape,  #observations (lowpssed signal) Tensor with shape ??
        device, #lambda function
        cfg_weight,
        xt_init=None,
        sigma_threshold=0
    ):

        #get the noise schedule
        t = self.create_schedule().to(device)

        #sample prior
        if xt_init is not None:
            x = xt_init
        else:
            x = self.initialize_x(shape, device, t)

        #parameter for langevin stochasticity, if Schurn is 0, gamma will be 0 to, so the sampler will be deterministic
        gamma = self.get_gamma(t).to(device)

        pbar = tqdm(range(0, self.T, 1)) if self.verbose else range(0, self.T, 1)
        for i in pbar:
            self.step_counter = i
            if t[i] > sigma_threshold:
                x, x_den = self.step(x, t[i] , t[i+1], gamma[i], vis_feat, cfg_weight)
                x = x_den
            else:
                x = self.rk4_step(x, t[i], torch.ones_like(t[i])*1e-5, vis_feat, cfg_weight)
            # x, x_den = self.step(x, t[i] , t[i+1], gamma[i], vis_feat, cfg_weight)
            # if self.T == 1:
            #     x = x_den  # in case of one step, just use the denoised estimate
            
        return x.detach()
    
    def edm_ode_drift(self, x, t, vis_feat, cfg_weight=-1):
        if cfg_weight != -1:
            x_den = self.get_Tweedie_estimate(x, t, vis_feat)

        if vis_feat is not None and cfg_weight != 0:
            x_den_uncond = self.get_Tweedie_estimate(x, t, vis_feat, video_drop_prob=1)
            if cfg_weight == -1:
                x_den = x_den_uncond
            else:
                x_den = (1 + cfg_weight) * x_den - cfg_weight * x_den_uncond
        integrand = (x - x_den) / t
        return integrand
    
    def rk4_step(self, x, t_i, t_iplus1, vis_feat, cfg_weight):
        h = t_iplus1 - t_i

        k1 = self.edm_ode_drift(x, t_i, vis_feat, cfg_weight)
        k2 = self.edm_ode_drift(x + 0.5 * h * k1, t_i + 0.5 * h, vis_feat, cfg_weight)
        k3 = self.edm_ode_drift(x + 0.5 * h * k2, t_i + 0.5 * h, vis_feat, cfg_weight)
        k4 = self.edm_ode_drift(x + h * k3, t_iplus1, vis_feat, cfg_weight)

        return x + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    def predict_unconditional(
        self,
        vis_feat,
        shape,  #observations (lowpssed signal) Tensor with shape ??
        device,
        cfg_weight=1,
        xt_init=None,
        sigma_threshold=0
    ):

        return self.predict(vis_feat, shape, device, cfg_weight, xt_init, sigma_threshold)

    def predict_conditional(self, *args, **kwargs):
        raise NotImplementedError
