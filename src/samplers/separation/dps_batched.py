from tqdm import tqdm
import torch

# from src.testing.samplers.base_sampler import Sampler

class EulerHeunSamplerDPS():

    def __init__(self, model, sde, args):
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
        self.treshold_on_grads = self.args.diffusion.inference.treshold_on_grads
        self.data_consistency = self.args.diffusion.inference.data_consistency
        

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
        t = (sigma_max**(1/rho) + a/(T-1) *(sigma_min**(1/rho) - sigma_max**(1/rho)))**rho
        t[-1] = 0
        return t

    def Tweedie2score(self, tweedie, xt, t):
        return self.sde.Tweedie2score(tweedie, xt, t)

    def get_Tweedie_estimate(self, x, t_i, vis_feat, video_drop_prob=0):
        x_hat = self.sde.denoiser(x.unsqueeze(1), vis_feat, self.model, t_i, video_drop_prob).squeeze(1)
        return x_hat

    def initialize_x(self, shape, device, schedule, warm_init):
        if warm_init is not None:
            warm_init = warm_init / 1.1/ warm_init.abs().max(dim=-1, keepdim=True).values
            x = warm_init + schedule[0] * torch.randn(shape).to(device)
        else:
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
    
    def compute_rec_loss(self, y, den_rec, loss_domain="time", compression_factor=0.667):
        if loss_domain == "time":
            if len(y.shape) == 3:
                dim = (1,2)
            elif len(y.shape) == 2:
                dim = 1
            loss = torch.linalg.norm(y-den_rec, dim=dim, ord=2)
        elif loss_domain == "freq":
            y_spec = self.model.ema_model.stft(y.unsqueeze(0))
            x_spec = self.model.ema_model.stft(den_rec.unsqueeze(0))
            assert compression_factor is not None and compression_factor > 0. and compression_factor <= 1., f"Compression factor weird: {compression_factor}"
            y_spec_comp =  (y_spec.abs()+1e-8)**compression_factor * torch.exp(1j*y_spec.angle())
            x_spec_comp= (x_spec.abs()+1e-8)**compression_factor * torch.exp(1j*x_spec.angle())
            loss = torch.mean(torch.sum((y_spec_comp - x_spec_comp).abs()**2, dim=-2))
        else:
            raise ValueError("Unimplemented reconstruction loss function")
        return loss
    
    def get_score_rec_guidance(self, x, x_den, y, zeta, t_i):

        # x.requires_grad_()
        # x_hat=self.diff_params.denoiser(x, self.model, t_i.unsqueeze(-1))
        # den_rec= degradation(x_hat) 

        # speakers_weights = torch.FloatTensor([1, 0.05]).unsqueeze(1).cuda()
        # den_rec = (x_den*speakers_weights).sum(dim=0, keepdim=True) 
        den_rec = x_den.sum(dim=0, keepdim=True) 

        if len(y.shape) == 3:
            dim = (1,2)
        elif len(y.shape) == 2:
            dim = 1

        # norm = torch.linalg.norm(y-den_rec, dim=dim, ord=2)
        norm = self.compute_rec_loss(y, den_rec, self.args.diffusion.inference.rec_loss_domain)
        
        rec_grads = torch.autograd.grad(outputs=norm, inputs=x)

        rec_grads = rec_grads[0]
        
        normguide = torch.linalg.norm(rec_grads) / x.size(-1)**0.5
        
        # normalize scaling
        s = zeta / (normguide*t_i+1e-6)
        
        # optionally apply a treshold to the gradients
        if self.treshold_on_grads>0:
            # apply tresholding to the gradients. It is a dirty trick but helps avoiding bad artifacts 
            rec_grads=torch.clip(rec_grads, min=-self.treshold_on_grads, max=self.treshold_on_grads)
        

        # score = (x_hat.detach()-x)/t_i**2

        # #apply scaled guidance to the score
        # score=score-s*rec_grads

        return rec_grads, s
    
    def data_consistency_step(self, x, t, score):
        # convert score to denoised estimate using Tweedie's formula
        x_den = score * t**2 + x
        x_den = x_den / 1.1 / x_den.abs().max(dim=-1, keepdim=True).values  # normalize the denoised estimate

        # convert back to score
        score = (x_den - x) / t**2
        return score


    # def step(self, x_i, t_i, t_iplus1, gamma_i, vis_feat=None, mixture=None, zeta=0, cfg_weight=0):

    #     x_hat, t_hat = self.stochastic_timestep(x_i, t_i, gamma_i)

    #     # get the denoised estimate to compute the likelihood part (measurement=mixture) of the score
    #     x_hat.requires_grad_(True)
    #     x_den = self.get_Tweedie_estimate(x_hat, t_hat, vis_feat)

    #     dps_grads, dps_scale = self.get_score_rec_guidance(x_hat, x_den, mixture, zeta, t_hat)
    #     x_hat.detach_()
        
    #     if vis_feat is not None and cfg_weight != 0:
    #         # classiffier-free guidance
    #         x_den_uncond = self.get_Tweedie_estimate(x_hat, t_hat, vis_feat, video_drop_prob=1)
    #         x_den = (1 + cfg_weight) * x_den - cfg_weight * x_den_uncond


    #     score = self.Tweedie2score(x_den.detach(), x_hat, t_hat)
    #     score = score - dps_scale * dps_grads

    #     ode_integrand = self.sde._ode_integrand(x_hat, t_hat, score)
    #     dt = t_iplus1 - t_hat

    #     if t_iplus1 !=0 and self.order==2: #second order correction
    #         t_prime = t_iplus1
    #         x_prime = x_hat + dt * ode_integrand

    #         x_prime.requires_grad_(True)
    #         x_den = self.get_Tweedie_estimate(x_prime, t_prime, vis_feat)
            
    #         dps_grads, dps_scale = self.get_score_rec_guidance(x_prime, x_den, mixture, zeta, t_prime)
    #         x_prime.detach_()
    #         if vis_feat is not None and cfg_weight != 0:
    #             # classiffier-free guidance
    #             x_den_uncond = self.get_Tweedie_estimate(x_prime, t_prime, vis_feat, video_drop_prob=1)
    #             x_den = (1 + cfg_weight) * x_den - cfg_weight * x_den_uncond
            
    #         score = self.Tweedie2score(x_den.detach(), x_prime, t_prime)
    #         score = score - dps_scale * dps_grads

    #         ode_integrand_next = self.sde._ode_integrand(x_prime, t_prime, score)
    #         ode_integrand_midpoint = .5 * (ode_integrand + ode_integrand_next)
    #         x_iplus1 = x_hat + dt * ode_integrand_midpoint

    #     else:
    #         x_iplus1 = x_hat + dt * ode_integrand

    #     return x_iplus1, x_den
    
    def step_dps_denoiser_is_cfg(self, x_i, t_i, t_iplus1, gamma_i, vis_feat=None, mixture=None, zeta=0, cfg_weight=0):

        x_hat, t_hat = self.stochastic_timestep(x_i, t_i, gamma_i)

        # get the denoised estimate to compute the likelihood part (measurement=mixture) of the score
        x_hat.requires_grad_(True)
        x_den = self.get_Tweedie_estimate(x_hat, t_hat, vis_feat)

        if vis_feat is not None and cfg_weight != 0:
            # classiffier-free guidance
            x_den_uncond = self.get_Tweedie_estimate(x_hat, t_hat, vis_feat, video_drop_prob=1)
            x_den = (1 + cfg_weight) * x_den - cfg_weight * x_den_uncond

        dps_grads, dps_scale = self.get_score_rec_guidance(x_hat, x_den, mixture, zeta, t_hat)
        x_hat.detach_()
        
        if self.data_consistency:
            x_den = x_den / 1.1 / x_den.abs().max(dim=-1, keepdim=True).values  # normalize the denoised estimate

        score = self.Tweedie2score(x_den.detach(), x_hat, t_hat)
        score = score - dps_scale * dps_grads

        ode_integrand = self.sde._ode_integrand(x_hat, t_hat, score)
        dt = t_iplus1 - t_hat

        if t_iplus1 !=0 and self.order==2: #second order correction
            t_prime = t_iplus1
            x_prime = x_hat + dt * ode_integrand

            x_prime.requires_grad_(True)
            x_den = self.get_Tweedie_estimate(x_prime, t_prime, vis_feat)
            if vis_feat is not None and cfg_weight != 0:
                # classiffier-free guidance
                x_den_uncond = self.get_Tweedie_estimate(x_prime, t_prime, vis_feat, video_drop_prob=1)
                x_den = (1 + cfg_weight) * x_den - cfg_weight * x_den_uncond
            
            dps_grads, dps_scale = self.get_score_rec_guidance(x_prime, x_den, mixture, zeta, t_prime)
            x_prime.detach_()

            if self.data_consistency:
                x_den = x_den / 1.1 / x_den.abs().max(dim=-1, keepdim=True).values  # normalize the denoised estimate
            
            score = self.Tweedie2score(x_den.detach(), x_prime, t_prime)
            score = score - dps_scale * dps_grads

            ode_integrand_next = self.sde._ode_integrand(x_prime, t_prime, score)
            ode_integrand_midpoint = .5 * (ode_integrand + ode_integrand_next)
            x_iplus1 = x_hat + dt * ode_integrand_midpoint

        else:
            x_iplus1 = x_hat + dt * ode_integrand

        return x_iplus1, x_den

    def predict(self, vis_feat, mixture, shape, zeta, cfg_weight, device, warm_init):

        #get the noise schedule
        t = self.create_schedule().to(device)

        # sample prior
        x = self.initialize_x(shape, device, t, warm_init)

        #parameter for langevin stochasticity, if Schurn is 0, gamma will be 0 to, so the sampler will be deterministic
        gamma = self.get_gamma(t).to(device)

        for i in tqdm(range(0, self.T, 1)):
            self.step_counter = i
            x, x_den = self.step_dps_denoiser_is_cfg(x, t[i] , t[i+1], gamma[i], vis_feat, mixture, zeta, cfg_weight)
            
        return x.detach()

    def predict_unconditional(
        self,
        vis_feat,
        shape,  #observations (lowpssed signal) Tensor with shape ??
        device
    ):
        return self.predict(vis_feat, None, device, shape)

    def separate(self, vis_feat, mixture, num_speakers, zeta, cfg_weight, device, warm_init=None):
        shape = (1, num_speakers, mixture.size(-1))
        out = self.predict(vis_feat, mixture, shape, zeta, cfg_weight, device, warm_init)
        return out
