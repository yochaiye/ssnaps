from tqdm import tqdm
import torch

# from src.testing.samplers.base_sampler import Sampler

class EulerHeunSamplerDPS():

    def __init__(self, speech_prior, noise_prior, speech_sde, noise_sde, speech_args, noise_args):
        self.speech_prior = speech_prior
        self.noise_prior = noise_prior

        # In reality the speech and noise constituents use the same SDE, but here we define two because
        # the speech and noise have different preconditioning (cskip etc) which are implemented in the SDE objects
        self.speech_sde = speech_sde
        self.noise_sde = noise_sde
        self.sde = speech_sde # same as training, useful if we need to apply a wrapper or something
        self.args=speech_args

        if self.args.diffusion.inference.same_as_training:
            self.speech_sde_hp = speech_sde.sde_hp
            self.noise_sde_hp = noise_sde.sde_hp
        else:
            self.speech_sde_hp = speech_args.diffusion.inference.sampling_params.sde_hp
            self.noise_sde_hp = noise_args.diffusion.inference.sampling_params.sde_hp

        self.T = speech_args.diffusion.inference.sampling_params.T
        self.step_counter = 0

        #stochasticity parameters
        self.Schurn = speech_args.diffusion.inference.sampling_params.Schurn
        self.Snoise = speech_args.diffusion.inference.sampling_params.Snoise
        self.Stmin = speech_args.diffusion.inference.sampling_params.Stmin
        self.Stmax = speech_args.diffusion.inference.sampling_params.Stmax

        #order of the sampler
        self.order = speech_args.diffusion.inference.sampling_params.order

    def create_schedule(self, sigma_min=None, sigma_max=None, rho=None, T=None,):
        """
        EDM schedule by default
        """
        # no particular reason to use self.speech_sde_hp and not self.noise_sde_hp, they're the same here
        if sigma_min is None:
            sigma_min = self.speech_sde_hp.sigma_min
        if sigma_max is None:
            sigma_max = self.speech_sde_hp.sigma_max
        if rho is None:
            rho = self.speech_sde_hp.rho
        if T is None:
            T=self.T

        a = torch.arange(0, T+1)
        t = (sigma_max**(1/rho) + a/(T-1) *(sigma_min**(1/rho) - sigma_max**(1/rho)))**rho
        t[-1] = 0
        return t

    def Tweedie2score(self, tweedie, xt, t):
        return self.sde.Tweedie2score(tweedie, xt, t)

    def get_Tweedie_speech_estimate(self, x, t_i, vis_feat, video_drop_prob=0):
        x_hat = self.speech_sde.denoiser(x.unsqueeze(1), vis_feat, self.speech_prior, t_i, video_drop_prob).squeeze(1)
        return x_hat
    
    def get_Tweedie_noise_estimate(self, x, t_i, vis_feat=None, video_drop_prob=1):
        x_hat = self.noise_sde.denoiser(x.unsqueeze(1), vis_feat, self.noise_prior, t_i, video_drop_prob).squeeze(1)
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
    
    def get_score_rec_guidance(self, x, x_den, y, zeta, t_i):

        # x.requires_grad_()
        # x_hat=self.diff_params.denoiser(x, self.speech_prior, t_i.unsqueeze(-1))
        # den_rec= degradation(x_hat) 

        den_rec = x_den.sum(dim=0, keepdim=True) 

        if len(y.shape) == 3:
            dim = (1,2)
        elif len(y.shape) == 2:
            dim = 1

        norm = torch.linalg.norm(y-den_rec, dim=dim, ord=2)
        
        rec_grads = torch.autograd.grad(outputs=norm, inputs=x)

        rec_grads = rec_grads[0]
        
        normguide = torch.linalg.norm(rec_grads) / x.size(-1)**0.5
        
        # normalize scaling
        s = zeta / (normguide*t_i+1e-6)
        
        # # optionally apply a treshold to the gradients
        # if self.treshold_on_grads>0:
        #     # apply tresholding to the gradients. It is a dirty trick but helps avoiding bad artifacts 
        #     rec_grads=torch.clip(rec_grads, min=-self.treshold_on_grads, max=self.treshold_on_grads)
        

        # score = (x_hat.detach()-x)/t_i**2

        # #apply scaled guidance to the score
        # score=score-s*rec_grads

        return rec_grads, s
    
    def step(self, x_i, t_i, t_iplus1, gamma_i, vis_feat=None, mixture=None, zeta=0, cfg_weight=0):

        x_hat, t_hat = self.stochastic_timestep(x_i, t_i, gamma_i)

        # get the denoised estimate to compute the likelihood part (measurement=mixture) of the score
        x_hat.requires_grad_(True)
        speech_hat = x_hat[:-1] # exclude the noise signal
        noise_hat = x_hat[-1:] # only the noise signal

        # get the denoised estimate of the speech signals
        speech_den = self.get_Tweedie_speech_estimate(speech_hat, t_hat, vis_feat)

        if vis_feat is not None and cfg_weight != 0:
            # classiffier-free guidance
            speech_den_uncond = self.get_Tweedie_speech_estimate(speech_hat, t_hat, vis_feat, video_drop_prob=1)
            speech_den = (1 + cfg_weight) * speech_den - cfg_weight * speech_den_uncond
        
        # get the denoised estimate of the noise signal
        noise_den = self.get_Tweedie_noise_estimate(noise_hat, t_hat)
        x_den = torch.cat((speech_den, noise_den), dim=0)

        dps_grads, dps_scale = self.get_score_rec_guidance(x_hat, x_den, mixture, zeta, t_hat)
        x_hat.detach_()

        score = self.Tweedie2score(x_den.detach(), x_hat, t_hat)
        score = score - dps_scale * dps_grads

        ode_integrand = self.sde._ode_integrand(x_hat, t_hat, score)
        dt = t_iplus1 - t_hat

        if t_iplus1 !=0 and self.order==2: #second order correction
            t_prime = t_iplus1
            x_prime = x_hat + dt * ode_integrand

            x_prime.requires_grad_(True)
            speech_prime = x_prime[:-1] # exclude the noise signal
            noise_prime = x_prime[-1:] # only the noise signal

            speech_den = self.get_Tweedie_speech_estimate(speech_prime, t_prime, vis_feat)
            if vis_feat is not None and cfg_weight != 0:
                # classiffier-free guidance
                speech_den_uncond = self.get_Tweedie_speech_estimate(speech_prime, t_prime, vis_feat, video_drop_prob=1)
                speech_den = (1 + cfg_weight) * speech_den - cfg_weight * speech_den_uncond

            noise_den = self.get_Tweedie_noise_estimate(noise_prime, t_hat)
            x_den = torch.cat((speech_den, noise_den), dim=0)
            
            dps_grads, dps_scale = self.get_score_rec_guidance(x_prime, x_den, mixture, zeta, t_prime)
            x_prime.detach_()
            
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
            x, x_den = self.step(x, t[i] , t[i+1], gamma[i], vis_feat, mixture, zeta, cfg_weight)
            
        return x.detach()

    def predict_unconditional(
        self,
        vis_feat,
        shape,  #observations (lowpssed signal) Tensor with shape ??
        device
    ):
        return self.predict(vis_feat, None, device, shape)

    def separate(self, vis_feat, mixture, num_speakers, zeta, cfg_weight, device, warm_init=None):
        shape = (num_speakers+1, mixture.size(-1)) # +1 for the noise signal
        out = self.predict(vis_feat, mixture, shape, zeta, cfg_weight, device, warm_init)
        return out
