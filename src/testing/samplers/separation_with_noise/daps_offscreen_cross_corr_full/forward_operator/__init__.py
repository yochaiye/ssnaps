from abc import ABC, abstractmethod
import torch.nn.functional as F

import torch
import torch.nn as nn
import scipy
import numpy as np
import yaml
import warnings
from torch.autograd import grad

__OPERATOR__ = {}


def cosine_similarity(a, b):
    a_norm = a / (a.norm(dim=(-2, -1), keepdim=True) + 1e-8)
    b_norm = b / (b.norm(dim=(-2, -1), keepdim=True) + 1e-8)
    cos_sim = torch.mean(torch.sum(a_norm * b_norm, dim=-2), dim=-1)
    return cos_sim


def register_operator(name: str):
    def wrapper(cls):
        if __OPERATOR__.get(name, None):
            if __OPERATOR__[name] != cls:
                warnings.warn(f"Name {name} is already registered!", UserWarning)
        __OPERATOR__[name] = cls
        cls.name = name
        return cls
    return wrapper


def get_operator(name: str, **kwargs):
    if __OPERATOR__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined.")
    return __OPERATOR__[name](**kwargs)


class Operator(ABC):
    """
    Abstract base class for operators in diffusion processes.

    Attributes:
        sigma (float): Standard deviation of measurement noise.
    """
    def __init__(self, sigma=0.05):
        """
        Initializes the operator with a noise standard deviation.

        Args:
            sigma (float, optional): Measurement noise level. Defaults to 0.05.
        """
        self.sigma = sigma

    @abstractmethod
    def __call__(self, x):
        """
        Abstract method: apply operator to input data.

        Args:
            x (torch.Tensor): Input data tensor.

        Returns:
            torch.Tensor: Output after applying the operator.
        """
        pass

    def measure(self, x):
        """
        Measures input data by applying the operator and adding Gaussian noise.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Noisy measurement result.
        """
        y0 = self(x)
        return y0 + self.sigma * torch.randn_like(y0)

    def loss(self, x, y):
        """
        Computes squared-error loss between operator output and observed data.

        Args:
            x (torch.Tensor): Input data tensor.
            y (torch.Tensor): Observed measurement tensor.

        Returns:
            torch.Tensor: Loss values (one per sample).
        """
        return ((self(x) - y) ** 2).flatten(1).sum(-1)

    def gradient(self, x, y, return_loss=False):
        """
        Computes gradient of the loss with respect to input x.

        Args:
            x (torch.Tensor): Input tensor requiring gradient.
            y (torch.Tensor): Observed measurements.
            return_loss (bool, optional): If True, returns both gradient and loss. Defaults to False.

        Returns:
            torch.Tensor or tuple: Gradient tensor (and optionally the loss value).
        """
        loss = {}
        x_grad = {}
        x_tmp = {k: x[k].clone().detach().requires_grad_(True) for k in x.keys()}
        sources = torch.cat([x_tmp[k] for k in x.keys()], dim=1)
        loss = self.loss(sources, y).sum()
        x_grad = {}
        for i, k in enumerate(x.keys()):
            x_grad[k] = torch.autograd.grad(loss, x_tmp[k], retain_graph=i==0)[0]
        if return_loss:
            return x_grad, loss
        return x_grad

    def log_likelihood(self, x, y):
        return -self.loss(x, y) / 2 / self.sigma ** 2

    def likelihood(self, x, y):
        return torch.exp(self.log_likelihood(x, y))


# Linear Operator
@register_operator(name='down_sampling')
class DownSampling(Operator):
    def __init__(self, resolution=256, scale_factor=4, device='cuda', sigma=0.05):
        super().__init__(sigma)
        in_shape = [1, 3, resolution, resolution]
        self.down_sample = Resizer(in_shape, 1 / scale_factor).to(device)

    def __call__(self, x):
        return self.down_sample(x)


def random_sq_bbox(img, mask_shape, image_size=256, margin=(16, 16)):
    """Generate a random sqaure mask for inpainting
    """
    B, C, H, W = img.shape
    h, w = mask_shape
    margin_height, margin_width = margin
    maxt = image_size - margin_height - h
    maxl = image_size - margin_width - w

    # bb
    t = np.random.randint(margin_height, maxt)
    l = np.random.randint(margin_width, maxl)

    # make mask
    mask = torch.ones([B, C, H, W], device=img.device)
    mask[..., t:t + h, l:l + w] = 0

    return mask, t, t + h, l, l + w


class mask_generator:
    def __init__(self, mask_type, mask_len_range=None, mask_prob_range=None,
                 image_size=256, margin=(32, 32)):
        """
        (mask_len_range): given in (min, max) tuple.
        Specifies the range of box size in each dimension
        (mask_prob_range): for the case of random masking,
        specify the probability of individual pixels being masked
        """
        assert mask_type in ['box', 'random', 'both', 'extreme']
        self.mask_type = mask_type
        self.mask_len_range = mask_len_range
        self.mask_prob_range = mask_prob_range
        self.image_size = image_size
        self.margin = margin

    def _retrieve_box(self, img):
        l, h = self.mask_len_range
        l, h = int(l), int(h)
        mask_h = np.random.randint(l, h)
        mask_w = np.random.randint(l, h)
        mask, t, tl, w, wh = random_sq_bbox(img,
                                            mask_shape=(mask_h, mask_w),
                                            image_size=self.image_size,
                                            margin=self.margin)
        return mask, t, tl, w, wh

    def _retrieve_random(self, img):
        total = self.image_size ** 2
        # random pixel sampling
        l, h = self.mask_prob_range
        prob = np.random.uniform(l, h)
        mask_vec = torch.ones([1, self.image_size * self.image_size])
        samples = np.random.choice(self.image_size * self.image_size, int(total * prob), replace=False)
        mask_vec[:, samples] = 0
        mask_b = mask_vec.view(1, self.image_size, self.image_size)
        mask_b = mask_b.repeat(3, 1, 1)
        mask = torch.ones_like(img, device=img.device)
        mask[:, ...] = mask_b
        return mask

    def __call__(self, img):
        if self.mask_type == 'random':
            mask = self._retrieve_random(img)
            return mask
        elif self.mask_type == 'box':
            mask, t, th, w, wl = self._retrieve_box(img)
            return mask
        elif self.mask_type == 'extreme':
            mask, t, th, w, wl = self._retrieve_box(img)
            mask = 1. - mask
            return mask


@register_operator(name='mix_time_loss')
class MixTimeLoss(Operator):
    def __init__(self, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device

    def __call__(self, sources):
        # expected input shape: [B, num_speakers+1, T]
        num_speakers = sources.size(1) - 1
        if sources.size(0) == 1:
            sources = sources.view(-1, num_speakers+1, sources.size(-1))
        return sources.sum(dim=1, keepdim=True)

    
@register_operator(name='mix_freq_loss')
class MixFreqLoss(Operator):
    def __init__(self, device='cuda', sigma=0.05):
        super().__init__(sigma)
        self.device = device

    def __call__(self, sources):
        # expected input shape: [B, num_speakers+1, T]
        # num_speakers = sources.size(1) - 1
        # if sources.size(0) == 1:
        #     sources = sources.view(-1, num_speakers+1, sources.size(-1))
        return sources.sum(dim=1, keepdim=True)
    
    def gradient(self, x, y, stft_fn, sigma, speech_speech_loss, speech_noise_loss, ct_ss_gain, return_loss=False):
        """
        Computes gradient of the loss with respect to input x.

        Args:
            x (torch.Tensor): Input tensor requiring gradient.
            y (torch.Tensor): Observed measurements.
            return_loss (bool, optional): If True, returns both gradient and loss. Defaults to False.

        Returns:
            torch.Tensor or tuple: Gradient tensor (and optionally the loss value).
        """
        loss = {}
        x_grad = {}
        x_tmp = {k: x[k].clone().detach().requires_grad_(True) for k in x.keys()}
        sources = torch.cat([x_tmp[k] for k in x.keys()], dim=1)
        num_sources = x_tmp['speech'].size(1)
        sigma_os = 0.25 if num_sources == 2 else 0.14
        loss = self.loss(self(sources), y, stft_fn).sum()
        if sigma < sigma_os:
            compression_factor = 0.667
            speech_spec = (stft_fn(x_tmp['speech']).abs()+1e-8)**compression_factor
            noise_spec = (stft_fn(x_tmp['noise']).abs()+1e-8)**compression_factor
            if speech_speech_loss:
                cos_sim_ss = cosine_similarity(speech_spec[:, :-1], speech_spec[:, -1:].detach())
                cos_sim_ss = cos_sim_ss.sum()
                cos_sim_ss_loss = ct_ss_gain * cos_sim_ss
                loss = loss + cos_sim_ss_loss
            # cross_corr_ss = speech_spec[:, :-1] * speech_spec[:, -1:].detach()
            # cross_corr_ss = torch.mean(torch.sum(cross_corr_ss, dim=-2), dim=-1)
            # cross_corr_ss = cross_corr_ss.sum()
            # if speech_speech_loss:
            #     if cross_corr_ss / loss.detach() > 0.2:
            #         loss = loss + ct_ss_gain * cross_corr_ss
            #         # loss = loss + 0.002 * cross_corr_ss
            #     # cross_corr_ss = speech_spec[:, :-1].detach() * speech_spec[:, -1:]
            #     # cross_corr_ss = torch.mean(torch.sum(cross_corr_ss, dim=-2), dim=-1)
            #     # loss = loss + 0.001 * cross_corr_ss.sum()

        if sigma < 0.18 and speech_noise_loss:
            cos_sim_sn = cosine_similarity(speech_spec, noise_spec.detach())
            cos_sim_guided = cos_sim_sn[:,:-1].sum()
            cos_sim_unguided = cos_sim_sn[:,-1].sum()

            cos_sim_guided_loss = 5 * cos_sim_guided
            cos_sim_unguided_loss = 5 * cos_sim_unguided
            loss = loss + cos_sim_guided_loss + cos_sim_unguided_loss
            # cross_corr_sn = speech_spec * noise_spec.detach()
            # cross_corr_sn = torch.mean(torch.sum(cross_corr_sn, dim=-2), dim=-1)
            # cross_corr_sn_guided = cross_corr_sn[:,:-1].sum()
            # cross_corr_sn_unguided = cross_corr_sn[:,-1].sum()
            # if cross_corr_sn_guided / loss.detach() > 0.2 and 0.11 < sigma < 0.17:
            #     if cross_corr_ss.item()*0.5 >  cross_corr_sn_guided.item():
            #         loss = loss + 0.001 * cross_corr_sn_guided
            #     else:
            #         loss = loss + 0.002 * cross_corr_sn_guided
            # if cross_corr_sn_unguided / loss.detach() > 0.2 and 0.12 < sigma < 0.17:
            #     loss = loss + 0.002 * cross_corr_sn_unguided
            #     # loss = loss + 0.004 * cross_corr_sn_unguided
        

            
        x_grad = {}
        for i, k in enumerate(x.keys()):
            x_grad[k] = torch.autograd.grad(loss, x_tmp[k], retain_graph=i==0)[0]
        if return_loss:
            return x_grad, loss
        return x_grad
    
    def loss(self, y, den_rec, stft_fn, loss_domain="freq", compression_factor=0.667):

        if loss_domain == "time":
            if len(y.shape) == 3:
                dim = (1,2)
            elif len(y.shape) == 2:
                dim = 1
            loss = torch.linalg.norm(y-den_rec, dim=dim, ord=2)
        elif loss_domain == "freq":
            y_spec = stft_fn(y)
            x_spec = stft_fn(den_rec)
            assert compression_factor is not None and compression_factor > 0. and compression_factor <= 1., f"Compression factor weird: {compression_factor}"
            y_spec_comp =  (y_spec.abs()+1e-8)**compression_factor * torch.exp(1j*y_spec.angle())
            x_spec_comp= (x_spec.abs()+1e-8)**compression_factor * torch.exp(1j*x_spec.angle())
            loss = torch.mean(torch.sum((y_spec_comp - x_spec_comp).abs()**2, dim=-2), dim=-1)
        else:
            raise ValueError("Unimplemented reconstruction loss function")
        return loss