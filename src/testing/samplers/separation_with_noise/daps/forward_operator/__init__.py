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
    
    def gradient(self, x, y, stft_fn, return_loss=False):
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
        loss = self.loss(self(sources), y, stft_fn).sum()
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