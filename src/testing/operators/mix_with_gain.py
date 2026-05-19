import torch
from zmq import device
from testing.operators.shared import Operator
import torch

class MixWithGainOperator(Operator):
    def __init__(self, op_hp, std_y, sample_rate=8000):
        """
        Create a placeholder for a convolution in the time domain
        """
        super().__init__()
        
        self.op_hp = op_hp
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.std_y = std_y
        self.sir = torch.nn.Parameter(0.02*torch.randn(1, device=self.device))
        self.params = [self.sir]
        self.update_gain()
        

        self.max_sir = op_hp.max_sir
        self.min_sir = op_hp.min_sir

        ### Just for computing STFT-based losses ###
        self.sample_rate=sample_rate
        self.n_fft=op_hp.NFFT
        self.win_length=op_hp.win_length
        self.hop_length=op_hp.hop
        w=op_hp.window
        if w=="hann":
            self.window=torch.hann_window(self.win_length, device=self.device)
            #assert hop is less than 1/4 of win_length, otherwise OLA will not work (it should work with 1/2, but somehow it doesn't)
            assert self.hop_length<=self.win_length/4, "hop length must be less than 1/4 of win_length to avoid temporal aliasing"
        else:
            raise NotImplementedError("window type {} not implemented".format(w))
        self.window_padded=torch.nn.functional.pad(self.window, (0,self.n_fft-self.win_length), mode='constant', value=0) #zero padding

    def update_gain(self):
        sir = self.params[0]
        g = sir * torch.tensor([-1, 1], device=self.device).unsqueeze(1)
        std_ratio = self.std_y / self.op_hp.speech_std
        self.gain = std_ratio / torch.sqrt(1 + 10 ** (g / 10))
        
    def degradation(self, x):
        return (x * self.gain).sum(dim=0)
    
    def project_params(self):
        """
        Limit the parameters to the range of valid values
        """
        for i in range(len(self.params)):
            self.params[i].detach_()
            self.params[i] = torch.clamp(self.params[i], min=self.min_sir, max=self.max_sir)

        assert (torch.isnan(self.params[0]).any()==False), f"SIR is Nan"
        # assert (torch.isnan(self.params[1]).any()==False), f"weights is Nan"

    ### Just for computing STFT-based losses ###

    def apply_stft(self, x):
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
        elif len(x.shape)==2:
            pass
        else:
            raise ValueError("x must have shape (batch, samples) or (samples)")

        xpadded = torch.nn.functional.pad(x, (0,self.win_length)) #bad things happen at the end if you don't pad (because of the centering of torch.sftft and the padded window, I think)
        X = self.stft(xpadded)/torch.sqrt(torch.sum(self.window_padded**2))

        return X

    def apply_istft(self, X, length=None):
        if length is None:
            print("Warning: length is None, istft may crash")
            length_param = None
        else:
            length_param = length+self.win_length//2

        X *= torch.sqrt(torch.sum(self.window_padded**2))
        x = self.istft(X, length=length_param)
        x = x[...,self.win_length//2:] #account for extra delay caused by centering the stft

        return x    

    def istft(self, X, length=None):
        return torch.istft(X, self.n_fft,hop_length=self.hop_length, win_length=self.n_fft, window=self.window_padded, onesided=True, center=True, normalized=False, return_complex=False, length=length)

    def stft(self, x):
        return torch.stft(x,  self.n_fft, hop_length=self.hop_length,win_length=self.n_fft, window=self.window_padded,  center=True, onesided=True, return_complex=True,normalized=False, pad_mode='constant')
    