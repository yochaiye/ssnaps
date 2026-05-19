import os
import torch 
import time
import numpy as np
import torchaudio
import src.utils as utils
import plotly.express as px
import soundfile as sf
import plotly.graph_objects as go
import pandas as pd
import plotly
import scipy.signal as sig


def do_stft(noisy, clean=None, win_size=2048, hop_size=512, device="cpu", DC=True):
    """
        applies the stft, this an ugly old function, but I'm using it for logging and I'm to lazy to modify it
    """
    
    #window_fn = tf.signal.hamming_window

    #win_size=args.stft.win_size
    #hop_size=args.stft.hop_size
    window = torch.hamming_window(window_length=win_size)
    window = window.to(noisy.device)
    noisy = torch.cat((noisy, torch.zeros(noisy.shape[0],win_size).to(noisy.device)),1)
    stft_signal_noisy = torch.stft(noisy, win_size, hop_length=hop_size,window=window,center=False,return_complex=False)
    stft_signal_noisy = stft_signal_noisy.permute(0,3,2,1)
    #stft_signal_noisy=tf.signal.stft(noisy,frame_length=win_size, window_fn=window_fn, frame_step=hop_size)
    #stft_noisy_stacked=tf.stack( values=[tf.math.real(stft_signal_noisy), tf.math.imag(stft_signal_noisy)], axis=-1)
    
    if clean!=None:

       # stft_signal_clean=tf.signal.stft(clean,frame_length=win_size, window_fn=window_fn, frame_step=hop_size)
        clean=torch.cat((clean, torch.zeros(clean.shape[0],win_size).to(device)),1)
        stft_signal_clean=torch.stft(clean, win_size, hop_length=hop_size,window=window, center=False,return_complex=False)
        stft_signal_clean=stft_signal_clean.permute(0,3,2,1)
        #stft_clean_stacked=tf.stack( values=[tf.math.real(stft_signal_clean), tf.math.imag(stft_signal_clean)], axis=-1)


        if DC:
            return stft_signal_noisy, stft_signal_clean
        else:
            return stft_signal_noisy[...,1:], stft_signal_clean[...,1:]
    else:

        if DC:
            return stft_signal_noisy
        else:
            return stft_signal_noisy[...,1:]

def plot_norms(path, normsscores, normsguides, t, name):
    values=t.cpu().numpy()
     
    df=pd.DataFrame.from_dict(
                {"sigma": values[0:-1], "score": normsscores.cpu().numpy(), "guidance": normsguides.cpu().numpy()
                }
                )

    fig= px.line(df, x="sigma", y=["score", "guidance"],log_x=True,  log_y=True, markers=True)


    path_to_plotly_html = path+"/"+name+".html"
    
    fig.write_html(path_to_plotly_html, auto_play = False)
    return fig
    

def plot_spectral_analysis_sampling( avgspecNF,avgspecDEN, ts, fs=22050, nfft=1024):
    T,F=avgspecNF.shape
    f=torch.arange(0, F)*fs/nfft
    f=f.unsqueeze(1).repeat(1,T).view(-1)
    avgspecNF=avgspecNF.permute(1,0).reshape(-1)
    avgspecDEN=avgspecDEN.permute(1,0).reshape(-1)
    ts=ts.cpu().numpy().tolist()
    ts=513*ts
    #ts=np.repeat(ts,513)
    print(f.shape, avgspecY.shape, avgspecNF.shape, len(ts))
    df=pd.DataFrame.from_dict(
        {"f": f,  "noisy": avgspecNF, "denoised":  avgspecDEN, "sigma":ts
        }
        )

    fig= px.line(df, x="f", y=["noisy", "denoised"],  animation_frame="sigma", log_x=False,log_y=False,  markers=False)
    return fig


def plot_spectral_analysis(avgspecY, avgspecNF,avgspecDEN, ts, fs=22050, nfft=1024):
    T,F=avgspecNF.shape
    f=torch.arange(0, F)*fs/nfft
    f=f.unsqueeze(1).repeat(1,T).view(-1)
    avgspecY=avgspecY.squeeze(0).unsqueeze(1).repeat(1,T).view(-1)
    avgspecNF=avgspecNF.permute(1,0).reshape(-1)
    avgspecDEN=avgspecDEN.permute(1,0).reshape(-1)
    ts=ts.cpu().numpy().tolist()
    ts=513*ts
    #ts=np.repeat(ts,513)
    print(f.shape, avgspecY.shape, avgspecNF.shape, len(ts))
    df=pd.DataFrame.from_dict(
        {"f": f, "y": avgspecY, "noisy": avgspecNF, "denoised":  avgspecDEN, "sigma":ts
        }
        )

    fig= px.line(df, x="f", y=["y", "noisy", "denoised"],  animation_frame="sigma", log_x=False,log_y=False,  markers=False)
    return fig

def plot_loss_by_sigma_test_snr(average_snr, average_snr_out, t):
    #write a fancy plot to log in wandb
    values=np.array(t)
    df=pd.DataFrame.from_dict(
                {"sigma": values, "SNR": average_snr, "SNR_denoised": average_snr_out
                }
                )

    fig= px.line(df, x="sigma", y=["SNR", "SNR_denoised"],log_x=True,  markers=True)
    return fig
    


def plot_loss_by_sigma_test(average_loss, t):
    #write a fancy plot to log in wandb

    return plot_loss_by_sigma(np.array(t), average_loss)


def plot_loss_by_sigma_train(sum_loss_in_bins, num_elems_in_bins, quantized_sigma_values):
    #write a fancy plot to log in wandb
    n_bins=sum_loss_in_bins.size
    valid_bins=num_elems_in_bins>0

    mean_loss_in_bins= (sum_loss_in_bins[valid_bins]/num_elems_in_bins[valid_bins])
    indexes= np.arange(0,n_bins,1)
    indexes=indexes[valid_bins]
    values=quantized_sigma_values[valid_bins]

    return plot_loss_by_sigma(values, mean_loss_in_bins)

# Create and style traces

def plot_loss_by_sigma(values, mean_loss_in_bins):
    df=pd.DataFrame.from_dict(
                {"sigma": values, "loss": mean_loss_in_bins
                }
                )

    fig= px.line(df, x="sigma", y="loss",log_x=True,  markers=True, range_y=[0, 2])

    return fig


def print_cuda_memory():
    t = torch.cuda.get_device_properties(0).total_memory
    r = torch.cuda.memory_reserved(0)
    a = torch.cuda.memory_allocated(0)
    f = r-a  # free inside reservedk
    print("memrylog",t,r,a,f)


def plot_spectrogram(X, refr=None):
    X = X.squeeze(1)
    X = X.cpu().numpy()
    X = np.sqrt(X[:,:,:,0]**2 + X[:,:,:,1]**2)
    if refr == None:
        refr = np.max(np.abs(X))+1e-8
     
    S_db = 10*np.log10(np.abs(X)/refr)

    S_db = np.transpose(S_db, (0,2,1))
    S_db = np.flip(S_db, axis=1)

    for i in range(X.shape[0]): #iterate over batch size, shity way of ploting all the batched spectrograms
        o = S_db[i]
        if i == 0:
             res = o
        else:
             res = np.concatenate((res,o), axis=1)
      
    fig = px.imshow( res,  zmin=-20, zmax=10)

    fig.update_layout(coloraxis_showscale=False)

    return fig


def write_audio_file(x, sr, string: str, path='tmp/'):
    if not(os.path.exists(path)): 
        os.makedirs(path)
      
    path=path+string+".wav"
    x=x.flatten()
    x=x.unsqueeze(1)
    x=x.cpu().numpy()
    if np.abs(np.max(x))>=1:
        #normalize to avoid clipping
        x=x/np.abs(np.max(x))
    sf.write(path,x,sr)
    return path


def get_spectrogram_from_raw_audio(x, stft, refr=1):
    X=do_stft(x, win_size=stft.win_size, hop_size=stft.hop_size)
    X=X.permute(0,2,3,1)

    X=X.squeeze(1)
    #X=X.cpu().numpy()
    X=torch.sqrt(X[:,:,:,0]**2 + X[:,:,:,1]**2)

    #if refr==None:
    #    refr=np.max(np.abs(X))+1e-8
     
    S_db = 10*torch.log10(torch.abs(X)/refr)

    S_db=S_db.permute(0,2,1)
    #np.transpose(S_db, (0,2,1))
    S_db=torch.flip(S_db, [1])

    for i in range(X.shape[0]): #iterate over batch size, shity way of ploting all the batched spectrograms
        o=S_db[i]
        if i==0:
             res=o
        else:
             res=torch.cat((res,o), 1)
    return res


def plot_spectrogram_from_raw_audio(x, stft, refr=None ):
    #shape of input spectrogram:  (     ,T,F, )
    refr = 1
    x = x
    X = do_stft(x, win_size=stft.n_fft, hop_size=stft.hop_length)
    X = X.permute(0,2,3,1)
    return plot_spectrogram(X, refr)

