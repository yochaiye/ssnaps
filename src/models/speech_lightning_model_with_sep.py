import warnings
from functools import partial
import torch
from lightning import LightningModule
from ema_pytorch import EMA
import os
import soundfile as sf
import wandb
from src.sde.edm import EDM
from src.utils import log_audio_utils
from src.testing.samplers.unconditional import EulerHeunSampler
from src.testing.samplers.separation.dps import EulerHeunSamplerDPS
from src.testing.samplers.separation.daps.sampler import DAPS
from src.testing.samplers.separation.daps.forward_operator import get_operator
from src.testing.evaluate_model import separate_and_evaluate


class Diffusion(LightningModule):
    def __init__(
        self,
        network,
        visual_encoder,
        args: dict,
    ):
        """
        Create a new ScoreModel.
        """
        super().__init__()

        # Diffusion model
        self.net = network
        self.visual_encoder = visual_encoder
        if visual_encoder is not None:
            self.visual_encoder.to(self.device)
            self.visual_encoder.eval()
            self.visual_encoder.requires_grad_(False)
        
        try:
            ema_rate = args.ema.ema_rate
        except:
            ema_rate = args.exp.ema.ema_rate
        self.ema = EMA(self.net, beta=ema_rate, power=3/4, include_online_model=False, allow_different_devices=True)
        self._error_loading_ema = False

        self.sde = EDM(args.diffusion.sde_hp)
        self.uncond_sampler = EulerHeunSampler(self.ema, self.sde, args)
        self.uncond_sampler.T = 201
        daps_cfg = args.samplers.sep
        sampler_cfg = args.copy()
        sampler_cfg.diffusion.inference.sampling_params.T = daps_cfg.diffusion_scheduler_config.num_steps
        sampler_cfg.diffusion.inference.sampling_params.sde_hp.sigma_min = daps_cfg.diffusion_scheduler_config.sigma_min
        sampler_cfg.diffusion.inference.sampling_params.Schurn = 0
        self.sep_sampler = DAPS(daps_cfg.annealing_scheduler_config, 
                                sampler_cfg, 
                                daps_cfg.langevin.mcmc_sampler_config)
        self.operator = get_operator("mix_freq_loss")
        
        self.args = args
        # self.cfg_drop_prob = self.args.model.cfg_drop_prob

        self.save_hyperparameters(ignore=["no_wandb", "net", "visual_encoder"])

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-4)
        # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.99)
        # return [optimizer], [scheduler]
        return optimizer
    
    
    def forward(self, noisy_audio, steps):
        
        return 
    
    def get_visual_embeddings(self, video):
        """
        Get visual embeddings from the visual encoder
        Args:
            video (Tensor): (B,C,T,H,W) video tensor
        Returns:
            embedding (Tensor): (B, T, D) visual embeddings
        """
        if video is None:
            return
        with torch.no_grad():
            if self.args.model.video_encoder == "braven":
                # input video should have dimensions B, T, H, W
                embedding = self.visual_encoder(video.squeeze(1), None, return_feats="all")
                embedding = embedding.permute(1, 0, 3, 2)
        return embedding
    
    def training_step(self, batch, batch_idx):
        audio = batch["audio"].squeeze(1)
        noise = None
        
        # get visual embeddings
        vid_feat = self.get_visual_embeddings(batch.get("video", None))
        
        # apply the NN
        error, sigma = self.sde.loss_fn(self.net, audio, noise, vid_feat)
        loss = error.mean()

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_start(self):
        # self.trainer.val_dataloaders.seed(1)
        # self.rand_gen = torch.Generator(self.device).manual_seed(42)
        pass

    def validation_step(self, batch, batch_idx):
        """
        Sample some unconditional examples
        """
        print(f"validation on GPU {self.global_rank}")
        video = batch.get("video", None)
        if video is None:
            audio_len=self.args.data.audio_len
            shape = (self.args.data.num_val_audio, audio_len)
        else:
            video_len = video.size(2)
            audio_len = video_len * 640
            shape = (video.size(0), audio_len)
        
        # get visual embeddings
        vid_feat = self.get_visual_embeddings(video)

        # sample audio conditioned on video
        generated_audio = self.uncond_sampler.predict_unconditional(vid_feat, shape, self.device)
        generated_audio = generated_audio / 1.1 / generated_audio.abs().max(dim=-1, keepdim=True)[0]
        
        if self.global_rank == 0:
            filenames = batch.get("filename", None)
            if filenames is None:
                filenames = [f"audio_{i}" for i in range(1, generated_audio.size(0)+1)]
            self._log_audio(generated_audio, filenames=filenames)

        # Evaluate separation
        torch.set_grad_enabled(True)
        num_speakers = 2
        zeta = 0.6
        cfg_weight = 0.5
        clean = batch["audio"]
        sisdr_est, sisdr_mix = 0, 0
        pesq_est, pesq_mix = 0, 0
        estoi_est, estoi_mix = 0, 0
        num_mixtures = len(clean) // 2
        for i in range(num_mixtures):
            mixture = clean[2*i:2*i+2].sum(dim=0)
            vid_feat_i = vid_feat[2*i:2*i+2]
            clean_i = clean[2*i:2*i+2]
            # est, metrics = separate_and_evaluate(self.sep_sampler, vid_feat_i, mixture, num_speakers, zeta, cfg_weight, clean_i)
            est, metrics = separate_and_evaluate(self.sep_sampler, self.operator, self.ema, None, vid_feat_i, mixture, num_speakers, cfg_weight, clean_i)
            est = est.permute(1, 0, 2)
            if self.global_rank == 0:
                self._log_audio(mixture, [f"mix{i+1}"], check_if_exists=True)
                self._log_audio(clean_i, [f"mix{i+1}_clean{j+1}" for j in range(num_speakers)], check_if_exists=True)
                self._log_audio(est, [f"mix{i+1}_est{j+1}" for j in range(num_speakers)])
            sisdr_est += metrics["sisdr_est"]
            sisdr_mix += metrics["sisdr_mix"]
            pesq_est += metrics["pesq_est"]
            pesq_mix += metrics["pesq_mix"]
            estoi_est += metrics["estoi_est"]
            estoi_mix += metrics["estoi_mix"]
        sisdr_est /= num_mixtures
        sisdr_mix /= num_mixtures
        pesq_est /= num_mixtures
        pesq_mix /= num_mixtures
        estoi_est /= num_mixtures
        estoi_mix /= num_mixtures

        self.log_dict({"sisdr_mix": sisdr_mix, "pesq_mix": pesq_mix, "estoi_mix": estoi_mix,},
                        on_step=True, on_epoch=True)
        self.log_dict({"sisdr_est": sisdr_est, "pesq_est": pesq_est, "estoi_est": estoi_est,},
                        on_step=True, on_epoch=True)
        torch.set_grad_enabled(False)
        return
    
    def _log_audio(self, audio, filenames=None, check_if_exists=False):
        for i, s in enumerate(audio):
            audio_name = filenames[i] if filenames else f"no_video{i+1}"
            save_path = os.path.join(os.getcwd(), f"{audio_name}.wav")
            if check_if_exists and os.path.exists(save_path):
                continue
            try:
                sf.write(save_path, s.cpu().squeeze().numpy(), self.args.data.sample_rate)
            except:
                sf.write(save_path, s.cpu().squeeze().numpy(), self.args.exp.data.sample_rate)
            if self.logger:
                self.logger.log_audio(f"{audio_name}", [save_path], self.global_step)
    
    def _log_spec(self, res, string):
        """
        Logging after sampling
        Args:
            res (Tensor): (B,T) the sampled audio files to log
            string (str): some identifier
        """
        # log a figure with spectrograms
        spec_sample = log_audio_utils.plot_spectrogram_from_raw_audio(res, self.stft_params)
        wandb.log({"spec_sample_"+str(string): spec_sample}, step=self.global_step)

    
    def on_validation_epoch_end(self):
        # self.log('pesq', np.array(self.pesq).mean(), on_step=False, on_epoch=True, sync_dist=True)
        # self.log('si_sdr', np.array(self.si_sdr).mean(), on_step=False, on_epoch=True, sync_dist=True)
        # self.log('estoi', np.array(self.estoi).mean(), on_step=False, on_epoch=True, sync_dist=True)
        pass

    def optimizer_step(self, *args, **kwargs):
        # Method overridden so that the EMA params are updated after each optimizer step
        super().optimizer_step(*args, **kwargs)
        self.ema.update()

    # on_load_checkpoint / on_save_checkpoint needed for EMA storing/loading
    def on_load_checkpoint(self, checkpoint):
        ema = checkpoint.get('ema', None)
        if ema is not None:
            self.ema = ema
            self.ema.inplace_lerp = partial(self.ema.inplace_lerp.func, auto_move_device=True, coerce_dtype=False)
            self.ema.inplace_copy = partial(self.ema.inplace_copy.func, auto_move_device=True, coerce_dtype=False)
            self.uncond_sampler = EulerHeunSampler(self.ema, self.sde, self.args)
            self.uncond_sampler.T = 201
            self.sep_sampler = EulerHeunSamplerDPS(self.ema, self.sde, self.args)
            # self.ema.online_model[0].to(self.device)
            # self.ema.ema_model.to(self.device)
        else:
            self._error_loading_ema = True
            warnings.warn("EMA state_dict not found in checkpoint!")

    def on_save_checkpoint(self, checkpoint):
        checkpoint['ema'] = self.ema

    def test_step(self, batch, batch_idx):
        mixture = batch["audio"].sum(dim=1, keepdim=True)
        vis_feat = self.get_visual_embeddings(batch["video"])
        num_speakers = vis_feat.size(0)
        cfg_weight = 0
        est = self.sampler.separate(vis_feat, mixture, num_speakers, cfg_weight, self.device)
        metrics = 0
        return metrics