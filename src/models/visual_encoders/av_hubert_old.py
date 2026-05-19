import sys
import torch

def prepare_avhubert():
    avhubert_paths = ["/home/dsi/yochai_yemini/PhD/Year6/av_hubert",
                     "/home/dsi/yochai_yemini/PhD/Year6/av_hubert/avhubert", 
                     "/home/dsi/yochai_yemini/PhD/Year6/av_hubert/fairseq"]
    for path in reversed(avhubert_paths):
        sys.path.insert(0, path) 
    sys.argv = [__file__, "dummy"]
    import fairseq
    import utils as avhubert_utils
    from avhubert import hubert_pretraining, hubert

    ckpt_path = "/home/dsi/yochai_yemini/PhD/Year6/av_hubert/data/self_large_vox_433h.pt"
    models, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([ckpt_path])
    if hasattr(models[0], 'decoder'):
        print(f"AV-HuBERT checkpoint: fine-tuned")
        model = models[0].encoder.w2v_model
    else:
        print(f"AV-HuBERT checkpoint: pre-trained w/o fine-tuning")
    model.cuda()
    model.eval()
    for param in model.parameters():
        param.requires_grad = False

    transform = avhubert_utils.Compose([
        avhubert_utils.Normalize(0.0, 255.0),
        avhubert_utils.CenterCrop((task.cfg.image_crop_size, task.cfg.image_crop_size)),
        avhubert_utils.Normalize(task.cfg.image_mean, task.cfg.image_std)])
    
    sys.path.remove("/home/dsi/yochai_yemini/PhD/Year6/av_hubert")
    sys.path.remove("/home/dsi/yochai_yemini/PhD/Year6/av_hubert/avhubert")
    sys.path.remove("/home/dsi/yochai_yemini/PhD/Year6/av_hubert/fairseq")
    
    return model, transform