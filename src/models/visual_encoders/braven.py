import argparse

import torch
from .espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
import src.data.utils as avhubert_utils


def BRAVEn():
    args = {"a_upsample_ratio":  1,
            "adim":  1024,
            "aheads":  16,
            "cnn_module_kernel":  31,
            "ctc_type":  "warpctc",
            "ddim":  1024,
            "dheads":  16,
            "dlayers":  9,
            "drop_path":  0.1,
            "dropout_rate":  0.1,
            "dunits":  4096,
            "elayers":  24,
            "eunits":  4096,
            "ff_bn_pre":  True,
            "gamma_init":  0.1,
            "gamma_zero":  False,
            "idim":  512,
            "init_values":  0.1,
            "layerscale":  True,
            "lsm_weight":  0.1,
            "macaron_style":  False,
            "mask_init_type": None, 
            "mtlalpha":  0.1,
            "post_norm":  False,
            "rel_pos_type":  "latest",
            "relu_type":  "swish",
            "transformer_attn_dropout_rate":  0.1,
            "transformer_encoder_attn_layer_type":  "rel_mha",
            "transformer_frontend":  "conv3d",
            "transformer_input_layer":  "vanilla_linear",
            "transformer_length_normalized_loss":  False,
            "use_cnn_module":  False,
            "zero_triu":  False,}
    backbone_args = argparse.Namespace(**args)
    odim = 1049
    model = E2E(odim, backbone_args)
    print("Load pretrained model weights")
    pretrained_model_path = "/home/dsi/yochai_yemini/PhD/Year6/raven/ckpts/vsr_prelrs3vox2avs_large_ftlrs3vox2avs_selftrain_braven.pth"
    ckpt = torch.load(pretrained_model_path, map_location=lambda storage, loc: storage)
    model.load_state_dict(ckpt)

    video_transform = avhubert_utils.Compose([
        avhubert_utils.Normalize(0.0, 255.0),
        avhubert_utils.CenterCrop((88, 88)),
        avhubert_utils.Normalize(0.421, 0.165)])
    return model.encoder, video_transform