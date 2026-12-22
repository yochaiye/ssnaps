import csv
import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

import pyrootutils
from glob import glob

import os

pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/pyrootutils
# ------------------------------------------------------------------------------------ #

# grid_search_dir = "grid_search_enhance/daps_freq_new_noise_model_dcase/speech_prior_vox2_braven__noise_prior_dnsmos_daps"
grid_search_dir = "grid_search_sep_enhance/2spk/audio_only/speech_prior_vox2_braven__noise_prior_dnsmos_daps"
# grid_search_dir = "grid_search_sep_enhance/3spk/daps_freq_offscreen/speech_prior_vox2_braven__noise_prior_dnsmos_daps"
# grid_search_dir = "/home/dsi/yochai_yemini/PhD/Year6/av_dps_separation/grid_search_sep_enhance/2spk/daps_freq_new_noise_model/speech_prior_vox2_braven__noise_prior_dnsmos_daps"
# grid_search_dir = "grid_search_sep_enhance/dps/speech_prior_vox2_braven__noise_prior_wham_res_block=2"
grid_search_per_mixture = glob(os.path.join(grid_search_dir, "*.csv"))
num_files = len(grid_search_per_mixture)
dataframes = []
for i, mixture in enumerate(grid_search_per_mixture):
    # if "yeVz0rtXCmw_00001" in mixture:
    #     continue
    df = pd.read_csv(mixture, delimiter="\t", index_col=False)
    if i == 0:
        average_metrics = df.copy() / num_files
    else:
        average_metrics = average_metrics.add(df / num_files, fill_value=0)
# print(average_metrics.drop(columns=["sisdr_mix", "pesq_mix", "estoi_mix"]).sort_values(by='sisdr_est', ascending=False))
# average_metrics.drop(columns=["rho", "mcmc_lr", "tau", "Schurn", "sigma_min_ode"], axis=1, inplace=True)
average_metrics.drop(columns=["sisdr_mix", "pesq_mix", "stoi_mix", "Schurn"], axis=1, inplace=True)
# Set the option to display all rows
# pd.set_option('display.max_rows', None)

average_metrics = average_metrics.sort_values(by='sisdr_est', ascending=False)
average_metrics['sisdr_est'] = average_metrics['sisdr_est'].round(2)
print(average_metrics.to_string(index=False))

# Optionally, reset the option to its default if needed later
pd.reset_option('display.max_rows')

    
