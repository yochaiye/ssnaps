import os
import csv


def read_csv(path):
    lines = []
    with open(path, 'r') as f:
        csv_reader = csv.DictReader(f)
        for l in csv_reader:
            lines.append(l)
    return lines, csv_reader.fieldnames


results_dir = ["/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/results/sir=0dB/daps_freq_new_schurn0/speech_prior_vox2_braven__noise_prior_dnsmos_daps/",
               "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/results/sir=5dB/daps_freq_new_schurn0/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"]
# results_dir = ["/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/results/sir=0dB/daps_freq_new_schurn0/speech_prior_vox2_braven__noise_prior_dnsmos_daps",
#                "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dns/results/sir=5dB/daps_freq_new_schurn0/speech_prior_vox2_braven__noise_prior_dnsmos_daps"]

avg_metrics_s1 = {}
avg_metrics_s2 = {}
num_mixtures = 0
for res_dir in results_dir:
    results_s1_path = os.path.join(res_dir, "results_s1.csv")
    results_s2_path = os.path.join(res_dir, "results_s2.csv")

    results_s1, fieldnames = read_csv(results_s1_path)
    results_s2, _ = read_csv(results_s2_path)
    num_mixtures += len(results_s1)

    for k in fieldnames:
        if k not in avg_metrics_s1:
            avg_metrics_s1[k] = 0
        if k not in avg_metrics_s2:
            avg_metrics_s2[k] = 0

    for i in range(len(results_s1)):
        for k in fieldnames:
            avg_metrics_s1[k] += float(results_s1[i][k])
            avg_metrics_s2[k] += float(results_s2[i][k])

for k in fieldnames:
    avg_metrics_s1[k] /= num_mixtures
    avg_metrics_s2[k] /= num_mixtures

for k in fieldnames:
    print(f"{k}: {(avg_metrics_s1[k] + avg_metrics_s2[k]) / 2: .2f}")
