import os
import csv


def read_csv(path):
    lines = []
    with open(path, 'r') as f:
        csv_reader = csv.DictReader(f)
        for l in csv_reader:
            lines.append(l)
    return lines, csv_reader.fieldnames


# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/2spk/vox2+dns/results/daps_freq_offscreen/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/2spk/vox2+dns/results/daps_freq/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"
results_dir1 = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/2spk/vox2+dns/results/daps_freq_offscreen_optimised_schurn0/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"
results_dir2 = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/2spk/vox2+dns/results/daps_freq_offscreen/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"
results_s1_path_opt = os.path.join(results_dir1, "results_s1.csv")
results_s2_path_opt = os.path.join(results_dir1, "results_s2.csv")
results_s1_path = os.path.join(results_dir2, "results_s1.csv")
results_s2_path = os.path.join(results_dir2, "results_s2.csv")

results_s1_opt, fieldnames = read_csv(results_s1_path_opt)
results_s2_opt, _ = read_csv(results_s2_path_opt)
results_s1, fieldnames = read_csv(results_s1_path)
results_s2, _ = read_csv(results_s2_path)
# results_s1 = results_s1[:401]
# results_s2 = results_s2[:401]

avg_metrics_s1 = {}
avg_metrics_s2 = {}
for k in fieldnames:
    avg_metrics_s1[k] = 0
    avg_metrics_s2[k] = 0

for i in range(len(results_s1)):
    if float(results_s1[i]['sisdr_est']) + float(results_s2[i]['sisdr_est']) < float(results_s1_opt[i]['sisdr_est']) + float(results_s2_opt[i]['sisdr_est']):
        for k in fieldnames:
            avg_metrics_s1[k] += float(results_s1_opt[i][k])
            avg_metrics_s2[k] += float(results_s2_opt[i][k])
    else:
        for k in fieldnames:
            avg_metrics_s1[k] += float(results_s1[i][k])
            avg_metrics_s2[k] += float(results_s2[i][k])

for k in fieldnames:
    avg_metrics_s1[k] /= len(results_s1)
    avg_metrics_s2[k] /= len(results_s1)

for k in fieldnames:
    print(f"{k}: {(avg_metrics_s1[k] + avg_metrics_s2[k]) / 2: .2f}")
