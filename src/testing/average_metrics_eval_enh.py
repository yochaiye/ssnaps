import os
import csv


def read_csv(path):
    lines = []
    with open(path, 'r') as f:
        csv_reader = csv.DictReader(f)
        for l in csv_reader:
            lines.append(l)
    return lines, csv_reader.fieldnames


results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/enhancement/vox2+dns/results/daps_freqcross_corr/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/enhancement/vox2+dns/results/daps_freq/speech_prior_vox2_braven__noise_prior_dnsmos_daps_last/"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/enhancement/vox2+dns/results/flowavse/"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/enhancement/vox2+dcase/results/ravss/"
results_path = os.path.join(results_dir, "results.csv")

results, fieldnames = read_csv(results_path)
results = results[:78]

avg_metrics = {}
for k in fieldnames:
    avg_metrics[k] = 0

for i in range(len(results)):
    for k in fieldnames:
        avg_metrics[k] += float(results[i][k])

for k in fieldnames:
    avg_metrics[k] /= len(results)


for k in fieldnames:
    print(f"{k}: {avg_metrics[k]: .2f}")
