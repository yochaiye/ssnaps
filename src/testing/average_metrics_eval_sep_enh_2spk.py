import os
import csv

import numpy as np


def read_csv(path):
    lines = []
    with open(path, 'r') as f:
        csv_reader = csv.DictReader(f)
        for l in csv_reader:
            lines.append(l)
    return lines, csv_reader.fieldnames


results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/2spk/vox2+dcase/results/ravss/"
results_s1_path = os.path.join(results_dir, "results_s1.csv")
results_s2_path = os.path.join(results_dir, "results_s2.csv")

results_s1, fieldnames = read_csv(results_s1_path)
results_s2, _ = read_csv(results_s2_path)

avg_metrics_s1 = {}
avg_metrics_s2 = {}
metrics_s1 = {}
metrics_s2 = {}
metrics = {}
for k in fieldnames:
    avg_metrics_s1[k] = 0
    avg_metrics_s2[k] = 0
    metrics_s1[k] = []
    metrics_s2[k] = []
    metrics[k] = []
    

for i in range(len(results_s1)):
    for k in fieldnames:
        avg_metrics_s1[k] += float(results_s1[i][k])
        avg_metrics_s2[k] += float(results_s2[i][k])
        metrics_s1[k].append(float(results_s1[i][k]))
        metrics_s2[k].append(float(results_s2[i][k]))
        metrics[k].extend([float(results_s1[i][k]), float(results_s2[i][k])])

for k in fieldnames:
    avg_metrics_s1[k] /= len(results_s1)
    avg_metrics_s2[k] /= len(results_s1)


print('Metrics for first speaker')
for k in fieldnames:
    # print(f"{k}: {avg_metrics_s1[k]: .2f}")
    print(f"{k}: {np.mean(metrics_s1[k]): .2f}\u00B1{np.std(metrics_s1[k]):.2f}")

print('Metrics for second speaker')
for k in fieldnames:
    # print(f"{k}: {avg_metrics_s2[k]: .2f}")
    print(f"{k}: {np.mean(metrics_s2[k]): .2f}\u00B1{np.std(metrics_s2[k]):.2f}")

# print("Averaged over all speakers")
# for k in fieldnames:
#     print(f"{k}: {(avg_metrics_s1[k] + avg_metrics_s2[k]) / 2: .2f}")

# for k in fieldnames:
#     print(f"{k}: {np.mean(metrics[k]): .2f}\u00B1{np.std(metrics[k]):.2f}")
