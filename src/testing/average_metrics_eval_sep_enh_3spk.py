import os
import csv


def read_csv(path):
    lines = []
    with open(path, 'r') as f:
        csv_reader = csv.DictReader(f)
        for l in csv_reader:
            lines.append(l)
    return lines, csv_reader.fieldnames


# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/3spk/vox2+dns/results/daps_freq_cfg_no_offscreen_schurn0/speech_prior_vox2_braven__noise_prior_dnsmos_daps"
results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/3spk/vox2+dns/results/daps_freq_cos_sim_ss/speech_prior_vox2_braven__noise_prior_dnsmos_daps"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/3spk/vox2+dns/results/daps_freq_cos_sim_ss_5/speech_prior_vox2_braven__noise_prior_dnsmos_daps"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/3spk/vox2+dns/results/ravss/"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/3spk/vox2+dcase/results/daps_freq_new_schurn0/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"
# results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/separation+enhancement/3spk/vox2+dcase/results/ravss/"
results_s1_path = os.path.join(results_dir, "results_s1.csv")
results_s2_path = os.path.join(results_dir, "results_s2.csv")
results_s3_path = os.path.join(results_dir, "results_s3.csv")

results_s1, fieldnames = read_csv(results_s1_path)
results_s2, _ = read_csv(results_s2_path)
results_s3, _ = read_csv(results_s3_path)
results_s1 = results_s1[:64]
results_s2 = results_s2[:64]
results_s3 = results_s3[:64]

avg_metrics_s1 = {}
avg_metrics_s2 = {}
avg_metrics_s3 = {}
for k in fieldnames:
    avg_metrics_s1[k] = 0
    avg_metrics_s2[k] = 0
    avg_metrics_s3[k] = 0

for i in range(len(results_s1)):
    for k in fieldnames:
        avg_metrics_s1[k] += float(results_s1[i][k])
        avg_metrics_s2[k] += float(results_s2[i][k])
        avg_metrics_s3[k] += float(results_s3[i][k])

for k in fieldnames:
    avg_metrics_s1[k] /= len(results_s1)
    avg_metrics_s2[k] /= len(results_s1)
    avg_metrics_s3[k] /= len(results_s1)

print('Metrics for first speaker')
for k in fieldnames:
    print(f"{k}: {avg_metrics_s1[k]: .2f}")

print('Metrics for second speaker')
for k in fieldnames:
    print(f"{k}: {avg_metrics_s2[k]: .2f}")

print('Metrics for third speaker')
for k in fieldnames:
    print(f"{k}: {avg_metrics_s3[k]: .2f}")

print("Averaged over all speakers")
for k in fieldnames:
    print(f"{k}: {(avg_metrics_s1[k] + avg_metrics_s2[k] + avg_metrics_s3[k]) / 3: .2f}")
