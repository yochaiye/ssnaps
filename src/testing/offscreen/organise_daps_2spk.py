import os
import csv
import shutil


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


best_results_dir = "/private/gannot-lab/gannot-lab1/users/yochai_yemini/av_dps_separation/test_files/off_screen/2spk/vox2+dns/results/daps_freq_best/speech_prior_vox2_braven__noise_prior_dnsmos_daps/"
results_filename1 = os.path.join(best_results_dir, "results_s1.csv")
results_filename2 = os.path.join(best_results_dir, "results_s2.csv")
best_results_dir = os.path.join(best_results_dir, 'separated_files')
with open(results_filename1, 'w') as f1, open(results_filename2, 'w') as f2:
    writer1 = csv.DictWriter(f1, fieldnames=fieldnames)
    writer2 = csv.DictWriter(f2, fieldnames=fieldnames)
    writer1.writeheader()
    writer2.writeheader()
    for i in range(len(results_s1)):
        mix_dir = os.path.join(best_results_dir, f'mix_{i+1}')
        os.makedirs(mix_dir, exist_ok=True)
        speaker1_dict = {}
        speaker2_dict = {}
        if float(results_s1[i]['sisdr_est']) + float(results_s2[i]['sisdr_est']) < float(results_s1_opt[i]['sisdr_est']) + float(results_s2_opt[i]['sisdr_est']):
            for j in range(2):
                shutil.copyfile(os.path.join(results_dir1, 'separated_files', f'mix_{i+1}',f'est{j+1}.wav'), 
                                os.path.join(mix_dir, f'est{j+1}.wav'))
            for k in fieldnames:
                avg_metrics_s1[k] += float(results_s1_opt[i][k])
                avg_metrics_s2[k] += float(results_s2_opt[i][k])
                speaker1_dict[k] = float(results_s1_opt[i][k])
                speaker2_dict[k] = float(results_s2_opt[i][k])
            for j, (writer, f, spk_dict) in enumerate(zip([writer1, writer2], [f1, f2], [speaker1_dict, speaker2_dict])):
                writer.writerow({
                    "sisdr_est": f"{spk_dict['sisdr_est']: .2f}",
                    "pesq_est": f"{spk_dict['pesq_est']: .2f}",
                    "estoi_est": f"{spk_dict['estoi_est']: .2f}",
                    "sisdr_mix": f"{spk_dict['sisdr_mix']: .2f}",
                    "pesq_mix": f"{spk_dict['pesq_mix']: .2f}",
                    "estoi_mix": f"{spk_dict['estoi_mix']: .2f}",
                })
                f.flush()
        else:
            for j in range(2):
                shutil.copyfile(os.path.join(results_dir2, 'separated_files', f'mix_{i+1}',f'est{j+1}.wav'), 
                                os.path.join(mix_dir, f'est{j+1}.wav'))
            for k in fieldnames:
                avg_metrics_s1[k] += float(results_s1[i][k])
                avg_metrics_s2[k] += float(results_s2[i][k])
                speaker1_dict[k] = float(results_s1[i][k])
                speaker2_dict[k] = float(results_s2[i][k])
            for j, (writer, f, spk_dict) in enumerate(zip([writer1, writer2], [f1, f2], [speaker1_dict, speaker2_dict])):
                writer.writerow({
                    "sisdr_est": f"{spk_dict['sisdr_est']: .2f}",
                    "pesq_est": f"{spk_dict['pesq_est']: .2f}",
                    "estoi_est": f"{spk_dict['estoi_est']: .2f}",
                    "sisdr_mix": f"{spk_dict['sisdr_mix']: .2f}",
                    "pesq_mix": f"{spk_dict['pesq_mix']: .2f}",
                    "estoi_mix": f"{spk_dict['estoi_mix']: .2f}",
                })
                f.flush()

for k in fieldnames:
    avg_metrics_s1[k] /= len(results_s1)
    avg_metrics_s2[k] /= len(results_s1)

for k in fieldnames:
    print(f"{k}: {(avg_metrics_s1[k] + avg_metrics_s2[k]) / 2: .2f}")
