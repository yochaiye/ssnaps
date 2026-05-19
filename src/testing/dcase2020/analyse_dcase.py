import csv

pred_file = "/private/gannot-lab/gannot-lab2/datasets2/DCASE2020/TAU-urban-acoustic-scenes-2020-mobile-development/test_predictions_6s_subset/results.csv"
num_files = 0
correct = 0
with open(pred_file, "r") as f:
    reader = csv.DictReader(f)
    for row in reader:
        gt = row['filename'].split('-')[0]
        pred = row['prediction']
        num_files += 1
        if gt == pred:
            correct += 1
print(f"Accuracy: {100*correct/num_files:.2f}")