import os
import csv


def parse_csv(root_dir, csv_filename, min_duration):
    video_filenames = []        

    # Open CSV file for reading
    with open(csv_filename, 'r') as csvfile:
        csv_reader = csv.DictReader(csvfile, delimiter='\t')

        # Iterate through each row in the CSV file
        for row in csv_reader:
            duration = int(row['num_frames']) / 25
            video_path = os.path.join(root_dir, "videos", row['video']) + ".mp4"
            if duration >= min_duration:
                video_filenames.append(video_path)
    return video_filenames

root_dir = "/dsi/gannot-lab2/datasets2/LRS3/"
# csv_filname = "datamodule/split_files/LRS3/test.csv"
csv_filname = "datamodule/split_files/LRS3/pretrain_trainval.csv"
min_duration = 3*0.5+2
videos = parse_csv(root_dir, csv_filname, min_duration)