from yt_dlp import YoutubeDL
import os

def download_audio_excerpt(video_id, start_time, class_name, dst_dir_root):
    dst_dir = os.path.join(dst_dir_root, class_name)
    os.makedirs(dst_dir, exist_ok=True)

    output_path = os.path.join(dst_dir, f"{video_id}_{start_time}")

    if os.path.isfile(output_path):
        return

    video_url = f"https://www.youtube.com/watch?v={video_id}"

    ydl_opts = {
        'quiet': True,
        'format': 'bestaudio/best',
        'outtmpl': output_path,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            # 'preferredquality': '192',
        }],
        # "--ffmpeg-location": "~/miniconda3/bin/ffmpeg",
        "--ffmpeg-location": "~/miniconda3/envs/main/bin/ffmpeg",
        'noplaylist': True,
        'nocheckcertificate': True,
        'ignoreerrors': True,
        'postprocessor_args': ['-ar', str(16000)],
        'external_downloader':'ffmpeg',
        'external_downloader_args':['-ss', str(start_time), '-t', str(10), '-loglevel', 'quiet']
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])
    except Exception as e:
        print(f"[yt-dlp ERROR] Skipping {video_url}: {e}")

download_audio_excerpt("3pzjQmHoZB0", 330, "test_class", f"{os.getcwd()}")