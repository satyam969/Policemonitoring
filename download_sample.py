import yt_dlp
import sys

def download_video():
    # URL for a video showing Indian traffic police 
    # Example: "Indian traffic police directing traffic"
    # Using direct YouTube URL
    query = "https://www.youtube.com/watch?v=Pwve72OV8DU"
    
    ydl_opts = {
        'format': 'best[ext=mp4]',
        'outtmpl': 'test_video.%(ext)s',
        'restrictfilenames': True,
        'match_filter': yt_dlp.utils.match_filter_func('duration < 180'),
        'noplaylist': True,
    }

    print("Downloading sample video...")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            ydl.download([query])
            print("Download completed: test_video.mp4")
        except Exception as e:
            print(f"Error downloading video: {e}")
            sys.exit(1)

if __name__ == "__main__":
    download_video()
