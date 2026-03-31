import urllib.request
import re

html = urllib.request.urlopen("https://www.youtube.com/results?search_query=ranjeet+singh+traffic+cop")
video_ids = re.findall(r"watch\?v=(\S{11})", html.read().decode())
print("Found video IDs:", video_ids[:5])
