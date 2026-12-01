"""
Download YouTube comments for Urban Company home-service review videos into a RAG-ready CSV.
Requires: pip install yt-dlp
Usage: python3 fetch_youtube_comments.py
"""

import csv
import json
import subprocess
from pathlib import Path

VIDEO_URLS = [
    "https://www.youtube.com/watch?v=KOYoiZG5_3E",  # Urban Company AC Service Vs Nobroker AC Service
    "https://www.youtube.com/watch?v=5keFiKbo_Zo",  # Urban Company AC Service Worth It??
    "https://www.youtube.com/watch?v=VkByeCJqwmU",  # Urban Company Split AC Deep Clean Service Review
    "https://www.youtube.com/watch?v=oP3mJ7M4zwM",  # Urban Company AC Service Review | All Doubts Cleared
    "https://www.youtube.com/watch?v=peZlg74hAWg",  # Urban Company AC Service 2024 | Advance Foamjet
    "https://www.youtube.com/watch?v=VhE6Df0uOK4",  # I Tried India's Most Expensive AC Cleaning Service
]

TMP_DIR = Path("yt_comments_raw")
TMP_DIR.mkdir(exist_ok=True)
OUT_CSV = Path("urban_company_youtube_comments.csv")


def main() -> None:
    for url in VIDEO_URLS:
        subprocess.run(
            [
                "yt-dlp",
                "--skip-download",
                "--write-comments",
                "--no-warnings",
                "-o",
                str(TMP_DIR / "%(id)s"),
                url,
            ],
            check=False,
        )

    rows = []
    for info_file in sorted(TMP_DIR.glob("*.info.json")):
        data = json.loads(info_file.read_text(encoding="utf-8"))
        video_id = data.get("id", "")
        title = data.get("title", "")
        video_url = data.get("webpage_url", f"https://www.youtube.com/watch?v={video_id}")
        for c in data.get("comments", []) or []:
            rows.append(
                {
                    "source": "YouTube",
                    "video_id": video_id,
                    "video_title": title,
                    "url": video_url,
                    "author": c.get("author", ""),
                    "likes": c.get("like_count", 0),
                    "is_reply": bool(c.get("parent", "root") != "root"),
                    "comment_text": (c.get("text") or "").replace("\n", " ").strip(),
                }
            )

    fieldnames = ["source", "video_id", "video_title", "url", "author", "likes", "is_reply", "comment_text"]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} YouTube comments to {OUT_CSV}")


if __name__ == "__main__":
    main()