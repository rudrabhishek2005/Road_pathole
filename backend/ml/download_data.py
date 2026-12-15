"""Resilient dataset downloader for Road Damage Detection & Classification."""
import os
import time
import zipfile
import requests
from huggingface_hub import hf_hub_url

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)


def download_with_resume(url: str, dest_path: str, chunk_size: int = 1024 * 1024, max_retries: int = 20):
    """Download a file with HTTP Range resume and generous timeout."""
    tmp_path = dest_path + ".part"
    resolved_url = url
    for attempt in range(1, max_retries + 1):
        try:
            existing = os.path.getsize(tmp_path) if os.path.exists(tmp_path) else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with requests.get(resolved_url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
                resolved_url = r.url
                if r.status_code == 416:
                    # Already complete
                    break
                if r.status_code == 200 and existing > 0:
                    existing = 0
                r.raise_for_status()
                content_len = r.headers.get("Content-Length")
                total = existing + int(content_len) if content_len else None
                mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                if mode == "wb":
                    existing = 0
                with open(tmp_path, mode) as f:
                    downloaded = existing
                    last_print = time.time()
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if time.time() - last_print > 5:
                                pct = f"{100*downloaded/total:.1f}%" if total else f"{downloaded/1e6:.1f} MB"
                                print(f"  [{os.path.basename(dest_path)}] {downloaded/1e6:.1f} MB ({pct})", flush=True)
                                last_print = time.time()
                if total is None or downloaded >= total:
                    break
        except Exception as e:
            print(f"  Attempt {attempt}/{max_retries} interrupted: {e}", flush=True)
            time.sleep(min(5, attempt))
    else:
        raise RuntimeError(f"Failed to download {dest_path} after {max_retries} attempts")

    if os.path.exists(tmp_path):
        os.replace(tmp_path, dest_path)
    print(f"Completed: {dest_path} ({os.path.getsize(dest_path)/1e6:.2f} MB)")


def main():
    datasets = [
        ("Hanno100/RoadDamageDetection-Egypt", "RDD.v8i.yolov8.zip", "RDD.v8i.yolov8.zip"),
        ("Emanyaser/damage-road", "archive.zip", "damage_road.zip"),
    ]
    for repo, remote_fn, local_fn in datasets:
        dest = os.path.join(RAW_DIR, local_fn)
        if os.path.exists(dest) and zipfile.is_zipfile(dest):
            print(f"Already downloaded & valid zip: {dest}")
            continue
        url = hf_hub_url(repo_id=repo, filename=remote_fn, repo_type="dataset")
        print(f"Downloading {repo}/{remote_fn} -> {dest}")
        download_with_resume(url, dest)
        assert zipfile.is_zipfile(dest), f"Corrupt zip: {dest}"


if __name__ == "__main__":
    main()
