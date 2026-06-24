#!/usr/bin/env python3
"""Download the Forest Service Oregon camera-trap set from LILA.

Run on the machine that will hold the data; the images are tens of gigabytes. The
script resolves current URLs from LILA's master table, downloads the COCO Camera
Traps metadata, then downloads images (skipping any already on disk) and records any
that fail instead of stopping the run. For very large pulls, azcopy or
gsutil is faster, so the script also prints the image base URL to use with those.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import random
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from camera_trap_id.dataset import load_coco
from camera_trap_id.lila import (
    LILA_TABLE_URL,
    find_dataset,
    image_url,
    parse_lila_table,
    resolve_dataset,
)
from camera_trap_id.logsetup import setup_logging

_log = logging.getLogger("camera_trap_id")
_REQUEST_HEADERS = {"User-Agent": "Mozilla/5.0 (camera-trap-id)"}


def _urlopen(url: str):
    # A per-read timeout so a stalled connection fails (and gets retried) instead of
    # hanging a worker forever during an unattended run.
    request = urllib.request.Request(url, headers=_REQUEST_HEADERS)
    return urllib.request.urlopen(request, timeout=60)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with _urlopen(url) as response, open(tmp, "wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)
    except BaseException:  # incl. KeyboardInterrupt: drop the partial download, then re-raise
        tmp.unlink(missing_ok=True)  # do not leave a partial .part behind on failure
        raise


def _fmt_eta(seconds: float) -> str:
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def fetch_metadata(dest_dir: Path, keyword: str) -> Path:
    with _urlopen(LILA_TABLE_URL) as response:
        table = parse_lila_table(response.read().decode("utf-8"))
    urls = resolve_dataset(find_dataset(table, keyword))
    _log.info("dataset:    %s", urls.name)
    _log.info("metadata:   %s", urls.metadata_url)
    _log.info("image base: %s", urls.image_base_url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = dest_dir / Path(urls.metadata_url).name
    _download(urls.metadata_url, metadata_path)
    if metadata_path.suffix == ".zip":
        with zipfile.ZipFile(metadata_path) as zf:
            names = zf.namelist()
            zf.extractall(dest_dir)
        json_names = [
            n
            for n in names
            if n.endswith(".json")
            and not n.startswith("__MACOSX/")
            and not Path(n).name.startswith("._")
        ]
        if not json_names:
            raise SystemExit(f"error: no .json metadata file inside {metadata_path}")
        metadata_path = dest_dir / json_names[0]
    (dest_dir / "image_base_url.txt").write_text(urls.image_base_url + "\n")
    return metadata_path


def download_images(
    metadata_path: Path,
    image_base_url: str,
    images_dir: Path,
    workers: int,
    limit: int | None = None,
    sample: int | None = None,
    seed: int = 0,
) -> list[str]:
    files = [img["file_name"] for img in load_coco(metadata_path).get("images", [])]
    if sample is not None and sample < len(files):
        files = random.Random(seed).sample(files, sample)
    elif limit:
        files = files[:limit]
    todo = [f for f in files if not (images_dir / f).exists()]
    present = len(files) - len(todo)
    _log.info(
        "images: %d total, %d to download, %d already present", len(files), len(todo), present
    )
    failures: list[str] = []
    total = len(todo)
    start = time.monotonic()
    last_print = 0.0

    def one(rel: str) -> tuple[str, bool]:
        # A few attempts so a transient network blip does not leave a hole overnight.
        for attempt in range(3):
            try:
                _download(image_url(image_base_url, rel), images_dir / rel)
                return rel, True
            except Exception:  # one bad file should not stop the run
                if attempt < 2:
                    time.sleep(2)
        return rel, False

    # Keep only a bounded number of downloads in flight, so memory stays flat no
    # matter how many images there are. Submitting all ~100k tasks at once is what
    # risks an out-of-memory kill on a large run.
    queue = iter(todo)
    in_flight = set()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rel in itertools.islice(queue, workers * 4):
            in_flight.add(pool.submit(one, rel))
        while in_flight:
            finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in finished:
                rel, ok = future.result()
                done += 1
                if not ok:
                    failures.append(rel)
                now = time.monotonic()
                if now - last_print >= 1.0 or done == total:
                    last_print = now
                    elapsed = now - start
                    rate = done / elapsed if elapsed else 0.0
                    eta = (total - done) / rate if rate else 0.0
                    pct = 100.0 * done / total if total else 100.0
                    sys.stdout.write(
                        f"\r  {done}/{total} ({pct:.1f}%)  {rate:.1f} img/s  "
                        f"ETA {_fmt_eta(eta)}  {len(failures)} failed   "
                    )
                    sys.stdout.flush()
            for rel in itertools.islice(queue, len(finished)):
                in_flight.add(pool.submit(one, rel))
    sys.stdout.write("\n")
    if failures:
        failures_log = images_dir.parent / "download_failures.txt"
        failures_log.write_text("\n".join(failures) + "\n")
        _log.warning("%d downloads failed; wrote %s", len(failures), failures_log)
    _log.info("done: %d downloaded, %d failed", done - len(failures), len(failures))
    return failures


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Download the Oregon set from LILA.")
    parser.add_argument("--dest", default="data/oregon", help="destination directory")
    parser.add_argument("--keyword", default="oregon", help="LILA dataset name keyword")
    parser.add_argument("--metadata-only", action="store_true", help="download metadata only")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="first N images, for a quick test")
    parser.add_argument("--sample", type=int, default=None, help="random N images across the set")
    parser.add_argument("--seed", type=int, default=0, help="seed for --sample")
    args = parser.parse_args()

    dest = Path(args.dest)
    metadata_path = fetch_metadata(dest, args.keyword)
    _log.info("metadata saved to %s", metadata_path)
    image_base_url = (dest / "image_base_url.txt").read_text().strip()
    if args.metadata_only:
        _log.info("metadata only; skipping images")
        _log.info("for a faster bulk pull, point azcopy or gsutil at: %s", image_base_url)
        return
    download_images(
        metadata_path,
        image_base_url,
        dest / "images",
        args.workers,
        args.limit,
        args.sample,
        args.seed,
    )


if __name__ == "__main__":
    main()
