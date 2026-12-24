"""Download the PhysioNet files with the pipeline's own MD5-verified code, without a database.

python -m sepsis_mining.download
"""

from collections import Counter

from sepsis_mining.paths import RAW
from sepsis_pipeline.extract.download import sync_files
from sepsis_pipeline.extract.http import make_client
from sepsis_pipeline.extract.manifest import build_manifest, write_manifest_parquet
from sepsis_pipeline.extract.s3_listing import EXPECTED_COUNTS, list_remote_files

BASE_URL = "https://physionet-open.s3.amazonaws.com"
PREFIX = "challenge-2019/1.0.0/training/"
WORKERS = 16


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    done = 0

    def progress(_result) -> None:
        nonlocal done
        done += 1
        if done % 5000 == 0:
            print(f"{done} files", flush=True)

    with make_client(WORKERS) as client:
        remote = list_remote_files(client, BASE_URL, PREFIX)
        print(f"{len(remote)} files, {sum(r.size for r in remote) / 1e6:.0f} MB", flush=True)
        results = sync_files(client, BASE_URL, remote, RAW, WORKERS, progress)
    write_manifest_parquet(build_manifest(results, RAW), RAW / "manifest.parquet")
    print(dict(Counter(str(r.status) for r in results)))
    counts = Counter(r.source_set for r in remote)
    if dict(counts) != EXPECTED_COUNTS or any(r.md5 is None for r in results):
        raise SystemExit(f"incomplete download: {dict(counts)}")


if __name__ == "__main__":
    main()
