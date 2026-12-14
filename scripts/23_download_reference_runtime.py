"""Fetch the pinned TensorFlow Windows/Python 3.12 wheel with resumable ranges.

The archive must match the SHA-256 published by PyPI before it can be installed.
"""
import concurrent.futures
import hashlib
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://files.pythonhosted.org/packages/de/f6/17c141ab1bbdfb62c81badbc8bfc5917761a6df19ba895f7f066ecba716a/tensorflow-2.22.0-cp312-cp312-win_amd64.whl'
SIZE = 375016412
SHA256 = '80ac2e5d46afc33169f28a8a3529aff95e013ca6d122cd4b340c41a643ba3906'


def main():
    folder = ROOT / '.tools/tensorflow_wheel'
    folder.mkdir(parents=True, exist_ok=True)
    chunk_size = 4 * 1024 * 1024
    count = (SIZE + chunk_size - 1) // chunk_size
    def fetch(i):
        start = i * chunk_size
        end = min(SIZE, start + chunk_size) - 1
        path = folder / f'part_{i:03d}'
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        for attempt in range(4):
            try:
                response = requests.get(URL, headers={'Range': f'bytes={start}-{end}'}, timeout=(30, 120))
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != end - start + 1:
                    raise ValueError('Unexpected range response')
                temporary = path.with_suffix('.part')
                temporary.write_bytes(response.content)
                temporary.replace(path)
                return path
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(fetch, range(count)))
    wheel = folder / URL.rsplit('/', 1)[1]
    with wheel.open('wb') as output:
        for path in paths:
            with path.open('rb') as source:
                while data := source.read(1024 * 1024):
                    output.write(data)
    with wheel.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != SHA256:
        raise ValueError('TensorFlow wheel SHA-256 mismatch; do not install')
    print(f'Verified: {wheel}', flush=True)


if __name__ == '__main__':
    main()
