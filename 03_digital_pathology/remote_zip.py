"""Inspect or extract selected members from a public ZIP with HTTP byte ranges."""
import argparse
import http.client
import io
from pathlib import Path
import re
import time
import urllib.request
import zipfile


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        response = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60)
        with response:
            match = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise RuntimeError("Server does not support byte ranges. Download the full archive instead.")
            self.size = int(match[1])
        self.cache = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        if self.position < 0:
            raise ValueError("Negative offset")
        return self.position

    def read(self, size=-1):
        size = self.size - self.position if size < 0 else min(size, self.size - self.position)
        pieces = []
        while size > 0:
            block = self.position // 1048576
            offset = self.position % 1048576
            if block not in self.cache:
                first = block * 1048576
                last = min(first + 1048575, self.size - 1)
                headers = {"Range": f"bytes={first}-{last}"}
                for attempt in range(4):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=60) as response:
                            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {first}-{last}/{self.size}":
                                raise RuntimeError("Range request failed")
                            data = response.read()
                            if len(data) != last - first + 1:
                                raise RuntimeError("Short range response")
                        break
                    except (OSError, RuntimeError, http.client.HTTPException):
                        if attempt == 3:
                            raise
                        time.sleep(2 ** attempt)
                if len(self.cache) >= 16:
                    self.cache.pop(next(iter(self.cache)))
                self.cache[block] = data
            piece = self.cache[block][offset:offset + size]
            pieces.append(piece)
            self.position += len(piece)
            size -= len(piece)
        return b"".join(pieces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--member", action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("inputs"))
    args = parser.parse_args()
    source = RemoteZip(args.archive) if args.archive.startswith("https://") else args.archive
    with zipfile.ZipFile(source) as archive:
        if args.list:
            print("\n".join(archive.namelist()))
        for member in args.member:
            target = args.output / Path(member).name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))
            print(target)


if __name__ == "__main__":
    main()
