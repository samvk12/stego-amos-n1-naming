"""Read individual members of a large remote ZIP over HTTP range requests.

Only the central directory and the requested members are downloaded, so a
few AMOS cases can be fetched without downloading the full 22.6 GiB archive.
"""
import io
import urllib.request
import zipfile


class HTTPRangeFile(io.RawIOBase):
    """Minimal seekable, read-only file object backed by HTTP range requests."""

    def __init__(self, url, block=1 << 20):
        self.url = url
        self.pos = 0
        self.block = block
        self._cache = {}
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            if r.status != 206:
                raise OSError(f"Server does not support range requests (HTTP {r.status})")
            self.size = int(r.headers["Content-Range"].split("/")[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if len(data) == end - start:
                    return data
            except OSError:
                if attempt == 4:
                    raise
        raise OSError("Incomplete range response")

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n >= self.block:  # large reads (member payloads) go straight through
            data = self._fetch(self.pos, self.pos + n)
        else:  # small reads (headers, central directory) use a block cache
            bi = self.pos // self.block
            end_bi = (self.pos + n - 1) // self.block
            chunks = []
            for b in range(bi, end_bi + 1):
                if b not in self._cache:
                    lo = b * self.block
                    self._cache[b] = self._fetch(lo, min(self.size, lo + self.block))
                chunks.append(self._cache[b])
            buf = b"".join(chunks)
            off = self.pos - bi * self.block
            data = buf[off:off + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_remote_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=1 << 16))
