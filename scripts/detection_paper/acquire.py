"""Stream the author's public VNLP archive to D:, with a SHA-256 receipt."""
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

BASE = Path(r'D:\training\vn-lpr-pipeline\runs\yolo_paper_20261208')
ARCHIVE = BASE / 'sources/VNLP_detection.zip'
EXPECTED = 'f9da66c4cb443375ff40be140628ccfb3dc35f22755d82e341299e05b07a4a21'
SIZE = 3702468346
FILE_ID = '1sNmk3U15qkw2xIJ58BmvDrbqLohBmZZY'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    pending.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


class DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__(); self.action = None; self.fields = {}
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'form' and attrs.get('id') == 'download-form':
            self.action = attrs.get('action')
        if tag == 'input' and attrs.get('type') == 'hidden':
            self.fields[attrs['name']] = attrs.get('value', '')


def run():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists():
        if ARCHIVE.stat().st_size != SIZE or sha(ARCHIVE) != EXPECTED:
            raise ValueError('Existing raw archive does not match the frozen OCR source')
        return ARCHIVE
    url = 'https://drive.google.com/uc?' + urllib.parse.urlencode({'export': 'download', 'id': FILE_ID})
    with urllib.request.urlopen(url, timeout=60) as response:
        form = DownloadForm(); form.feed(response.read(1024**2).decode())
    if form.action != 'https://drive.usercontent.google.com/download' or form.fields.get('id') != FILE_ID:
        raise ValueError('Public Drive download form changed')
    url = form.action + '?' + urllib.parse.urlencode(form.fields)
    part = ARCHIVE.with_suffix('.zip.partial')
    # Retry streams from zero. Never append a 200 response to a partial archive.
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=120) as response, part.open('wb') as stream:
        if 'text/html' in response.headers.get('Content-Type', ''):
            raise ValueError('Drive returned HTML rather than the public ZIP')
        done = 0; last = 0
        while block := response.read(4 * 1024**2):
            stream.write(block); done += len(block)
            if time.time() - last >= 3:
                save(BASE / 'acquisition.json', {'status': 'downloading', 'bytes': done, 'total': SIZE,
                    'progress_percent': round(100 * done / SIZE, 2), 'updated': time.time()})
                last = time.time()
    actual = sha(part)
    if done != SIZE or actual != EXPECTED:
        raise ValueError(f'Public archive differs from frozen source: bytes={done}, sha={actual}')
    part.replace(ARCHIVE)
    save(BASE / 'acquisition.json', {'status': 'complete', 'bytes': done, 'sha256': actual,
        'source_url': 'https://github.com/fict-labs/VNLP', 'drive_id': FILE_ID, 'progress_percent': 100,
        'path': str(ARCHIVE), 'updated': time.time()})
    return ARCHIVE


if __name__ == '__main__':
    try:
        print(run(), flush=True)
    except Exception as error:
        save(BASE / 'acquisition.json', {'status': 'failed', 'error': repr(error), 'updated': time.time()})
        raise
