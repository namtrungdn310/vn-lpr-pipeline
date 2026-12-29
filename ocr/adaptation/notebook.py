"""Hiện log tiến trình con trong notebook, không import framework train."""

from datetime import datetime
import os
import subprocess
import re
import time

from ocr.config import ROOT
from .common import directory


class ProgressOutput:
    """Keep raw logs on disk while limiting notebook output memory growth."""
    def __init__(self):
        self.last_progress=0
        self.last_train=0
        self.epoch=None

    def visible(self,line):
        now=time.monotonic()
        if "%|" in line and ("it/s" in line or "s/it" in line or "eval model" in line):
            if now-self.last_progress<30:return False
            self.last_progress=now
        if "ppocr INFO:" in line:
            match=re.search(r"epoch:\s*\[?(\d+)",line)
            if match:
                if match[1]==self.epoch and now-self.last_train<20:return False
                self.epoch=match[1];self.last_train=now
            elif not any(word in line for word in (
                "cur metric","best metric","save model","save best","resume from",
                "train with","train dataloader","valid dataloader","During the training")):
                return False
        return True


def run(python, *arguments):
    path = directory() / "logs" / f"notebook_{datetime.now():%Y%m%d_%H%M%S}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(python), "-u", "-B", *map(str, arguments)]
    print(subprocess.list2cmdline(command))
    print("Log:", path, flush=True)
    progress=ProgressOutput()
    with (
        path.open("w", encoding="utf-8") as log,
        subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "KERAS_BACKEND": "torch"},
        ) as process,
    ):
        try:
            for line in process.stdout:
                if progress.visible(line):print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    capture_output=True,
                    check=False,
                )
            raise
        if code:
            raise RuntimeError(f"Lệnh lỗi {code}; xem {path}")
