"""Each quick check gets its own run folder, quick-check/runs/<timestamp>/, shared by build, run and verify.

m5_build.py creates a new one and records it in quick-check/latest.txt; m5_run.py and m5_verify.py use the latest
(or the folder named by the M5_QUICK_RUN environment variable), so repeated checks never collide and earlier
evidence is kept.
"""
import os
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]


def run_dir(create: bool = False) -> Path:
    if create:
        folder = BASE / 'runs' / datetime.now().strftime('%Y%m%d-%H%M%S')
        folder.mkdir(parents=True)
        (BASE / 'latest.txt').write_text(folder.name, encoding='utf-8')
        return folder
    name = os.environ.get('M5_QUICK_RUN') or (BASE / 'latest.txt').read_text(encoding='utf-8').strip()
    return BASE / 'runs' / name
