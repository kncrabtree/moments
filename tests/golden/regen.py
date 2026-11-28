"""Regenerate the literature golden files. Run only for an intended output change."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import LITERATURE, literature_args  # noqa: E402

MOMENTS = HERE.parents[1] / 'moments.py'

for d, xyz, args, stem in LITERATURE:
    cmd = [sys.executable, str(MOMENTS), *literature_args(xyz, args, stem)]
    out = subprocess.run(cmd, cwd=HERE / d, check=True, capture_output=True, text=True).stdout
    (HERE / d / f'{stem}-output.txt').write_text(out)
    print(f'{d}/{stem}')
