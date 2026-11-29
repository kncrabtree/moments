"""The command line reports invalid input with a message and exit status 2, not a traceback."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_invalid_rotor_order_is_a_clean_error(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / 'moments.py'), str(ROOT / 'examples/acetaldehyde/acetaldehyde.xyz'),
                        '-r', '0,1,2,3', '-s', '-d', '-q'], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 2
    assert 'Traceback' not in r.stderr and 'must be the rotor atom bonded to the frame' in r.stderr
    assert r.stdout == ''


def test_invalid_rotor_in_a_batch_is_a_clean_error(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / 'moments.py'), str(ROOT / 'examples/acetaldehyde/acetaldehyde.xyz'),
                        '-r', '0,1,2,3', '-a', 'H', '-s', '-d', '-q'], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 2 and 'Traceback' not in r.stderr
