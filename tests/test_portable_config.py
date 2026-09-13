import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_keyframes_and_hls_can_use_external_data_directory(tmp_path):
    env = dict(os.environ, PIPELINE_G_ROOT=str(tmp_path / 'frames'), HLS_ROOT=str(tmp_path / 'hls'))
    result = subprocess.run(
        [sys.executable, '-c', 'from config import settings; print(settings.PIPELINE_G_ROOT); print(settings.HLS_ROOT)'],
        cwd=ROOT / 'services/retrieval_app/backend', env=env, capture_output=True, text=True, check=True,
    )
    assert result.stdout.splitlines() == [str(tmp_path / 'frames'), str(tmp_path / 'hls')]
