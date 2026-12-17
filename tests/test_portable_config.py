import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_data_can_live_outside_the_repo(tmp_path):
    result = subprocess.run(
        [sys.executable, '-c', 'from config import settings; print(settings.KEYFRAME_ROOTS[0]); print(settings.VIDEO_ROOTS[0])'],
        cwd=ROOT / 'services/retrieval_app/backend', env=dict(os.environ, DATA_ROOT=str(tmp_path)), capture_output=True, text=True, check=True,
    )
    assert result.stdout.splitlines() == [str(tmp_path), str(tmp_path / 'output/video_faststart/batch1')]
