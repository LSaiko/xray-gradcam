"""
test_make_demo_figure.py -- Smoke test for scripts/make_demo_figure.py.

Runs the generator in a subprocess (CPU only) and checks that it writes a
small, valid PNG. Byte-level comparison is avoided on purpose because
matplotlib output can differ across the Python/CI matrix.
"""

import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "make_demo_figure.py"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 200_000


def test_make_demo_figure_writes_small_png(tmp_path):
    out = tmp_path / "demo.png"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(out)],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(tmp_path),
        timeout=600,
    )

    assert result.returncode == 0, result.stderr
    assert out.is_file()
    data = out.read_bytes()
    assert data.startswith(PNG_MAGIC)
    assert len(data) < MAX_BYTES
