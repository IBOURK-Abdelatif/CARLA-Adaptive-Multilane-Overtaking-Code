"""Run implementation unit tests without historical records or CARLA."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join(str(path) for path in (
    ROOT / "src", ROOT / "src/legacy_reference_multi_overtake_scenario"))
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s",
                str(ROOT / "src/tests"), "-p", "test_*.py", "-v"],
               cwd=str(ROOT), env=env, check=True)
