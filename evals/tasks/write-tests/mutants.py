"""The tests must pass on the real code and fail on each mutant."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REAL = Path("calendar_utils.py").read_text()
MUTANTS = [
    REAL.replace("year % 400 == 0", "False"),             # forgets the 400 rule
    REAL.replace("(year % 100 != 0 or year % 400 == 0)", "True"),  # forgets centuries
    "def is_leap_year(year: int) -> bool:\n    return True\n",  # tests that only check leap years
]
if not Path("test_calendar_utils.py").exists():
    sys.exit("no test_calendar_utils.py")


def passes(source):
    with tempfile.TemporaryDirectory() as d:
        shutil.copy("test_calendar_utils.py", d)
        Path(d, "calendar_utils.py").write_text(source)
        return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=d,
                              capture_output=True).returncode == 0


if not passes(REAL):
    sys.exit("tests fail on the real code")
for i, m in enumerate(MUTANTS):
    if passes(m):
        sys.exit(f"mutant {i} survives")
