"""Complete the training queue, then compute aggregate results."""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    folder = Path(__file__).parent
    subprocess.run([sys.executable, "-u", str(folder / "matrix.py"), *sys.argv[1:]], check=True)
    subprocess.run([sys.executable, "-u", str(folder / "matrix_report.py")], check=True)
