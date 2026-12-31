"""Build the tester with disposable work files and filtered diagnostics."""

import sys
import tempfile


sys.path.insert(0, "src")
from privacy import redact
from filtered_console import run


if __name__ == "__main__":
    try:
        run("uv", "pip", "install", "--quiet", "--python", sys.executable, "pyinstaller==6.22.3")
        print("Building CardLab...", flush=True)
        with tempfile.TemporaryDirectory() as work:
            run(sys.executable, "-B", "-m", "PyInstaller", "--log-level", "ERROR",
                "--workpath", work, "--distpath", "dist/Windows", "--noconfirm", "CardLab.spec")
        run(sys.executable, "-B", "package_tester.py")
    except OSError as exc:
        sys.exit(redact(exc))
