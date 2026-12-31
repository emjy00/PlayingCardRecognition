"""Run a CardLab command with local identifiers filtered from console output."""
import subprocess
import sys
from privacy import redact

def run(*args):
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            print(redact(line), end="", flush=True)
        if process.wait():
            raise SystemExit(process.returncode)


if __name__ == "__main__":
    run(sys.executable, "-B", "-u", "src/desktop.py")
