"""Run inside the virtual environment AFTER the tests pass: python make_lock.py"""
import subprocess, sys
frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
with open("requirements.lock", "w") as f:
    f.write(f"# Python {sys.version.split()[0]}\n--extra-index-url https://download.pytorch.org/whl/cpu\n{frozen}")
print("wrote requirements.lock")
