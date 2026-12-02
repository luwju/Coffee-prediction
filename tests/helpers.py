"""Shared helpers: run a pipeline script as a subprocess and check its outputs.

The tests do not re-implement any logic. Each one runs the module's own checking
script (or its fast, assertion-carrying steps) and confirms the outputs exist.
"""
import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_script(module, script, timeout=1800):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    proc = subprocess.run([sys.executable, "-u", os.path.join(ROOT, "src", module, script)],
                          cwd=ROOT, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)
    assert proc.returncode == 0, (
        f"{module}/{script} exited {proc.returncode}\n--- last output ---\n"
        + "\n".join((proc.stdout + proc.stderr).splitlines()[-25:]))
    return proc.stdout


def assert_outputs(paths, min_bytes=1000):
    for rel in paths:
        p = os.path.join(ROOT, rel)
        assert os.path.isfile(p), f"missing output {rel}"
        assert os.path.getsize(p) > min_bytes, f"{rel} is only {os.path.getsize(p)} bytes"


def md5(rel):
    return hashlib.md5(open(os.path.join(ROOT, rel), "rb").read()).hexdigest()
