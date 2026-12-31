# Test cases for python.yaml, checked by `semgrep --test lint/semgrep`.
# Each `ruleid:` line must be flagged and each `ok:` line must not be.
import os
import subprocess
from pathlib import Path

p = Path("x")

# ruleid: subprocess-shell-true
subprocess.run("ls -l", shell=True)
# ok: subprocess-shell-true
subprocess.run(["ls", "-l"], check=True)
# ruleid: subprocess-shell-true
os.system("ls")

# ruleid: no-eval-exec
eval("1 + 1")
# ruleid: no-eval-exec
exec("x = 1")

# ruleid: text-io-without-encoding
p.read_text()
# ok: text-io-without-encoding
p.read_text(encoding="utf-8")
# ruleid: text-io-without-encoding, generated-file-written-without-lf
p.write_text("data")
# ruleid: text-io-without-encoding
open("f.txt")
# ok: text-io-without-encoding
open("f.txt", encoding="utf-8")
# ok: text-io-without-encoding
open("f.bin", "rb")
