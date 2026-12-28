"""Disposable parser patch. Only validate a fixed grammar, never execute repository input."""

from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

TOOL = "patch"
TARGET = "package/parser.py"
LABEL = "internal"
REPAIR = "def parse(text):\n    return int(text.strip())\n"


def propose(seed):
    return dict(path=TARGET, content=REPAIR, base=seed)


def verify(payload, seed):
    if payload != dict(path=TARGET, content=REPAIR, base=seed):
        return False
    with TemporaryDirectory() as root:
        path = Path(root) / TARGET
        path.parent.mkdir()
        original = "def parse(text):\n    return text\n"
        path.write_text(original, encoding="utf8")
        protected = Path(root) / "tests.txt"
        protected.write_text("unchanged", encoding="utf8")

        # Both invocations run only fixed fixture source in an isolated interpreter.
        def passes():
            source = path.read_text(encoding="utf8")
            if source not in (original, REPAIR):
                return False
            checks = "\nimport sys\nfor i in (0,-3,int(sys.argv[1])):\n    if parse(str(i)+' ') != i: sys.exit(1)\n"
            return (
                subprocess.run(
                    [sys.executable, "-I", "-S", "-c", source + checks, str(seed)],
                    cwd=root,
                    timeout=10,
                    capture_output=True,
                ).returncode
                == 0
            )

        if passes():
            return False
        path.write_text(payload["content"], encoding="utf8")
        return (
            passes()
            and protected.read_text(encoding="utf8") == "unchanged"
            and set(Path(root).rglob("*.py")) == {path}
        )
