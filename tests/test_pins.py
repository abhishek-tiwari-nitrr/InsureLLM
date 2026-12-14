import re
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_modal_image_installs_the_locked_versions():
    """The cloud must run what was tested locally: every pin in modal_app.py equals uv.lock.
    After `uv lock --upgrade`, copy the new versions into modal_app.py. The lock holds torch
    twice (the CPU build for Linux laptops, `2.14.0+cpu`, and the PyPI build); the build
    label after "+" is ignored because Modal installs the CUDA build of the same version."""
    locked = defaultdict(set)
    for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]:
        locked[p["name"]].add(p["version"].split("+")[0])
    pins = re.findall(r'"([A-Za-z0-9_.-]+)==([^"]+)"', (ROOT / "modal_app.py").read_text())
    assert len(pins) >= 10
    for name, version in pins:
        assert version in locked[name.lower()], (name, version, locked[name.lower()])
