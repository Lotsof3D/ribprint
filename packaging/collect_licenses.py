"""Gather the license texts of everything packed into the download into one file.
The libraries ribprint uses may be shared freely, but most ask that their license
text goes along. ribprint.spec runs this for every build and the app shows the
result under About."""
import importlib.metadata
import os
import sys
import sysconfig

NAMES = ("LICEN", "NOTICE", "COPYING")
SKIP = {"pip", "setuptools", "wheel", "pyinstaller", "pyinstaller-hooks-contrib"}       # used to install things, not packed in


def python_license():
    for folder in (sys.base_prefix, sysconfig.get_path("stdlib"), os.path.dirname(os.__file__)):
        for name in ("LICENSE.txt", "LICENSE"):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                with open(path, encoding="utf-8", errors="replace") as fh:
                    return fh.read()
    return "Python Software Foundation License: https://docs.python.org/3/license.html"


def collect(root):
    with open(os.path.join(root, "LICENSE"), encoding="utf-8") as fh:
        parts = [("ribprint", fh.read())]
    parts.append((f"Python {sys.version.split()[0]}", python_license()))
    with open(os.path.join(root, "packaging", "networks_license.txt"), encoding="utf-8") as fh:
        parts.append(("The networks that name the ribs, cartilage and spine (TotalSegmentator)", fh.read()))
    for d in sorted(importlib.metadata.distributions(), key=lambda d: d.name.lower()):
        if d.name.lower() in SKIP:
            continue
        texts = []
        for f in d.files or []:
            if any(n in f.name.upper() for n in NAMES) and not f.name.endswith((".py", ".pyc")):
                path = d.locate_file(f)
                if os.path.isfile(path):
                    with open(path, encoding="utf-8", errors="replace") as fh:
                        texts.append(fh.read().strip())
        if not texts:
            kind = d.metadata.get("License-Expression") or d.metadata.get("License") or "see its web page"
            texts = [f"License: {kind}\nhttps://pypi.org/project/{d.name}/"]
        parts.append((f"{d.name} {d.version}", "\n\n".join(dict.fromkeys(texts))))
    line = "=" * 72
    return "\n\n".join(f"{line}\n{name}\n{line}\n\n{text.strip()}" for name, text in parts) + "\n"


def write(root, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(collect(root))
    return path
