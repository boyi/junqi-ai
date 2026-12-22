import hashlib
import json
import os
from pathlib import Path

import torch


def version():
    h = hashlib.sha256()
    root = Path(__file__).resolve().parents[2]
    for folder, pattern in [("junqi", "*.py"), ("engine/src", "*.rs")]:
        for f in sorted((root / folder).rglob(pattern)):
            h.update(str(f.relative_to(root)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def save(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def append(path, lines):
    with path.open("a", encoding="utf-8") as f:
        for row in lines:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)


def experiment(name):
    path = Path(name)
    return path if path.exists() else Path("experiments") / path


def records(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
