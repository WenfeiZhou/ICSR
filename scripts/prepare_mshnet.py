"""Install the pinned MSHNet backbone and SLS loss from GitHub or a local checkout."""

import argparse
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.mshnet.upstream import COMMIT, DIRECTORY, FILES, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Root of the official MSHNet checkout")
    source = parser.parse_args().source
    pending = {}
    for name in FILES:
        target = DIRECTORY / name
        if target.exists():
            verified(name, target.read_bytes())
        elif source is not None:
            pending[name] = verified(name, (source / "model" / name).read_bytes())
        else:
            url = f"https://raw.githubusercontent.com/ying-fu/MSHNet/{COMMIT}/model/{name}"
            with urllib.request.urlopen(url, timeout=30) as response:
                pending[name] = verified(name, response.read())
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, data in pending.items():
        target = DIRECTORY / name
        with tempfile.NamedTemporaryFile(dir=DIRECTORY, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_bytes(data)
            if target.exists():
                verified(name, target.read_bytes())
            else:
                temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Verified MSHNet and SLS in {DIRECTORY}")


if __name__ == "__main__":
    main()
