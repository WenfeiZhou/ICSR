"""Fetch the pinned upstream model definition, or install a verified local copy."""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import SC_COMMIT, SC_SOURCE_HASH, UPSTREAM, check_sctransnet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local upstream model/SCTransNet.py")
    source = parser.parse_args().source
    if UPSTREAM.exists():
        check_sctransnet()
        print(UPSTREAM)
        return
    if source is None:
        url = f"https://raw.githubusercontent.com/xdFai/SCTransNet/{SC_COMMIT}/model/SCTransNet.py"
        with urllib.request.urlopen(url, timeout=30) as stream:
            content = stream.read()
    else:
        content = source.read_bytes()
    if hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() != SC_SOURCE_HASH:
        raise ValueError("The file does not match the pinned SCTransNet model.")
    UPSTREAM.parent.mkdir(parents=True, exist_ok=True)
    with UPSTREAM.open("xb") as stream:
        stream.write(content)
    print(UPSTREAM)


if __name__ == "__main__":
    main()
