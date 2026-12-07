"""Files used from the authors' MSHNet repository."""

from hashlib import sha256
from pathlib import Path

COMMIT = "46cdfd46802629da51f70124662af7335be74b56"
DIRECTORY = Path(__file__).resolve().parent / "_upstream"
FILES = {
    "MSHNet.py": "2cb87bbc2c8cd6d7053df9ffb4c0ea7f01acf65c4d1750dd93ac639a94e44c0e",
    "loss.py": "e55d00915a7933176a504f20a53b859e11aac7236c6449d9cb8ef56f5822d495",
}


def verified(name, data):
    data = data.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"{name} differs from the pinned MSHNet source.")
    return data


def ready():
    for name in FILES:
        path = DIRECTORY / name
        if not path.is_file():
            return False
        verified(name, path.read_bytes())
    return True
