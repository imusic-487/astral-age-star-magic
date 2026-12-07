"""Entry point for the Astral Age Sprint competition.

Copies the sheet of stills (keyframes.jpg) to $MAKEFUN_OUTPUT_DIR/entry.png
(default /output), verifies the copy by reading it back and comparing
sha256 digests, and prints the path. Standard library only.
"""
import hashlib
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_verified(src, out):
    shutil.copyfile(src, out)
    if _sha256(src) != _sha256(out):
        raise OSError("copy verification failed: %s != %s" % (out, src))


def main():
    src = os.path.join(HERE, "keyframes.jpg")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    out = os.path.join(out_dir, "entry.png")
    try:
        os.makedirs(out_dir, exist_ok=True)
        _copy_verified(src, out)
    except OSError:
        out_dir = os.path.join(HERE, "output")
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, "entry.png")
        _copy_verified(src, out)
    print(out)


if __name__ == "__main__":
    main()
