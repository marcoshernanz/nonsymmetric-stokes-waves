"""The proof of a zero at a single point.

Runs the proof of nsw/verify_point.py, whose result records the SHA-256 checksums of every program file that the
proof uses and the description of the compiled matrix product (the checksum of nsw/kernel.c, the compiler and its
options).  paper/make_tables.py compares the checksums with the current programs.

Usage:
  python -m nsw.prove_point point.npz N out.json
"""
import sys

from .verify_point import prove


def main(path, N, out):
    res = prove(path, N, out)
    assert "prove_point.py" in res["code_sha256"] and "compiler" in res["kernel_build"]
    return res


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
