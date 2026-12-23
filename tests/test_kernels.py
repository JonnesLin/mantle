# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""The checks of tests/gpu/check_kernels.py without a GPU: the kernels' own source, executed by pretend_triton.py. (In a process of its
own: pretend_triton takes the place of the installed triton.)"""
import subprocess
import sys

from lab import ROOT


def run(*args):
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "gpu" / "check_kernels.py"), "--emulate", *args], capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr


def test_the_kernels():
    code, said = run()
    assert code == 0 and said.count("\nok ") == 15, said


def test_the_interpreter_is_strict():
    """What it is there to notice, one kernel each."""
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import pretend_triton
pretend_triton.install()
import torch, triton
import triton.language as tl

@triton.jit
def copy(dst, src, n, SHIFT: tl.constexpr, MASK: tl.constexpr, BLOCK: tl.constexpr):
    at = tl.program_id(0) * SHIFT + tl.arange(0, BLOCK)
    mask = at < n
    if MASK:
        x = tl.load(src + at, mask=mask, other=0.0)
    else:
        x = tl.load(src + at, mask=at < 5)
    tl.store(dst + at, x * 1.0, mask=mask | (tl.program_id(0) > 5))

def attempt(name, **k):
    src, dst = torch.arange(10.0).to(torch.bfloat16), torch.zeros(10, dtype=torch.bfloat16)
    try:
        copy[(k.pop("grid", 3),)](dst, src, 10, **k)
        print(name, "fine" if torch.equal(src, dst) else "wrong")
    except (AssertionError, TypeError) as e:
        print(name, e)

attempt("right", SHIFT=4, MASK=True, BLOCK=4)
attempt("overlap", SHIFT=3, MASK=True, BLOCK=4)
attempt("tile", SHIFT=3, MASK=True, BLOCK=3)
attempt("outside", SHIFT=4, MASK=True, BLOCK=4, grid=7)
attempt("missing", SHIFT=4, MASK=True)
attempt("holes", SHIFT=4, MASK=False, BLOCK=4)
"""
    said = subprocess.run([sys.executable, "-c", script, str(ROOT / "tests")], capture_output=True, text=True)
    lines = dict(x.split(" ", 1) for x in said.stdout.splitlines())
    assert lines["right"] == "fine", said
    for name, words in (("overlap", "two programs"), ("tile", "a tile of 3"), ("outside", "outside the tensor"), ("missing", "BLOCK"), ("holes", "NaN is stored")):
        assert words in lines[name], lines
