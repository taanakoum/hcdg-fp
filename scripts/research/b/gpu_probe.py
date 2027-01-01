"""Does this GPU compute, and does it keep computing? A node that answers one small question can still break under load (`ruche-gpu16`, 8 December 2026), so this asks for a while.

    python -B -m scripts.research.b.gpu_probe [--seconds 20] [--share 0.7] [--device cuda]

Fills a share of the memory with a pattern and reads it back, then repeats one product and one gradient and compares every answer with the first one, bit by bit. Exit 0: sound. Exit 1: not,
with the reason in the last line. `--share 0` leaves the memory alone, for a GPU on which fits are running.
"""

import argparse
import os
import subprocess
import sys
import time

import torch

BLOCK = 2 ** 28  # numbers of one byte in a block of the pattern


def errors(text):
    """Memory errors that the driver has counted and could not correct, from `nvidia-smi --query-gpu=ecc...`. A card that does not count says [N/A]"""
    return sum(int(v) for line in text.splitlines() for v in line.replace(",", " ").split() if v.isdigit())


def counted(device):
    """None if the driver does not answer: then the card is not there any more"""
    ask = ["nvidia-smi", "--query-gpu=ecc.errors.uncorrected.volatile.total", "--format=csv,noheader"]
    try:
        r = subprocess.run(ask, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return errors(r.stdout) if r.returncode == 0 else None


def occupied(free, total):
    """A job gets a whole card. If much of it is taken before the job has started, something was left behind there, and no fit would find the room that it was promised"""
    return f"{(total - free) / 2 ** 30:.0f} of {total / 2 ** 30:.0f} GB are in use by somebody else" if free < 0.8 * total else None


def memory(device, share, free):
    """Writes a pattern into a share of the free memory and reads it back"""
    blocks = [torch.full((BLOCK,), (37 * i + 11) % 251, dtype=torch.uint8, device=device) for i in range(int(share * free // BLOCK))]
    for i, b in enumerate(blocks):
        if not bool((b == (37 * i + 11) % 251).all()):
            return f"block {i} of {len(blocks)} came back changed"
    return None


def answers(device, seconds, size=2048, clock=time.time, work=None):
    """The same work again and again. work() -> tensor; default: a product and the gradient of a small network"""
    made = torch.Generator().manual_seed(0)
    a, x = torch.randn(size, size, generator=made).to(device), torch.randn(256, 512, generator=made).to(device)
    w = torch.randn(512, 512, generator=made).to(device).requires_grad_()

    def both():
        loss = torch.nn.functional.gelu(x @ w).square().mean()
        return torch.cat([(a @ a).flatten()[:: size + 1], torch.autograd.grad(loss, w)[0].flatten()])
    work, n, end, first = work or both, 0, clock() + seconds, None
    while True:
        y, n = work(), n + 1
        if not bool(torch.isfinite(y).all()):
            return f"answer {n} is not finite"
        if first is None:
            first = y.clone()
        elif not torch.equal(y, first):
            return f"answer {n} differs from the first one"
        if clock() >= end:
            return None


def probe(device, seconds, share):
    """Reason why this GPU must not be used, or None"""
    cuda = device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        return "no CUDA device"
    try:
        before = counted(device) if cuda else 0
        if before is None:
            return "nvidia-smi does not answer"
        if share > 0:
            free, total = torch.cuda.mem_get_info() if cuda else (2 ** 29, 2 ** 29)
            bad = occupied(free, total) or memory(device, share, free)
            if bad:
                return bad
        bad = answers(device, seconds, 2048 if cuda else 128)
        if bad:
            return bad
        after = counted(device) if cuda else 0
        return "nvidia-smi does not answer" if after is None else f"{after - before} new memory errors" if after > before else None
    except RuntimeError as e:  # every error of the driver is one, lack of memory too: on a GPU that is ours alone there has to be room
        return f"{type(e).__name__}: {str(e).splitlines()[0]}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--share", type=float, default=0.7)
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # without it the library refuses to promise equal answers, and a sound card would look broken
    torch.use_deterministic_algorithms(True)
    bad = probe(a.device, a.seconds, a.share)
    print("the GPU is sound" if bad is None else f"the GPU is NOT sound: {bad}")
    return int(bad is not None)


if __name__ == "__main__":
    sys.exit(main())
