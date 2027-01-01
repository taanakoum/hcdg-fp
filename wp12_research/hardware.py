"""Whether a GPU can be used now, asked in one way everywhere.

    python -B -m wp12_research.hardware [--seconds 20]     works the card for so long; exit code 1 and the reason if it is not sound
"""

import argparse
import subprocess
import sys
import time


def cuda_ready():
    """With the cards hidden (CUDA_VISIBLE_DEVICES empty) PyTorch 2.7 still answers is_available() with True, beside a count of zero; a run would
    then start and fail much later. Both answers have to agree."""
    import torch
    return torch.cuda.is_available() and torch.cuda.device_count() > 0


def of_the_node(error):
    """Does this error speak of the machine and not of the work: a full or broken card, a disk that is full or gone? Then the row goes back into the list. Taken
    for a failure of the row, one bad card would end every row that it touches, and everything that waits for them. A failed assertion on the card is the
    row's own."""
    import torch
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    text = str(error)
    if isinstance(error, OSError):
        return error.errno in (5, 28, 116, 122)  # input/output error, no space, stale handle, quota
    return isinstance(error, RuntimeError) and "device-side assert" not in text and any(w in text for w in ("CUDA error", "cuDNN error", "CUDA driver", "CUDNN_STATUS", "NVML", "No CUDA GPUs", "CUDA unknown error", "uncorrectable ECC"))


def faults():
    """What the driver says against this card: errors in its memory that it could not correct, or pages that wait to be taken out of use. A card that does not count
    them says nothing."""
    names = ("ecc.errors.uncorrected.volatile.total", "retired_pages.pending")
    out = []
    for n in names:  # one at a time: an old driver refuses the whole question for one word that it does not know
        try:
            got = subprocess.run(["nvidia-smi", f"--query-gpu={n}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return out
        if got.returncode == 0 and got.stdout.strip().splitlines()[:1] not in ([], ["0"], ["No"]) and got.stdout.strip()[:1] not in ("[", "N"):
            out.append(f"{n} = {got.stdout.strip()}")
    return out


def sound(seconds=20.0, share=0.5):
    """[what is wrong with the card]. A node of the older runs let a job begin and failed twenty minutes later (ruche-gpu16), so that there is a tensor on the card proves
    little. For `seconds` the card does what these models ask of it: thousands of small kernels, factorisations in double precision, and a large part of its
    memory written and read back. Everything is done twice and has to come out the same to the last bit."""
    import torch
    if not cuda_ready():
        return ["CUDA cannot be used"]
    bad = faults()
    try:
        g = torch.Generator("cuda").manual_seed(1)
        x = torch.randn(256, 16, 16, device="cuda", dtype=torch.float64, generator=g)
        big = torch.randn(4096, 4096, device="cuda", generator=g)

        def work():
            a = x @ x.transpose(-1, -2) + 16 * torch.eye(16, device="cuda", dtype=torch.float64)
            for _ in range(200):
                a = 0.5 * (a + torch.linalg.cholesky(a) @ torch.linalg.cholesky(a).transpose(-1, -2))
            return torch.stack([a.sum(), (big @ big).double().sum()])
        first, t = work(), time.time()
        if not bool(torch.isfinite(first).all()):
            bad.append("the card gives values that are not finite")
        free = torch.cuda.mem_get_info()[0]
        held = torch.arange(int(share * free) // 8, device="cuda")
        if int((held != torch.arange(len(held), device="cuda")).sum()):
            bad.append("the memory of the card does not keep what is written to it")
        del held
        torch.cuda.empty_cache()
        while not bad and time.time() - t < seconds:
            if not torch.equal(work(), first):
                bad.append("the same work gave another result")
    except RuntimeError as e:
        bad.append(f"{type(e).__name__}: {str(e)[:300]}")
    return bad


def main(argv=None):
    p = argparse.ArgumentParser(prog="wp12_research.hardware", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=20.0)
    a = p.parse_args(argv)
    bad = sound(a.seconds)
    import torch
    print("\n".join(bad) if bad else f"sound for {a.seconds:.0f} s: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
