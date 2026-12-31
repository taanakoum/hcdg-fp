"""Whether a GPU can be used now, asked in one way everywhere."""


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
