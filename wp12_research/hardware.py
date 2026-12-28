"""Whether a GPU can be used now, asked in one way everywhere."""


def cuda_ready():
    """With the cards hidden (CUDA_VISIBLE_DEVICES empty) PyTorch 2.7 still answers is_available() with True, beside a count of zero; a run would
    then start and fail much later. Both answers have to agree."""
    import torch
    return torch.cuda.is_available() and torch.cuda.device_count() > 0
