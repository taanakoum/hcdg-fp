"""A TEST DOUBLE for the text encoder: the same kind of network as Qwen3 with random weights, two small blocks and words that are hashed. It says nothing about any text."""
import re
import zlib

import torch
from torch import nn

from wp13_evidence import encoders

BLOCKS = 2


class Words:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return dict(input_ids=[1 + zlib.crc32(w.encode()) % 996 for w in re.findall(r"\w+|[^\w\s]", text)])


class TinyQwen(encoders.Qwen):
    def __init__(self, spec, dtype=None):
        nn.Module.__init__(self)
        from transformers import AutoModel, Qwen3Config
        self.tokenizer = Words()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            self.net = AutoModel.from_config(Qwen3Config(vocab_size=997, hidden_size=spec.dim, intermediate_size=64, num_hidden_layers=BLOCKS, num_attention_heads=8, num_key_value_heads=4, head_dim=16)).float()


class TinyTokens(encoders.Tokens):
    def __init__(self, spec):
        self.tokenizer = Words()
