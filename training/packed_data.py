"""Deterministic EOS-separated packing from local cached C4 documents."""
from itertools import islice
import os

import torch

from training.qwen3_data import LocalC4Batches


class LocalC4PackedBatches(LocalC4Batches):
    def __init__(self, *args, skip_samples=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.skip_samples = skip_samples
        if self.tokenizer.eos_token_id is None:
            raise ValueError('Packing requires an EOS token')

    def token_chunks(self):
        documents = iter(self.texts())
        while True:
            texts = list(islice(documents, 32))
            if not texts:
                return
            encoded = self.tokenizer(texts, add_special_tokens=False,
                                     truncation=False, verbose=False)['input_ids']
            yield [token for ids in encoded for token in (*ids, self.tokenizer.eos_token_id)]

    def __iter__(self):
        chunks = iter(self.token_chunks())
        buffer, offset = [], 0
        # Replay the deterministic CPU token stream on resume; no data is downloaded.
        remaining_skip = self.skip_samples * self.length
        while remaining_skip:
            chunk = next(chunks)
            if len(chunk) <= remaining_skip:
                remaining_skip -= len(chunk)
            else:
                buffer = chunk[remaining_skip:]
                remaining_skip = 0
        causal = torch.triu(torch.ones(self.length, self.length, dtype=torch.bool), diagonal=1)
        positions = torch.arange(self.length).expand(self.batch_size, -1)
        stride = self.batch_size * self.length
        while True:
            while len(buffer) - offset < stride + 1:
                buffer.extend(next(chunks))
            tokens = torch.tensor(buffer[offset:offset + stride + 1], dtype=torch.long)
            windows = tokens.unfold(0, self.length + 1, self.length)
            yield dict(tokens=windows[:, :-1].contiguous(), labels=windows[:, 1:].contiguous(),
                       loss_mask=torch.ones(self.batch_size, self.length),
                       attention_mask=None if os.environ.get('FLASH_ATTENTION') == '1' else causal[None, None],
                       position_ids=positions)
            offset += stride
            if offset >= 65536:
                buffer = buffer[offset:]
                offset = 0
