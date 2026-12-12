"""Megatron external batches from cached C4, preserving per-document padding."""
import gzip
import json
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer


class LocalC4Batches:
    def __init__(self, root, tokenizer_path, split, rank, world_size, batch_size,
                 length=256, seed=42, shuffle_buffer=10000, skip_samples=0,
                 train_shards=374):
        self.files = sorted(Path(root).glob(f"c4-{split}.*.json.gz"))
        if split == "train":
            expected = [Path(root) / f"c4-train.{i:05d}-of-01024.json.gz" for i in range(train_shards)]
            if not all(path.is_file() for path in expected):
                raise ValueError("Missing selected C4 training shards; run scripts/download_data.py")
            self.files = expected
        if not self.files or len(self.files) < world_size:
            raise ValueError(f"Insufficient local C4 {split} shards")
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        if self.tokenizer.pad_token_id == self.tokenizer.eos_token_id:
            raise ValueError("Distinct PAD and EOS are required")
        self.split, self.rank, self.world_size = split, rank, world_size
        self.batch_size, self.length = batch_size, length
        self.seed, self.shuffle_buffer = seed, shuffle_buffer
        self.skip_samples = skip_samples

    def texts(self):
        epoch = 0
        while True:
            rng = random.Random(self.seed + epoch)
            files = self.files.copy()
            if self.split == "train":
                rng.shuffle(files)
            buffer = []
            for path in files[self.rank::self.world_size]:
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    for line in handle:
                        text = json.loads(line)["text"]
                        if len(buffer) < self.shuffle_buffer:
                            buffer.append(text)
                        else:
                            index = rng.randrange(len(buffer))
                            yield buffer[index]
                            buffer[index] = text
            rng.shuffle(buffer)
            yield from buffer
            epoch += 1

    def __iter__(self):
        texts = iter(self.texts())
        # Replay text selection, not tokenization, to recover the exact stream position.
        for _ in range(self.skip_samples):
            next(texts)
        pad = self.tokenizer.pad_token_id
        causal = torch.triu(torch.ones(self.length, self.length, dtype=torch.bool), diagonal=1)
        positions = torch.arange(self.length).expand(self.batch_size, -1)
        while True:
            batch = [next(texts) for _ in range(self.batch_size)]
            encoded = self.tokenizer(batch, max_length=self.length, truncation=True,
                                     padding="max_length", return_tensors="pt")
            tokens = encoded["input_ids"]
            labels = torch.cat((tokens[:, 1:], torch.full((self.batch_size, 1), pad)), dim=1)
            yield dict(tokens=tokens, labels=labels, loss_mask=labels.ne(pad).float(),
                       attention_mask=causal[None, None] | tokens[:, None, None, :].eq(pad),
                       position_ids=positions)
