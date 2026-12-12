"""Native Megatron public entry points and deterministic external C4 data."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['MEGATRON_ROOT'])
sys.path.insert(0, str(ROOT))
import megatron.training as public_training
from megatron.core import parallel_state
from megatron.core.optimizer.emerging_optimizers import _EMERGING_OPTIMIZERS
from megatron.training import get_args, training
from training.moe.data import LocalC4Batches


def data_provider(_):
    args = get_args()
    rank, world = parallel_state.get_data_parallel_rank(), parallel_state.get_data_parallel_world_size()
    if args.consumed_train_samples % world or args.consumed_valid_samples % world:
        raise ValueError('Resume requires the same data-parallel world size')
    root = os.environ['LOCAL_C4_ROOT']
    options = dict(length=args.seq_length, seed=args.seed,
                   shuffle_buffer=int(os.environ.get('SHUFFLE_BUFFER', '10000')),
                   train_shards=int(os.environ.get('C4_TRAIN_SHARDS', '374')))
    train = LocalC4Batches(root, args.tokenizer_model, 'train', rank, world,
                          args.micro_batch_size, skip_samples=args.consumed_train_samples // world, **options)
    valid = LocalC4Batches(root, args.tokenizer_model, 'validation', rank, world,
                          args.eval_micro_batch_size, skip_samples=args.consumed_valid_samples // world, **options)
    if rank == 0:
        manifest = dict(train_shards=[str(p) for p in train.files], validation_shards=[str(p) for p in valid.files],
                        packing=False, seed=args.seed, data_parallel_size=world,
                        consumed_train_samples=args.consumed_train_samples,
                        resume='Deterministic text replay; same DP, seed, shards and preprocessing required')
        Path(os.environ['RUN_ROOT'], 'data_manifest.json').write_text(json.dumps(manifest, indent=2))
    return iter(train), iter(valid), None


data_provider.is_distributed = True
