import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('script', sorted((ROOT / 'examples').glob('*.sh')))
def test_shell_syntax(script):
    subprocess.run(['bash', '-n', str(script)], check=True)


def command(script, case, tmp_path):
    env = dict(os.environ)
    for key in ('RUN_ROOT', 'MATRIX_LR', 'ADAM_LR', 'TRAIN_ITERS', 'WARMUP_ITERS',
                'SMOKE', 'GLOBAL_BATCH_SIZE', 'MICRO_BATCH_SIZE', 'SEQ_LENGTH', 'EP_SIZE'):
        env.pop(key, None)
    env.update(DRY_RUN='1', LOCAL_C4_ROOT='/path/to/c4', T5_TOKENIZER='/path/to/t5',
               TOKENIZER_MODEL='/path/to/qwen3', OUTPUT_ROOT=str(tmp_path),
               MEGATRON_ROOT=str(tmp_path / 'Megatron-LM'))
    result = subprocess.run(['bash', str(script), case], env=env,
                            check=True, capture_output=True, text=True)
    lines = [line for line in result.stdout.splitlines() if '-m torch.distributed.run' in line]
    assert len(lines) == 1, result.stdout
    return shlex.split(lines[0])


@pytest.mark.parametrize('name', ['llama_130m', 'llama_350m', 'llama_1_3b', 'qwen3_0_6b', 'moe'])
def test_paired_training_commands(name, tmp_path):
    script = ROOT / 'examples' / (name + '.sh')
    baseline = command(script, 'baseline', tmp_path)
    intervention = command(script, 'lift', tmp_path)
    assert [x.replace('_baseline', '_CASE') for x in baseline] == [
        x.replace('_lift', '_CASE') for x in intervention]
    for arg in intervention:
        if arg.endswith('.py'):
            path = Path(arg)
            if not path.is_absolute():
                path = ROOT / 'training' / path
            assert path.is_file(), arg
    assert '--bf16' in intervention
    assert intervention[intervention.index('--weight-decay') + 1] == '0.1'


def test_smoke_needs_no_data(tmp_path):
    args = command(ROOT / 'examples/smoke.sh', 'lift', tmp_path)
    assert '--mock-data' in args
    assert args[args.index('--train-iters') + 1] == '5'


def test_python_override_also_selects_build_interpreter():
    result = subprocess.run(['bash', '-c',
        'source "$1"; python3 -c "import sys; print(sys.executable)"',
        'bash', str(ROOT / 'scripts/env.sh')],
        env=dict(os.environ, PYTHON_BIN=sys.executable, DRY_RUN='1', MEGATRON_ROOT='/path/to/Megatron-LM'),
        capture_output=True, text=True, check=True)
    assert Path(result.stdout.strip()).resolve() == Path(sys.executable).resolve()
