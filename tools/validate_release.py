"""CPU-only syntax, integrity and paired-launcher checks; never start training."""
import ast
import difflib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def dry_command(recipe, case, output):
    env = dict(os.environ, DRY_RUN='1', LOCAL_C4_ROOT='/path/to/c4/en',
               T5_TOKENIZER='/path/to/t5-base', TOKENIZER_MODEL='/path/to/qwen3',
               OUTPUT_ROOT=output, MATRIX_LR='0.002' if recipe == 'llama350' else
               {'llama130': '.016', 'llama13b': '.005', 'qwen3': '.004', 'moe1b': '.003'}[recipe],
               ADAM_LR='0.0006' if recipe == 'llama350' else
               {'llama130': '.0032', 'llama13b': '.0008', 'qwen3': '.0008', 'moe1b': '.0005'}[recipe])
    for name in ('RUN_ROOT', 'TRAIN_ITERS', 'WARMUP_ITERS', 'MICRO_BATCH_SIZE',
                 'GLOBAL_BATCH_SIZE', 'SEQ_LENGTH', 'SMOKE', 'ENABLE_PULLBACK'):
        env.pop(name, None)
    result = subprocess.run(['bash', str(ROOT / f'scripts/run_{recipe}.sh'), case],
                            env=env, capture_output=True, text=True, check=True)
    lines = [line for line in result.stdout.splitlines() if '-m torch.distributed.run' in line]
    if len(lines) != 1:
        raise AssertionError(result.stdout + result.stderr)
    return shlex.split(lines[0])


def main():
    subprocess.run(['python', str(ROOT / 'tools/verify_sources.py')], check=True)
    python_paths = [*ROOT.joinpath('pullback').rglob('*.py'),
                    *ROOT.joinpath('training').rglob('*.py'),
                    *ROOT.joinpath('tests').rglob('*.py'),
                    *ROOT.joinpath('tools').rglob('*.py')]
    for path in python_paths:
        ast.parse(path.read_text(), filename=str(path))
    scripts = sorted(ROOT.joinpath('scripts').glob('*.sh'))
    for script in scripts:
        subprocess.run(['bash', '-n', str(script)], check=True)
    checked = []
    with tempfile.TemporaryDirectory(prefix='pullback_release_dryrun_') as output:
        for recipe in ('llama130', 'llama350', 'llama13b', 'qwen3', 'moe1b'):
            baseline = dry_command(recipe, 'baseline', output)
            pullback = dry_command(recipe, 'pullback', output)
            normalize = lambda args: [x.replace(f'{recipe}_baseline', f'{recipe}_CASE').replace(
                f'{recipe}_pullback', f'{recipe}_CASE') for x in args]
            assert normalize(baseline) == normalize(pullback), recipe
            for flag in ('--weight-decay', '--muon-momentum', '--muon-num-ns-steps'):
                expected = {'--weight-decay': '0.1', '--muon-momentum': '0.95',
                            '--muon-num-ns-steps': '5'}[flag]
                assert baseline[baseline.index(flag) + 1] == expected
            assert '--bf16' in baseline and '--muon-nesterov' in baseline
            for arg in baseline:
                if arg.endswith('.py'):
                    path = Path(arg)
                    if not path.is_absolute():
                        path = ROOT / 'training' / path
                    assert path.is_file(), arg
            checked.append(recipe)
    for recipe in checked:
        original = (ROOT / f'provenance/original_launchers/{recipe}.sh').read_text()
        current = (ROOT / f'scripts/run_{recipe}.sh').read_text()
        patch = ''.join(difflib.unified_diff(original.splitlines(True), current.splitlines(True),
                        fromfile=f'original/{recipe}.sh', tofile=f'scripts/run_{recipe}.sh'))
        # Only the review-copy launcher audit is regenerated, never source code.
        (ROOT / f'provenance/launcher_{recipe}.patch').write_text(patch)
    report = dict(source_integrity='passed', parsed_project_python_files=len(python_paths),
                  shell_syntax_files=len(scripts), dry_run_pairs=checked,
                  gpu_training_launched=False)
    (ROOT / 'provenance/static_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
