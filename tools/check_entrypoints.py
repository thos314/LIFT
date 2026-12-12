"""Import and parse --help for release entrypoints, with GPUs hidden."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = [
        'training/train_llama130_baseline.py',
        'training/llama350/train_llama130_baseline.py',
        'training/llama13b_baseline_1027/train.py',
        'training/qwen3_06b_baseline_6b_1013/train_llama130_baseline.py',
        'training/moe1b/code/train.py',
    ]
    pythonpath = os.pathsep.join(map(str, [ROOT / 'training', ROOT,
        ROOT / 'vendor/Megatron-LM', ROOT / 'vendor/Emerging-Optimizers']))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', MEGATRON_ROOT=str(ROOT / 'vendor/Megatron-LM'),
               PYTHONPATH=pythonpath, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    results = {}
    for path in paths:
        result = subprocess.run([sys.executable, str(ROOT / path), '--help'],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise SystemExit(path + '\n' + result.stderr[-6000:])
        assert '--muon-num-ns-steps' in result.stdout, path
        results[path] = 'import and CLI help passed; no GPU training'
        print('PASS:', path, flush=True)
    (ROOT / 'provenance/entrypoint_validation.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
