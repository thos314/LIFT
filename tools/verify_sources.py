"""Verify every preserved file against the source-extraction SHA-256 record."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    records = json.loads((root / 'provenance/extracted_files.json').read_text())
    failures = []
    for record in records:
        path = root / record['path']
        if not path.is_file():
            failures.append(record['path'] + ': missing')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            failures.append(record['path'] + ': hash mismatch')
    if failures:
        raise SystemExit('\n'.join(failures))
    print(f'PASS: {len(records)} extracted files retain their recorded SHA-256.')


if __name__ == '__main__':
    main()
