from hashlib import sha256
from pathlib import Path

root = Path(__file__).resolve().parent
for line in (root / 'inputs.sha256').read_text().splitlines():
    expected, name = line.split('  ', 1)
    if sha256((root / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected input: {name}')
    print(name, 'OK')
