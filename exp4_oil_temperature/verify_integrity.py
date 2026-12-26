"""Check packaged files against manifest.json (standard library only)."""
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parent
manifest = json.loads((base/'manifest.json').read_text(encoding='utf-8'))
failures = []
for name, expected in manifest.items():
    path = base/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        failures.append(name)
if failures:
    raise SystemExit('Files missing or changed: ' + ', '.join(failures))
print(f'Integrity check passed: {len(manifest)} files.')
