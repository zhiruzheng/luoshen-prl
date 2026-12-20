"""Check all supplied files after extraction. Only Python is required."""
from pathlib import Path
import hashlib
base=Path(__file__).resolve().parent
seen=set()
for line in (base/'SHA256SUMS').read_text(encoding='ascii').splitlines():
    digest,key=line.split('  ',1)
    if key in seen:raise ValueError('duplicate key '+key)
    seen.add(key)
    f=(base/key).resolve()
    if base not in f.parents or not f.is_file():raise FileNotFoundError(key)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=digest:raise ValueError('digest mismatch '+key)
print(len(seen),'file checksums passed.')
