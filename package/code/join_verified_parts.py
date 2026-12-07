"""Join the checksum-verified two-volume UniqueShip ZIP before normalization."""
from pathlib import Path
import shutil
ROOT=Path(__file__).parent
part0=ROOT/'allclass_5hours.z01'; part1=ROOT/'allclass_5hours.zip'
out=ROOT/'allclass_5hours_joined.zip'
if part0.stat().st_size != 10737418240 or part1.stat().st_size != 7059560361:
    raise RuntimeError('Archive part sizes do not match the previously validated release.')
with part0.open('rb') as f:
    if f.read(4) != b'PK\x07\x08': raise RuntimeError('Unexpected first-volume marker.')
with out.open('wb') as dst:
    with part0.open('rb') as src:
        shutil.copyfileobj(src,dst,8*1024*1024)
    with part1.open('rb') as src: shutil.copyfileobj(src,dst,8*1024*1024)
print(f'joined {out.stat().st_size} bytes',flush=True)
