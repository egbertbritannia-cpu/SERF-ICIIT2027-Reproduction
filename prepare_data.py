"""Fetch the pinned public dataset, or read an existing local copy."""
import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen

URL = 'https://raw.githubusercontent.com/egbertbritannia-cpu/ReqLens/7889d8205370da91d759441cf75a62219298b7f3/data/exp/promise_exp.csv'
EXPECTED = 'f1786d5fc1da6714d0c4886727d98668d707f865dc8dde3988eb735711dab0b5'
target = Path(__file__).resolve().parent / 'data' / 'promise_exp.csv'
if len(sys.argv) == 2:
    raw = Path(sys.argv[1]).read_bytes()
elif len(sys.argv) == 1:
    with urlopen(URL, timeout=30) as response:
        raw = response.read(2_000_000)
else:
    raise SystemExit('Usage: python prepare_data.py [path/to/promise_exp.csv]')
data = raw.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
if hashlib.sha256(data).hexdigest() != EXPECTED:
    raise SystemExit('Unexpected dataset hash. Check the pinned CSV revision.')
target.parent.mkdir(exist_ok=True)
if target.exists():
    if target.read_bytes() != data:
        raise SystemExit('Existing data file differs. Use a fresh checkout.')
else:
    with target.open('xb') as out:
        out.write(data)
print('Verified K1 dataset', EXPECTED)
