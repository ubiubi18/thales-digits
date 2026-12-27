from hashlib import sha256, shake_256
from math import isqrt
from operator import mul
from struct import pack, unpack as decode
from itertools import permutations
import json

SOURCE = "Alpaydin & Kaynak (1998), UCI Optical Recognition of Handwritten Digits, https://doi.org/10.24432/C50P49, https://creativecommons.org/licenses/by/4.0/"
TRAIN = "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
TEST = "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"
H, Q, CLASSES = 16, 4096, range(10)
N = H * 65 + 10 * (H + 1)

def check(ok):
    if not ok:
        raise ValueError("Verification failed")

def load(raw, digest, count):
    check(sha256(raw).hexdigest() == digest)
    rows = [tuple(map(int, line.split(b","))) for line in raw.splitlines()]
    check(len(rows) == count and all(len(r) == 65 and min(r) >= 0 and max(r) <= 16 and r[-1] in CLASSES for r in rows))
    return rows

def rnd(x, d):
    return (-1 if x < 0 else 1) * ((abs(x) + d // 2) // d)

def unpack(w):
    return ([list(w[i:i+65]) for i in range(0, H*65, 65)],
            [list(w[i:i+H+1]) for i in range(H*65, N, H+1)])

def forward(a, b, x):
    h = [max(0, sum(map(mul, row, x))) for row in a] + [8*Q]
    return h, [sum(map(mul, row, h)) for row in b]

def train(start, rows, epochs):
    a, b = unpack(start)
    for epoch in range(epochs):
        for x, y in rows if epoch % 2 == 0 else reversed(rows):
            h, s = forward(a, b, x)
            rival = max((k for k in CLASSES if k != y), key=s.__getitem__)
            if s[y] - s[rival] >= 16*Q*Q:
                continue
            for j in range(H):
                if h[j]:
                    g = b[y][j] - b[rival][j]
                    a[j] = [w + rnd(g*t, 512) for w, t in zip(a[j], x)]
            for j, t in enumerate(h):
                step = rnd(t, 512)
                b[y][j] += step
                b[rival][j] -= step
    return tuple(v for row in a+b for v in row)

def add(parent, ds, divisor=1):
    return tuple(rnd(p*divisor + sum(col), divisor) for p, col in zip(parent, zip(*ds)))

def delta(w, p):
    return tuple(x-y for x, y in zip(w, p))

def sq(v):
    return sum(x*x for x in v)

def match(d, target):
    den = sq(d)
    def scale(v):
        n = v*v*target
        k = isqrt(n // den)
        return (-1 if v < 0 else 1) * (k + (4*n >= den*(2*k+1)**2))
    out = tuple(map(scale, d))
    check(abs(sq(out)-target)*1000 <= target)
    return out

def ties(p, ds):
    keep = [set(sorted(range(N), key=lambda i: -abs(d[i]))[:N//5]) for d in ds]
    merged = []
    for i, base in enumerate(p):
        col = [d[i] for d, mask in zip(ds, keep) if i in mask]
        vote = sum(col)
        agree = [v for v in col if v*vote > 0]
        merged.append(rnd(base*len(agree)+sum(agree), len(agree)) if agree else base)
    return tuple(merged)

def predict(w, rows):
    a, b = unpack(w)
    return bytes(max(CLASSES, key=forward(a, b, x)[1].__getitem__) for x, y in rows)

def run(train_bytes, test_bytes):
    raw = load(train_bytes, TRAIN, 3823)
    raw.sort(key=lambda r: sha256(bytes(r)).digest())
    seed = raw[:823]
    means = [rnd(sum(col), len(seed)) for col in zip(*(row[:-1] for row in seed))]
    def encode(data):
        return [(tuple(v-u for v, u in zip(r[:64], means))+(8,), r[-1]) for r in data]
    initial = tuple((v-128)*9 for v in shake_256(b"integer-relu-v1").digest(N))
    parent = train(initial, encode(seed), 3)
    pool = encode(raw[823:])
    shards = [pool[i::5] for i in range(5)]
    check(all(len(shard) == 600 for shard in shards))
    peer = [train(parent, shard, 2) for shard in shards]
    wire = f"<{N}i"
    patches = [pack(wire, *delta(w, parent)) for w in peer]
    ds = [decode(wire, payload) for payload in patches]
    check(all(add(parent, [d]) == w for d, w in zip(ds, peer)))
    merged = add(parent, ds)
    check(merged == tuple(sum(col)-4*p for p, col in zip(parent, zip(*peer))))
    check(all(merged == add(parent, order) for order in permutations(ds)))
    strength = sq(delta(merged, parent))
    scaled = [add(parent, [match(d, strength)]) for d in ds]
    avg = add(parent, ds, 5)
    check(avg == tuple(rnd(sum(col), 5) for col in zip(*peer)))
    models = {"parent": parent, "pooled": train(parent, pool, 2),
              "sum": merged, "mean": avg, "TIES20": ties(parent, ds)}
    for i, w in enumerate(peer):
        models[f"peer{i}"] = w
        models[f"matched{i}"] = scaled[i]
        models[f"mean_matched{i}"] = add(parent, [match(ds[i], sq(delta(avg, parent)))])
    test = load(test_bytes, TEST, 1797)
    check(len({row[:-1] for row in raw+test}) == 5620)
    samples = encode(test)
    truth = bytes(y for x, y in samples)
    predictions = {name:predict(w, samples) for name, w in models.items()}
    predictions["vote"] = bytes(max(CLASSES, key=row.count) for row in zip(*(predictions[f"peer{i}"] for i in range(5))))
    def counts(pred):
        return sum(x == y for x, y in zip(pred, truth))
    hits = {k:counts(v) for k, v in predictions.items()}
    changed = [sum(x != 0 for x in col) for col in zip(*ds)]
    mixed = sum(min(col) < 0 < max(col) for col in zip(*ds))
    comparisons = {}
    peers = list(zip(*(predictions[f"peer{j}"] for j in range(5))))
    for name in ("sum", "mean", "TIES20", "pooled", "vote"):
        cases = list(zip(predictions[name], predictions["parent"], truth, peers))
        wins = sum(m == y != p for m, p, y, votes in cases)
        losses = sum(p == y != m for m, p, y, votes in cases)
        check(wins-losses == hits[name]-hits["parent"])
        comparisons[name] = dict(
            fixed_parent=wins, broke_parent=losses,
            right_all_peers_wrong=sum(m == y and y not in v for m, p, y, v in cases),
            wrong_all_peers_right=sum(m != y and v.count(y) == 5 for m, p, y, v in cases),
            right_unanimous_peers_wrong=sum(m == y and y not in v and len(set(v)) == 1 for m, p, y, v in cases))
    def digest(w):
        return sha256(pack(wire, *w)).hexdigest()
    result = dict(task="UCI Optdigits, integer 64-16-ReLU-10, five disjoint training shards",
                  train=len(raw), parent_rows=len(seed), rows_per_peer=len(shards[0]), test=len(test),
                  parameters=N, changed_by_all_five=changed.count(5), shared=sum(n >= 2 for n in changed),
                  contributors_per_layer=[sum(any(d[:65*H]) for d in ds), sum(any(d[65*H:]) for d in ds)],
                  mixed_sign=mixed, payload_bytes=len(patches[0]), verified_orders=120, correct=hits,
                  comparisons=comparisons, sum_sha256=digest(merged), mean_sha256=digest(avg),
                  predictions_sha256=sha256(b"".join(predictions[k] for k in sorted(predictions))).hexdigest())
    print(SOURCE)
    print(json.dumps(result, indent=2, sort_keys=True))
    return sha256(json.dumps(result, sort_keys=True, separators=(",",":")).encode()).hexdigest()

def download():
    from io import BytesIO
    from pathlib import Path
    from urllib.request import urlopen
    from zipfile import ZipFile
    import ssl
    url = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
    cert = "/etc/ssl/cert.pem"
    context = ssl.create_default_context(cafile=cert if Path(cert).is_file() else None)
    with urlopen(url, timeout=30, context=context) as response:
        blob = response.read(1000001)
    check(len(blob) <= 1000000)
    with ZipFile(BytesIO(blob)) as archive:
        names = ("optdigits.tra", "optdigits.tes")
        check(all(archive.getinfo(name).file_size < 600000 for name in names))
        return tuple(archive.read(name) for name in names)

def verify(data):
    got = run(*data)
    check(got == "a161c031bf4dee54536618a06d66aa00ce9bd6b497f6da9ddbaf2ed37cb1303c")
    print("VERIFIED", got)

if __name__ == "__main__":
    verify(download())
