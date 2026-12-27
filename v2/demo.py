"""One synthetic digit with the original Split-MLP model. No packages or downloads."""
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import sys

MODEL = Path(__file__).parent / "models" / "MNIST-17-SplitMLP-L32.bin"
DIGEST = "3d844e3e3d9bd798c2ad638971239b804131b96acee932744f303e1e2b0a314b"


def seven():
    """Draw a new 28 x 28 binary image, with four adjacent pixels per tile."""
    def ink(x, y):
        return (5 <= x <= 22 and 5 <= y <= 8) or (
            8 < y <= 25 and 18 <= x + (y - 8) // 2 <= 21)

    return bytes(sum(ink(2 * col + k % 2, 2 * row + k // 2) << k for k in range(4))
                 for row in range(14) for col in range(14))


def pack(tiles):
    return bytes(a | b << 4 for a, b in zip(tiles[::2], tiles[1::2]))


def unpack(state):
    return bytearray(part for b in state for part in (b & 15, b >> 4))


def linear(model, offset, x):
    weights = model[offset:offset + len(x)].cast("b")
    gain, bias = unpack_from("<ii", model, offset + len(x))
    return sum(a * b for a, b in zip(weights, x)) * gain + bias


def quantize(value, maximum):
    return min(maximum, max(0, (value + (1 << 19)) >> 20))


# Layout for this 32-layer, two-coordinate model only. See state.cpp for all formats.
START = 32 + 16 * 2 + 16 * 4
ROW = 392 + 8 + 16 * 16
HEAD = START + 32 * 8 + 196 * ROW


def transform(model, state, reverse=False):
    tiles = unpack(state)
    book = model[32:64].cast("b")
    for layer in (reversed(range(32)) if reverse else range(32)):
        pos = START + 8 * layer + (6 * layer + min(4, layer)) * ROW
        # The controller ignores this layer's targets in both directions.
        x = [v for t in tiles for v in book[2*t:2*t+2]]
        for j in range(7 if layer < 4 else 6):
            target = model[pos + j]
            row = pos + 8 + j * ROW
            control = quantize(linear(model, row, x), 15)
            entry = model[row + 400 + control * 16 + tiles[target]]
            tiles[target] = entry >> 4 if reverse else entry & 15
    return pack(tiles)


def read(model, state):
    bits = model[64:128].cast("b")
    x = [v for t in unpack(state) for v in bits[4*t:4*t+4]]
    hidden = [quantize(linear(model, HEAD + j * 792, x), 255) - 128 for j in range(192)]
    scores = [linear(model, HEAD + 192 * 792 + j * 200, hidden) for j in range(10)]
    return scores.index(max(scores)), transform(model, state, reverse=True)


def main():
    model = memoryview(MODEL.read_bytes())
    if sha256(model).hexdigest() != DIGEST:
        raise SystemExit("Unexpected model file")
    original = pack(seven())
    state = transform(model, original)
    if sys.argv[1:] == ["--state"]:
        sys.stdout.buffer.write(state)
        return
    if sys.argv[1:]:
        raise SystemExit("Usage: python3 demo.py [--state]")
    label, recovered = read(model, state)
    if recovered != original:
        raise SystemExit("Reconstruction failed")
    tiles = unpack(recovered)
    for row in range(14):
        print("".join(" ▀▄█"[(t & 1) + ((t & 4) >> 1)] +
                      " ▀▄█"[((t & 2) >> 1) + ((t & 8) >> 2)]
                      for t in tiles[14*row:14*row+14]))
    print(f"Predicted {label} | {len(state)} state bytes | {len(model):,} model bytes")
    print("All 784 input bits recovered.")


if __name__ == "__main__":
    main()
