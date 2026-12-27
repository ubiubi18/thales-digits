"""Integer evaluation of Miles Cranmer's MNIST classifier. See the README for inputs."""
from hashlib import sha256
import sys
import numpy as np


def diff(x, axis):
    """Twice the centered difference with one-sided edges."""
    v = np.moveaxis(x, axis, 0)
    out = np.empty_like(v)
    out[1:-1] = v[2:] - v[:-2]
    out[0] = 2 * (v[1] - v[0])
    out[-1] = 2 * (v[-1] - v[-2])
    return np.moveaxis(out, 0, axis)


def project(images):
    # The six second-gradient planes are A, A, B, C, C, D.
    x = images.astype(np.int32)
    dy, dx = diff(x, 1), diff(x, 2)
    planes = np.stack((2 * (dx - dy), diff(dy, 1), diff(dx, 1), diff(dx, 2)), axis=1)
    signal = planes * x[:, None]
    signal[:, :, :, 1:-1] *= 2  # conjugate partners, excluding DC and Nyquist
    signal = signal.reshape(len(images), -1)

    # 756 = lcm(3, 2, 28, 54). Generate cos(2*pi*n/756) in Q52, round to Q30.
    c = [1 << 52, 4503444086894136]
    for _ in range(754):
        c.append(((c[1] * c[-1] + (1 << 50)) >> 51) - c[-2])
    cos = (np.array(c, dtype=np.int64) + (1 << 21)) >> 22
    row, col = np.indices((28, 28)).reshape(2, -1)
    for k in range(57):
        phase = 14 * (k // 18) * col + 27 * (k // 6 % 3) * row
        sign = 1 - 2 * (k // 3 % 2)
        a, b, d = (cos[(phase + j * 252 * (k % 3)) % 756] for j in (0, 1, -1))
        yield signal @ np.concatenate(((1 + sign) * a, b, sign * b + d, sign * d))


def predict(images, code):
    # The powers wrap in signed 64 bits. Final dot products use Python integers.
    powers = np.arange(11, 21, dtype=np.int64)[:, None]
    weights = np.array(list(code), dtype=np.int64) ** powers
    features = np.stack(list(project(images)), axis=1)
    return (features.astype(object) @ weights.T).argmin(axis=1).astype('u1')


if __name__ == "__main__":
    code = input("57 characters from the post: ").encode("ascii")
    if sha256(code).hexdigest() != "188a3d9af8949f19a9b8cc2bd8fcb5f31970da340ba34e7a62c6065d5d107f58":
        raise SystemExit("Check the 57 bytes, including the space.")
    with np.load(sys.argv[1], allow_pickle=False) as data:
        x, y = data["x_test"], data["y_test"]
    for name, images in (("gray", x), ("binary", x >= 128)):
        p = np.concatenate([predict(batch, code) for batch in np.array_split(images, 100)])
        print(name, (p == y).sum(), len(y), sha256(p.tobytes()).hexdigest())
