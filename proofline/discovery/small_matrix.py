"""Binary64 arithmetic for reduced tensor samples, not the target's numerical model."""

from __future__ import annotations

Matrix = list[list[float]]


def transpose(a: Matrix) -> Matrix:
    return [list(col) for col in zip(*a, strict=True)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    if len(a[0]) != len(b):
        raise ValueError("Incompatible sample product")
    columns = transpose(b)
    return [
        [sum(x * y for x, y in zip(row, col, strict=True)) for col in columns]
        for row in a
    ]


def vec(x: Matrix) -> Matrix:
    """Stack columns, as in vec(B X Aᵀ) = (A ⊗ B) vec(X)."""
    return [[v] for column in transpose(x) for v in column]


def kronecker(a: Matrix, b: Matrix) -> Matrix:
    return [[x * y for x in row_a for y in row_b] for row_a in a for row_b in b]


def strassen_2x2(left: Matrix, right: Matrix) -> Matrix:
    """One scalar level; other sample sizes are unsupported, not a direct fallback."""
    (a, b), (c, d) = left
    (e, f), (g, h) = right
    p = (a + d) * (e + h)
    q = (c + d) * e
    r = a * (f - h)
    s = d * (g - e)
    t = (a + b) * h
    u = (c - a) * (e + f)
    v = (b - d) * (g + h)
    return [[p + s - t + v, r + t], [q + s, p - q + r + u]]


def winograd_tile(x: Matrix, kernel: Matrix) -> Matrix:
    """Compute one F(2x2, 3x3) cross-correlation tile from a 4x4 input."""
    bt = [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]]
    g = [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]]
    at = [[1, 1, 1, 0], [0, 1, -1, -1]]

    def transform(m: Matrix, data: Matrix) -> Matrix:
        return matmul(matmul(m, data), transpose(m))

    inputs = transform(bt, x)
    weights = transform(g, kernel)
    products = [[inputs[i][j] * weights[i][j] for j in range(4)] for i in range(4)]
    return transform(at, products)
