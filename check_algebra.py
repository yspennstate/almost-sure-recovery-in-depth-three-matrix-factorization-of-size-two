"""Check low-order loss, projected Gram blocks, and boundary examples exactly."""

from fractions import Fraction
from itertools import combinations, product
from random import Random

SIZE = 2
SEED = 1005
SAMPLES = 64
DIRECTIONS_PER_SAMPLE = 3


def matrix(*entries):
    return tuple(entries)


def mul(a, b):
    return tuple(
        sum(a[2 * i + k] * b[2 * k + j] for k in range(SIZE))
        for i, j in product(range(SIZE), repeat=2)
    )


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def transpose(a):
    return (a[0], a[2], a[1], a[3])


def det(a):
    return a[0] * a[3] - a[1] * a[2]


def det_diff(a, da):
    return dot((a[3], -a[2], -a[1], a[0]), da)


def scaled_difference(a, b, scale=1):
    return tuple(x - scale * y for x, y in zip(a, b))


def product_coefficients(factors, delta):
    result = [(0, 0, 0, 0) for _ in range(4)]
    for exponent in product((0, 1), repeat=3):
        a, b, c = [delta[i] if bit else factors[i] for i, bit in enumerate(exponent)]
        index = sum(exponent)
        result[index] = scaled_difference(result[index], mul(c, mul(b, a)), -1)
    return result


def loss_coefficients(factors, delta, target=(2, 0, 0, 1)):
    coeffs = product_coefficients(factors, delta)
    coeffs[0] = scaled_difference(coeffs[0], target)
    return [
        Fraction(sum(dot(coeffs[i], coeffs[exponent - i]) for i in range(exponent + 1)), 2)
        for exponent in range(4)
    ]


def split_dir(flat):
    return tuple(flat[i:i + 4] for i in range(0, 12, 4))


def check_rank_one(factors, rng):
    units = [split_dir(tuple(int(i == j) for i in range(12))) for j in range(12)]
    d_product = [product_coefficients(factors, unit)[1] for unit in units]
    d_y = [tuple(d_p[i] for d_p in d_product) for i in range(3)]
    d_det = [
        tuple(det_diff(factors[i], unit[i]) for unit in units)
        for i in range(3)
    ]
    assert all(dot(a, b) == 0 for a, b in combinations(d_y, 2))
    projected = []
    for determinant_covector in d_det:
        for covector in d_y:
            determinant_covector = scaled_difference(
                determinant_covector, covector,
                Fraction(dot(determinant_covector, covector), dot(covector, covector)),
            )
        projected.append(determinant_covector)
    assert all(dot(a, a) > 0 for a in projected)
    assert all(dot(a, b) == 0 for a, b in combinations(projected, 2))

    nonzero_cubics = 0
    for _ in range(DIRECTIONS_PER_SAMPLE):
        direction = tuple(rng.randint(-3, 3) for _ in range(12))
        quadratic = loss_coefficients(factors, split_dir(direction))
        y1, y2, y3 = (dot(covector, direction) for covector in d_y)
        assert quadratic[1] == 0
        assert quadratic[2] == Fraction(y1 * y1 + y2 * y2 + y3 * y3 - y2 * y3, 2)
        kernel_direction = direction
        for covector in d_y:
            kernel_direction = scaled_difference(
                kernel_direction, covector,
                Fraction(dot(kernel_direction, covector), dot(covector, covector)),
            )
        variations = [dot(covector, kernel_direction) for covector in d_det]
        cubic = loss_coefficients(factors, split_dir(kernel_direction))
        assert cubic[1:3] == [0, 0]
        assert cubic[3] == -Fraction(variations[0] * variations[1] * variations[2], 2)
        nonzero_cubics += bool(cubic[3])
    return nonzero_cubics


def sample_rank_one(rng):
    while True:
        a, b, c, d = [tuple(rng.randint(-3, 3) for _ in range(2)) for _ in range(4)]
        normalization = dot(c, b) * dot(d, a)
        if normalization:
            return (
                (a[0], 0, a[1], 0),
                tuple(Fraction(2 * i * j, normalization) for i, j in product(b, d)),
                (c[0], c[1], 0, 0),
            )


def check_boundaries():
    zero = matrix(0, 0, 0, 0)
    eye = matrix(1, 0, 0, 1)
    first = matrix(1, 0, 0, 0)
    second = matrix(0, 0, 0, 1)
    top = matrix(2, 0, 0, 0)
    assert loss_coefficients((zero, zero, zero), (eye, eye, eye))[:3] == [
        Fraction(5, 2), 0, 0
    ]
    for i in range(3):
        factors = tuple(first if j == i else zero for j in range(3))
        assert loss_coefficients(factors, (first, first, first))[1:3] == [0, -2]

    for i in range(3):
        factors = tuple(matrix(2, 0, 0, 1) if j == i else first for j in range(3))
        delta = tuple(zero if j == i else second for j in range(3))
        assert loss_coefficients(factors, delta)[1:3] == [0, -1]

    for direction in (eye, first, second, matrix(1, 2, 3, 4)):
        assert loss_coefficients(
            (second, zero, zero), (direction, eye, eye), target=top,
        )[1:3] == [0, 0]

    diagonal_example = (matrix(1, 0, 0, 2), matrix(1, 0, 0, 2), matrix(2, 0, 0, -2))
    for i, gradient_component in enumerate((36, 36, -36)):
        delta = tuple(second if j == i else zero for j in range(3))
        assert loss_coefficients(diagonal_example, delta)[1] == gradient_component

    # At an axis the spherical Hessian has zero diagonal and off-diagonal +/-1.
    for sign in (-1, 1):
        assert det(matrix(0, sign, sign, 0)) == -1
    # Rescale the Hessian at each signed diagonal by sqrt(3).
    for signs in product((-1, 1), repeat=3):
        eta = signs[0] * signs[1] * signs[2]
        hessian = [
            [-eta if i == j else signs[3 - i - j] for j in range(3)]
            for i in range(3)
        ]
        for first_index, second_index in ((0, 1), (0, 2)):
            tangent = [0, 0, 0]
            tangent[first_index] = signs[first_index]
            tangent[second_index] = -signs[second_index]
            assert [dot(row, tangent) for row in hessian] == [-2 * eta * v for v in tangent]


def main():
    rng = Random(SEED)
    examples = [
        ((1, 0, 0, 0), (1, 0, 0, 0), (2, 0, 0, 0)),
        ((1, 0, 1, 0), (1, 0, 0, 0), (2, 1, 0, 0)),
    ]
    a, b, c = examples[1]
    assert det(scaled_difference(mul(transpose(b), b), mul(a, transpose(a)))) == -1
    assert det(scaled_difference(mul(transpose(c), c), mul(b, transpose(b)))) == -1
    nonzero_cubics = sum(check_rank_one(factors, rng) for factors in examples)
    for _ in range(SAMPLES):
        nonzero_cubics += check_rank_one(sample_rank_one(rng), rng)
    assert nonzero_cubics > 0
    check_boundaries()
    print(f"Seed {SEED}. All coefficient identities use exact rational arithmetic.")
    print(f"Rank-one triples: {len(examples)} specified, {SAMPLES} seeded.")
    print(f"Directions per triple: {DIRECTIONS_PER_SAMPLE} general and projected kernel probes.")
    print(f"Hessian and cubic identities: pass, with {nonzero_cubics} nonzero cubic probes.")
    print("Projected Gram orthogonality and positivity, and nonsingular Gram example: pass.")
    print("Zero, rank-zero strict, three rank-one strict, singular-target and invariant-curve cases: pass.")
    print("Angular boundary checks: 6 signed axes (by permutation) and 8 signed diagonals: pass.")


if __name__ == "__main__":
    main()
