"""REF / RREF helpers for matrices and linear systems."""

from lab.matrix.core import Matrix

EPS = 1e-10
CLEAN_EPS = 1e-9


def _copy(data):
    return [list(row) for row in data]


def _as_float_rows(rows):
    if not rows:
        raise ValueError("Enter at least one matrix row.")
    width = len(rows[0])
    cleaned = []
    for row in rows:
        if len(row) != width:
            raise ValueError("All rows of A must have the same number of columns.")
        cleaned.append([float(v) for v in row])
    return cleaned


def make_augmented(a_rows, b_vals):
    if len(b_vals) != len(a_rows):
        raise ValueError("Vector b must have one value for each row of A.")
    rows = _as_float_rows(a_rows)
    aug = []
    for i, row in enumerate(rows):
        aug.append(row + [float(b_vals[i])])
    return aug


def _find_pivot_row(data, start_row, col):
    best = -1
    best_val = EPS
    for i in range(start_row, len(data)):
        value = abs(data[i][col])
        if value > best_val:
            best = i
            best_val = value
    return best


def _reduce_ref(data, pivot_limit):
    data = _copy(data)
    n_rows = len(data)
    row = 0
    for col in range(pivot_limit):
        if row >= n_rows:
            break
        pivot_row = _find_pivot_row(data, row, col)
        if pivot_row == -1:
            continue
        if pivot_row != row:
            data[row], data[pivot_row] = data[pivot_row], data[row]
        pivot = data[row][col]
        if abs(pivot) < EPS:
            continue
        data[row] = [v / pivot for v in data[row]]
        for i in range(row + 1, n_rows):
            factor = data[i][col]
            data[i] = [data[i][j] - factor * data[row][j] for j in range(len(data[i]))]
        row += 1
    return data


def _reduce_rref(data, pivot_limit):
    data = _reduce_ref(data, pivot_limit)
    n_rows = len(data)
    for row in range(n_rows - 1, -1, -1):
        pivot_col = -1
        for col in range(pivot_limit):
            if abs(data[row][col]) > EPS:
                pivot_col = col
                break
        if pivot_col == -1:
            continue
        pivot = data[row][pivot_col]
        if abs(pivot - 1.0) > EPS:
            data[row] = [v / pivot for v in data[row]]
        for i in range(row):
            factor = data[i][pivot_col]
            data[i] = [data[i][j] - factor * data[row][j] for j in range(len(data[i]))]
    cleaned = []
    for row in data:
        cleaned.append([0.0 if abs(v) < CLEAN_EPS else float(v) for v in row])
    return cleaned


def make_ref(a_rows, b_vals):
    data = make_augmented(a_rows, b_vals)
    return _reduce_ref(data, len(data[0]) - 1)


def make_rref(a_rows, b_vals):
    data = make_augmented(a_rows, b_vals)
    return _reduce_rref(data, len(data[0]) - 1)


def make_ref_matrix(a_rows):
    data = _as_float_rows(a_rows)
    return _reduce_ref(data, len(data[0]))


def make_rref_matrix(a_rows):
    data = _as_float_rows(a_rows)
    return _reduce_rref(data, len(data[0]))


def find_pivot_columns(rref_data, a_cols=None):
    if a_cols is None:
        a_cols = len(rref_data[0]) - 1
    pivots = []
    for row in rref_data:
        for j in range(a_cols):
            if abs(row[j]) > EPS:
                pivots.append(j)
                break
    return pivots


def rank_of(a_rows):
    rref = make_rref_matrix(a_rows)
    return len(find_pivot_columns(rref, a_cols=len(a_rows[0])))


def free_variable_columns(a_rows):
    rref = make_rref_matrix(a_rows)
    n_cols = len(a_rows[0])
    pivots = set(find_pivot_columns(rref, a_cols=n_cols))
    return [j for j in range(n_cols) if j not in pivots]


def nullity_of(a_rows):
    return len(a_rows[0]) - rank_of(a_rows)


def null_space_basis(a_rows):
    rows = _as_float_rows(a_rows)
    n_cols = len(rows[0])
    rref = make_rref_matrix(rows)
    pivot_cols = find_pivot_columns(rref, a_cols=n_cols)
    free_cols = [j for j in range(n_cols) if j not in set(pivot_cols)]
    basis = []
    for free in free_cols:
        vector = [0.0] * n_cols
        vector[free] = 1.0
        for row in rref:
            pivot_col = -1
            for j in range(n_cols):
                if abs(row[j]) > EPS:
                    pivot_col = j
                    break
            if pivot_col != -1:
                vector[pivot_col] = -row[free]
        basis.append([0.0 if abs(v) < CLEAN_EPS else float(v) for v in vector])
    return basis


def columns_are_independent(a_rows):
    return nullity_of(a_rows) == 0


def find_particular_solution(rref_data):
    a_cols = len(rref_data[0]) - 1
    b_col = a_cols
    for row in rref_data:
        if all(abs(row[j]) <= EPS for j in range(a_cols)) and abs(row[b_col]) > EPS:
            return None
    solution = [0.0] * a_cols
    for row in rref_data:
        pivot_col = -1
        for j in range(a_cols):
            if abs(row[j]) > EPS:
                pivot_col = j
                break
        if pivot_col != -1:
            solution[pivot_col] = row[b_col]
    return solution


def analyze_matrix(a_rows):
    rows = _as_float_rows(a_rows)
    rref = make_rref_matrix(rows)
    n_cols = len(rows[0])
    pivots = find_pivot_columns(rref, a_cols=n_cols)
    free_cols = [j for j in range(n_cols) if j not in set(pivots)]
    rank = len(pivots)
    return {
        "ref": make_ref_matrix(rows),
        "rref": rref,
        "pivot_columns": pivots,
        "free_columns": free_cols,
        "rank": rank,
        "nullity": n_cols - rank,
        "null_basis": null_space_basis(rows),
        "independent": rank == n_cols,
    }


def solve_system(a_rows, b_vals):
    rows = _as_float_rows(a_rows)
    if len(b_vals) != len(rows):
        raise ValueError("Vector b must have one value for each row of A.")
    n_cols = len(rows[0])
    rank_a = rank_of(rows)
    aug_rows = make_augmented(rows, b_vals)
    rank_aug = rank_of(aug_rows)
    ref = make_ref(rows, b_vals)
    rref = make_rref(rows, b_vals)
    particular = find_particular_solution(rref)
    analysis = analyze_matrix(rows)
    if particular is None or rank_a < rank_aug:
        outcome = "none"
    elif rank_a == n_cols:
        outcome = "unique"
    else:
        outcome = "infinite"
    inverse_solution = None
    matrix_a = Matrix(rows)
    if matrix_a.is_square() and outcome == "unique":
        try:
            inverse = matrix_a.inverse()
            product = inverse.multiply(Matrix([[float(v)] for v in b_vals]))
            inverse_solution = [row[0] for row in product.as_lists()]
        except ValueError:
            inverse_solution = None
    return {
        "ref": ref,
        "rref": rref,
        "rank_a": rank_a,
        "rank_aug": rank_aug,
        "outcome": outcome,
        "particular": particular,
        "null_basis": analysis["null_basis"],
        "free_columns": analysis["free_columns"],
        "pivot_columns": analysis["pivot_columns"],
        "inverse_solution": inverse_solution,
    }


def inverse_by_rref(a_rows):
    matrix_a = Matrix(_as_float_rows(a_rows))
    if not matrix_a.is_square():
        raise ValueError("Matrix must be square for this operation.")
    n = matrix_a.num_rows
    augmented = []
    for i in range(n):
        row = [float(matrix_a.data[i][j]) for j in range(n)]
        row.extend(1.0 if i == j else 0.0 for j in range(n))
        augmented.append(row)
    reduced = _reduce_rref(augmented, n)
    left = [row[:n] for row in reduced]
    if not Matrix(left).is_identity():
        raise ValueError("Matrix cannot be inverted (RREF of A is not the identity).")
    inverse = [row[n:] for row in reduced]
    return {
        "augmented_rref": reduced,
        "inverse": inverse,
    }


def invertibility_report(a_rows):
    matrix_a = Matrix(_as_float_rows(a_rows))
    if not matrix_a.is_square():
        raise ValueError("Matrix must be square for this operation.")
    analysis = analyze_matrix(a_rows)
    det = float(matrix_a.determinant())
    rref_is_identity = Matrix(analysis["rref"]).is_identity()
    invertible = abs(det) > EPS and analysis["rank"] == matrix_a.num_rows and rref_is_identity
    return {
        "determinant": det,
        "rank": analysis["rank"],
        "rref": analysis["rref"],
        "rref_is_identity": rref_is_identity,
        "independent": analysis["independent"],
        "invertible": invertible,
        "null_basis": analysis["null_basis"],
    }
