"""REF / RREF helpers for augmented linear systems."""

EPS = 1e-10


def _copy(data):
    return [list(row) for row in data]


def make_augmented(a_rows, b_vals):
    if len(b_vals) != len(a_rows):
        raise ValueError("Vector b must have one value for each row of A.")
    n_cols = len(a_rows[0])
    aug = []
    for i, row in enumerate(a_rows):
        if len(row) != n_cols:
            raise ValueError("All rows of A must have the same number of columns.")
        aug.append([float(v) for v in row] + [float(b_vals[i])])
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


def make_ref(a_rows, b_vals):
    data = _copy(make_augmented(a_rows, b_vals))
    n_rows = len(data)
    a_cols = len(data[0]) - 1
    row = 0
    for col in range(a_cols):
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


def make_rref(a_rows, b_vals):
    data = make_ref(a_rows, b_vals)
    n_rows = len(data)
    a_cols = len(data[0]) - 1
    for row in range(n_rows - 1, -1, -1):
        pivot_col = -1
        for col in range(a_cols):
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
        cleaned.append([0.0 if abs(v) < 1e-9 else float(v) for v in row])
    return cleaned


def find_pivot_columns(rref_data):
    a_cols = len(rref_data[0]) - 1
    pivots = []
    for row in rref_data:
        for j in range(a_cols):
            if abs(row[j]) > EPS:
                pivots.append(j)
                break
    return pivots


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
