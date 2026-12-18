"""Pure-Python matrix operations used by the workbench."""


class Matrix:
    def __init__(self, data):
        if data is None or type(data) is not list or len(data) == 0:
            raise ValueError("Matrix data must be a non-empty list of rows.")
        for row in data:
            if type(row) is not list or len(row) == 0:
                raise ValueError("Matrix data must be a non-empty list of rows.")
        num_cols = len(data[0])
        for row in data:
            if len(row) != num_cols:
                raise ValueError("All rows must have the same number of columns.")
        self.data = [list(row) for row in data]
        self.num_rows = len(self.data)
        self.num_cols = num_cols

    @staticmethod
    def zeros(num_rows, num_cols):
        if num_rows <= 0 or num_cols <= 0:
            raise ValueError("Number of rows and columns must be positive.")
        return Matrix([[0 for _ in range(num_cols)] for _ in range(num_rows)])

    @staticmethod
    def identity(size):
        if size <= 0:
            raise ValueError("Number of rows and columns must be positive.")
        data = []
        for i in range(size):
            data.append([1 if i == j else 0 for j in range(size)])
        return Matrix(data)

    def add(self, other):
        if self.num_rows != other.num_rows or self.num_cols != other.num_cols:
            raise ValueError("Matrices must have the same size for this operation.")
        return Matrix(
            [
                [self.data[i][j] + other.data[i][j] for j in range(self.num_cols)]
                for i in range(self.num_rows)
            ]
        )

    def subtract(self, other):
        if self.num_rows != other.num_rows or self.num_cols != other.num_cols:
            raise ValueError("Matrices must have the same size for this operation.")
        return Matrix(
            [
                [self.data[i][j] - other.data[i][j] for j in range(self.num_cols)]
                for i in range(self.num_rows)
            ]
        )

    def scalar_multiply(self, number):
        if type(number) is not int and type(number) is not float:
            raise ValueError("Scalar must be a number.")
        return Matrix(
            [
                [self.data[i][j] * number for j in range(self.num_cols)]
                for i in range(self.num_rows)
            ]
        )

    def multiply(self, other):
        if self.num_cols != other.num_rows:
            raise ValueError(
                "Cannot multiply: columns of first matrix must equal rows of second matrix."
            )
        result = []
        for i in range(self.num_rows):
            row = []
            for j in range(other.num_cols):
                total = 0
                for k in range(self.num_cols):
                    total = total + self.data[i][k] * other.data[k][j]
                row.append(total)
            result.append(row)
        return Matrix(result)

    def element_multiply(self, other):
        if self.num_rows != other.num_rows or self.num_cols != other.num_cols:
            raise ValueError("Matrices must have the same size for this operation.")
        return Matrix(
            [
                [self.data[i][j] * other.data[i][j] for j in range(self.num_cols)]
                for i in range(self.num_rows)
            ]
        )

    def transpose(self):
        return Matrix(
            [
                [self.data[i][j] for i in range(self.num_rows)]
                for j in range(self.num_cols)
            ]
        )

    def trace(self):
        if self.num_rows != self.num_cols:
            raise ValueError("Matrix must be square for this operation.")
        return sum(self.data[i][i] for i in range(self.num_rows))

    def get_minor(self, skip_row, skip_col):
        minor = []
        for i in range(self.num_rows):
            if i == skip_row:
                continue
            minor.append(
                [self.data[i][j] for j in range(self.num_cols) if j != skip_col]
            )
        return Matrix(minor)

    def determinant(self):
        if self.num_rows != self.num_cols:
            raise ValueError("Matrix must be square for this operation.")
        if self.num_rows == 1:
            return self.data[0][0]
        if self.num_rows == 2:
            return (
                self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
            )
        total = 0
        for j in range(self.num_cols):
            sign = 1 if j % 2 == 0 else -1
            total += sign * self.data[0][j] * self.get_minor(0, j).determinant()
        return total

    def inverse(self):
        if self.num_rows != self.num_cols:
            raise ValueError("Matrix must be square for this operation.")
        n = self.num_rows
        if abs(self.determinant()) < 1e-12:
            raise ValueError("Matrix cannot be inverted (determinant is zero).")

        aug = []
        for i in range(n):
            row = [float(self.data[i][j]) for j in range(n)]
            row.extend(1.0 if i == j else 0.0 for j in range(n))
            aug.append(row)

        for col in range(n):
            pivot_row = col
            pivot_value = abs(aug[pivot_row][col])
            for r in range(col + 1, n):
                if abs(aug[r][col]) > pivot_value:
                    pivot_row = r
                    pivot_value = abs(aug[r][col])
            if pivot_row != col:
                aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
            pivot = aug[col][col]
            if abs(pivot) < 1e-12:
                raise ValueError("Matrix cannot be inverted (determinant is zero).")
            for j in range(2 * n):
                aug[col][j] = aug[col][j] / pivot
            for r in range(n):
                if r == col:
                    continue
                factor = aug[r][col]
                for j in range(2 * n):
                    aug[r][j] = aug[r][j] - factor * aug[col][j]

        return Matrix([[aug[i][n + j] for j in range(n)] for i in range(n)])

    def as_lists(self):
        return [list(row) for row in self.data]
