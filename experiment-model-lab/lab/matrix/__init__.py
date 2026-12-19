"""Local matrix helpers for the workbench."""

from lab.matrix.core import Matrix
from lab.matrix.ref import (
    analyze_matrix,
    find_particular_solution,
    inverse_by_rref,
    invertibility_report,
    make_ref,
    make_rref,
    solve_system,
)

__all__ = [
    "Matrix",
    "analyze_matrix",
    "find_particular_solution",
    "inverse_by_rref",
    "invertibility_report",
    "make_ref",
    "make_rref",
    "solve_system",
]
