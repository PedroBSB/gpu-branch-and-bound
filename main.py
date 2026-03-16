"""
CLI entry point for the GPU Branch and Bound ILP solver.

Usage:
    python main.py --c data/c.csv --A data/A.csv --b data/b.csv

CSV formats:
    c.csv  - one row, n columns  (objective coefficients)
    A.csv  - m rows, n columns   (constraint matrix, no header)
    b.csv  - one column, m rows  (right-hand side)
"""

import argparse
import numpy as np
from solver import BranchAndBoundSolver


def load_csv(path: str) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(
        description="GPU Branch & Bound ILP solver:  max c^T x  s.t. Ax <= b, x >= 0 integer"
    )
    parser.add_argument("--c", required=True, help="CSV with objective coefficients (1 x n)")
    parser.add_argument("--A", required=True, help="CSV with constraint matrix (m x n)")
    parser.add_argument("--b", required=True, help="CSV with RHS vector (m x 1)")
    parser.add_argument("--batch", type=int, default=32, help="Batch size for parallel node processing")
    parser.add_argument("--max-nodes", type=int, default=500_000, help="Max B&B nodes to explore")
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"], help="Compute device")
    args = parser.parse_args()

    c = load_csv(args.c).flatten()
    A = load_csv(args.A)
    b = load_csv(args.b).flatten()

    if A.ndim == 1:
        A = A.reshape(1, -1)

    assert A.shape[1] == c.shape[0], f"A has {A.shape[1]} cols but c has {c.shape[0]} elements"
    assert A.shape[0] == b.shape[0], f"A has {A.shape[0]} rows but b has {b.shape[0]} elements"

    print(f"Problem: max c^T x  s.t. Ax <= b, x >= 0 integer")
    print(f"  Variables   : {c.shape[0]}")
    print(f"  Constraints : {b.shape[0]}")
    print(f"  Device      : {args.device}")
    print()

    solver = BranchAndBoundSolver(c, A, b, device=args.device, max_nodes=args.max_nodes)
    obj, x = solver.solve(batch_size=args.batch)

    if x is not None:
        print(f"\nFinal answer: objective = {obj}, x = {x}")
    else:
        print("\nNo feasible integer solution found.")


if __name__ == "__main__":
    main()
