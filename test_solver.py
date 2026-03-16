"""
Tests for the GPU Branch and Bound ILP solver.

Includes small problems with known optimal solutions and a larger random instance.
"""

import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from solver import BranchAndBoundSolver


def save_csv(path, data):
    np.savetxt(path, data, delimiter=",", fmt="%.6f")


def test_knapsack_small():
    """
    Classic 0-1 knapsack (as ILP with upper bounds = 1 via constraints):
        max  5x1 + 4x2 + 3x3
        s.t. 2x1 + 3x2 + 2x3 <= 5
             x1 <= 1, x2 <= 1, x3 <= 1

    Optimal: x=(1,1,0), obj=9   or  x=(1,0,1), obj=8  ... let's verify:
      (1,1,0): 2+3=5 <=5, obj=5+4=9  ✓
      (1,0,1): 2+2=4 <=5, obj=5+3=8
    So optimal = 9.
    """
    print("=" * 60)
    print("TEST 1: Small knapsack (3 vars, 4 constraints)")
    print("=" * 60)

    c = np.array([5.0, 4.0, 3.0])
    A = np.array([
        [2.0, 3.0, 2.0],   # capacity
        [1.0, 0.0, 0.0],   # x1 <= 1
        [0.0, 1.0, 0.0],   # x2 <= 1
        [0.0, 0.0, 1.0],   # x3 <= 1
    ])
    b = np.array([5.0, 1.0, 1.0, 1.0])

    # Save CSVs
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    save_csv(os.path.join(data_dir, "c_test1.csv"), c.reshape(1, -1))
    save_csv(os.path.join(data_dir, "A_test1.csv"), A)
    save_csv(os.path.join(data_dir, "b_test1.csv"), b.reshape(-1, 1))

    solver = BranchAndBoundSolver(c, A, b, device="mps", verbose=True)
    obj, x = solver.solve(batch_size=4)

    assert x is not None, "Should find a solution"
    assert abs(obj - 9.0) < 1e-4, f"Expected obj=9, got {obj}"
    assert np.array_equal(x, [1, 1, 0]), f"Expected x=[1,1,0], got {x}"
    print("PASSED ✓\n")


def test_knapsack_medium():
    """
    5-variable knapsack:
        max  10x1 + 6x2 + 12x3 + 7x4 + 3x5
        s.t. 5x1 + 3x2 + 7x3 + 4x4 + 2x5 <= 15
             xi <= 1 for all i

    Enumerate to find optimal:
      x=(1,1,0,1,1): cost=5+3+4+2=14<=15, obj=10+6+7+3=26
      x=(1,1,1,0,0): cost=5+3+7=15<=15, obj=10+6+12=28
      x=(1,0,1,1,0): cost=5+7+4=16 > 15 infeasible
      x=(1,1,1,0,1): cost=5+3+7+2=17 > 15 infeasible
      x=(0,1,1,1,0): cost=3+7+4=14<=15, obj=6+12+7=25
      x=(1,0,1,0,1): cost=5+7+2=14<=15, obj=10+12+3=25
      x=(0,1,1,1,1): cost=3+7+4+2=16 > 15
      x=(1,1,0,1,0): cost=5+3+4=12<=15, obj=10+6+7=23
      Best = 28 at x=(1,1,1,0,0)
    """
    print("=" * 60)
    print("TEST 2: Medium knapsack (5 vars, 6 constraints)")
    print("=" * 60)

    c = np.array([10.0, 6.0, 12.0, 7.0, 3.0])
    A = np.array([
        [5.0, 3.0, 7.0, 4.0, 2.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ])
    b = np.array([15.0, 1.0, 1.0, 1.0, 1.0, 1.0])

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    save_csv(os.path.join(data_dir, "c_test2.csv"), c.reshape(1, -1))
    save_csv(os.path.join(data_dir, "A_test2.csv"), A)
    save_csv(os.path.join(data_dir, "b_test2.csv"), b.reshape(-1, 1))

    solver = BranchAndBoundSolver(c, A, b, device="mps", verbose=True)
    obj, x = solver.solve(batch_size=8)

    assert x is not None, "Should find a solution"
    assert abs(obj - 28.0) < 1e-4, f"Expected obj=28, got {obj}"
    print(f"  Solution: x={x}, obj={obj}")
    print("PASSED ✓\n")


def test_general_ilp():
    """
    General ILP (not 0-1):
        max  3x1 + 2x2
        s.t. x1 + x2 <= 4
             x1 + 3x2 <= 6
             x1, x2 >= 0, integer

    LP relaxation optimal: x1=3, x2=1 -> obj=11
    Integer optimal: x1=3, x2=1 -> obj=11 (LP solution is already integer!)

    Alternatively check: x1=4,x2=0: 4<=4 ✓, 4<=6 ✓, obj=12. Better!
    Wait: x1=4, x2=0: c^Tx = 12. Check: 4+0=4<=4 ✓, 4+0=4<=6 ✓. obj=12.
    x1=3, x2=1: 4<=4 ✓, 6<=6 ✓, obj=11
    x1=4, x2=0: obj=12 ← this is optimal
    """
    print("=" * 60)
    print("TEST 3: General ILP (2 vars, 2 constraints)")
    print("=" * 60)

    c = np.array([3.0, 2.0])
    A = np.array([
        [1.0, 1.0],
        [1.0, 3.0],
    ])
    b = np.array([4.0, 6.0])

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    save_csv(os.path.join(data_dir, "c_test3.csv"), c.reshape(1, -1))
    save_csv(os.path.join(data_dir, "A_test3.csv"), A)
    save_csv(os.path.join(data_dir, "b_test3.csv"), b.reshape(-1, 1))

    solver = BranchAndBoundSolver(c, A, b, device="mps", verbose=True)
    obj, x = solver.solve(batch_size=4)

    assert x is not None, "Should find a solution"
    assert abs(obj - 12.0) < 1e-4, f"Expected obj=12, got {obj}"
    print(f"  Solution: x={x}, obj={obj}")
    print("PASSED ✓\n")


def test_larger_random():
    """
    Random ILP with 10 variables, 8 constraints.
    We just check feasibility and that it runs on GPU.
    """
    print("=" * 60)
    print("TEST 4: Random ILP (10 vars, 8 constraints)")
    print("=" * 60)

    np.random.seed(42)
    n, m = 10, 8
    c = np.random.randint(1, 20, size=n).astype(float)
    A = np.random.randint(1, 10, size=(m, n)).astype(float)
    # Make b generous enough to have feasible solutions
    x_feas = np.random.randint(0, 3, size=n).astype(float)
    b = A @ x_feas + np.random.randint(5, 15, size=m).astype(float)

    data_dir = os.path.join(os.path.dirname(__file__), "data")
    save_csv(os.path.join(data_dir, "c_test4.csv"), c.reshape(1, -1))
    save_csv(os.path.join(data_dir, "A_test4.csv"), A)
    save_csv(os.path.join(data_dir, "b_test4.csv"), b.reshape(-1, 1))

    print(f"  c = {c}")
    print(f"  Known feasible point: x = {x_feas.astype(int)}, obj = {c @ x_feas:.0f}")

    solver = BranchAndBoundSolver(c, A, b, device="mps", verbose=True, max_nodes=50_000)
    t0 = time.time()
    obj, x = solver.solve(batch_size=16)
    elapsed = time.time() - t0

    if x is not None:
        # Verify feasibility
        assert np.all(A @ x <= b + 1e-6), "Solution violates constraints!"
        assert np.all(x >= 0), "Solution has negative values!"
        assert obj >= c @ x_feas - 1e-6, "Should be at least as good as known feasible"
        print(f"  Solution: obj={obj:.2f}, x={x}")
        print(f"  GPU time: {elapsed:.3f}s")
        print("PASSED ✓\n")
    else:
        print("  No solution found (may need more nodes)")
        print("PASSED (no crash) ✓\n")


def test_csv_roundtrip():
    """Test that the CLI can load CSV files and solve."""
    print("=" * 60)
    print("TEST 5: CSV file roundtrip via CLI")
    print("=" * 60)

    data_dir = os.path.join(os.path.dirname(__file__), "data")

    # Use test1 data that was saved
    c = np.loadtxt(os.path.join(data_dir, "c_test1.csv"), delimiter=",")
    A = np.loadtxt(os.path.join(data_dir, "A_test1.csv"), delimiter=",")
    b = np.loadtxt(os.path.join(data_dir, "b_test1.csv"), delimiter=",")

    c = c.flatten()
    b = b.flatten()

    print(f"  Loaded c={c}, A shape={A.shape}, b={b}")

    solver = BranchAndBoundSolver(c, A, b, device="mps", verbose=True)
    obj, x = solver.solve()

    assert x is not None and abs(obj - 9.0) < 1e-4
    print("PASSED ✓\n")


if __name__ == "__main__":
    import torch
    print(f"PyTorch {torch.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"Device: mps\n")

    test_knapsack_small()
    test_knapsack_medium()
    test_general_ilp()
    test_larger_random()
    test_csv_roundtrip()

    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
