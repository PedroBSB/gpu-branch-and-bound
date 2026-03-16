"""
GPU-accelerated Branch and Bound solver for Integer Linear Programming.

Solves:  max  c^T x
         s.t. A x <= b
              x >= 0, integer

Uses PyTorch MPS (Metal Performance Shaders) on Apple Silicon.
LP relaxations are solved in batches on the GPU using ADMM, which
converges reliably for linear programs.
"""

import torch
import numpy as np
import heapq
import time
from dataclasses import dataclass, field
from typing import Optional


DTYPE = torch.float32


@dataclass(order=True)
class BBNode:
    """A node in the Branch-and-Bound tree."""
    neg_bound: float
    depth: int = field(compare=False)
    lb: Optional[torch.Tensor] = field(compare=False, default=None)
    ub: Optional[torch.Tensor] = field(compare=False, default=None)
    node_id: int = field(compare=False, default=0)


class BranchAndBoundSolver:
    """
    Branch-and-Bound for ILP  max c^T x  s.t. Ax <= b, x >= 0, integer.

    LP relaxations are solved on GPU via batched ADMM.
    """

    def __init__(self, c: np.ndarray, A: np.ndarray, b: np.ndarray,
                 device: str = "mps", max_nodes: int = 500_000,
                 lp_max_iter: int = 4000, lp_tol: float = 1e-4,
                 verbose: bool = True):
        self.device = torch.device(
            device if device == "mps" and torch.backends.mps.is_available() else "cpu"
        )
        self.n = c.shape[0]
        self.m = A.shape[0]

        self.c = torch.tensor(c, dtype=DTYPE, device=self.device)
        self.A = torch.tensor(A, dtype=DTYPE, device=self.device)
        self.b = torch.tensor(b, dtype=DTYPE, device=self.device)

        self.max_nodes = max_nodes
        self.lp_max_iter = lp_max_iter
        self.lp_tol = lp_tol
        self.verbose = verbose

        # Precompute: ATA and factorization for ADMM linear system
        self._ATA = self.A.T @ self.A   # (n, n)
        self._var_ub_global = self._compute_variable_bounds()

    def _compute_variable_bounds(self) -> torch.Tensor:
        ub = torch.full((self.n,), 1e6, dtype=DTYPE, device=self.device)
        for j in range(self.n):
            for i in range(self.m):
                a_ij = self.A[i, j].item()
                if a_ij > 1e-12:
                    ub[j] = min(ub[j].item(), self.b[i].item() / a_ij)
        return torch.clamp(ub, min=0.0)

    # ------------------------------------------------------------------
    # Single-node LP via ADMM
    # ------------------------------------------------------------------
    def _solve_lp_relaxation(self, lb: torch.Tensor, ub: torch.Tensor):
        """
        Solve:  max c^T x  s.t. Ax <= b, lb <= x <= ub
        via ADMM reformulation.

        We reformulate as:
            min -c^T x  s.t. Ax + s = b, s >= 0, lb <= x <= ub

        ADMM splits:
            x-update: minimize -c^T x + (rho/2)||Ax + s - b + u||^2  s.t. lb<=x<=ub
            s-update: minimize (rho/2)||Ax + s - b + u||^2  s.t. s >= 0
            u-update: u = u + Ax + s - b
        """
        if torch.any(lb > ub + 1e-6):
            return -float('inf'), None, False

        n, m = self.n, self.m
        rho = 10.0

        x = ((lb + ub) / 2.0).clone()
        s = torch.clamp(self.b - self.A @ x, min=0.0)
        u = torch.zeros(m, dtype=DTYPE, device=self.device)

        eigmax_approx = torch.norm(self._ATA).item()
        lr_x = 1.0 / (rho * eigmax_approx + 1e-8)

        for outer in range(self.lp_max_iter):
            # x-update with projected gradient (inner steps)
            for _ in range(10):
                residual = self.A @ x + s - self.b + u
                grad_x = -self.c + rho * (self.A.T @ residual)
                x = x - lr_x * grad_x
                x = torch.clamp(x, min=lb, max=ub)

            # s-update: s = max(b - Ax - u, 0)
            s = torch.clamp(self.b - self.A @ x - u, min=0.0)

            # u-update
            primal_residual = self.A @ x + s - self.b
            u = u + primal_residual

            prim_norm = torch.norm(primal_residual).item()
            if prim_norm < self.lp_tol and outer > 10:
                break

            # Adaptive rho every 100 iterations
            if (outer + 1) % 100 == 0:
                rho = min(rho * 1.5, 1e4)
                lr_x = 1.0 / (rho * eigmax_approx + 1e-8)

        # Check feasibility
        viol = torch.max(self.A @ x - self.b).item()
        if viol > 1e-3:
            return -float('inf'), None, False

        obj = (self.c @ x).item()
        return obj, x, True

    # ------------------------------------------------------------------
    # Batch LP via ADMM on GPU
    # ------------------------------------------------------------------
    def _solve_lp_batch(self, nodes: list[BBNode]):
        """
        Solve LP relaxations for a batch of B nodes in parallel on GPU.
        All tensor ops are batched (B, n) or (B, m).
        """
        B = len(nodes)
        n, m = self.n, self.m

        lb_batch = torch.stack([nd.lb for nd in nodes])   # (B, n)
        ub_batch = torch.stack([nd.ub for nd in nodes])   # (B, n)

        infeasible = torch.any(lb_batch > ub_batch + 1e-6, dim=1)  # (B,)

        # Initialize
        x = ((lb_batch + ub_batch) / 2.0).clone()         # (B, n)
        Ax = x @ self.A.T                                  # (B, m)
        s = torch.clamp(self.b.unsqueeze(0) - Ax, min=0.0) # (B, m)
        u = torch.zeros(B, m, dtype=DTYPE, device=self.device)

        rho = 10.0
        eigmax_approx = torch.norm(self._ATA).item()
        lr_x = 1.0 / (rho * eigmax_approx + 1e-8)

        c_exp = self.c.unsqueeze(0)   # (1, n)
        b_exp = self.b.unsqueeze(0)   # (1, m)

        for outer in range(self.lp_max_iter):
            # x-update: projected gradient (10 inner steps)
            for _ in range(10):
                residual = x @ self.A.T + s - b_exp + u     # (B, m)
                grad_x = -c_exp + rho * (residual @ self.A)  # (B, n)
                x = x - lr_x * grad_x
                x = torch.clamp(x, min=lb_batch, max=ub_batch)

            # s-update
            s = torch.clamp(b_exp - x @ self.A.T - u, min=0.0)  # (B, m)

            # u-update
            primal_res = x @ self.A.T + s - b_exp                # (B, m)
            u = u + primal_res

            # Convergence
            prim_norms = torch.norm(primal_res, dim=1)            # (B,)
            if outer > 10 and torch.all(prim_norms < self.lp_tol):
                break

            if (outer + 1) % 100 == 0:
                rho = min(rho * 1.5, 1e4)
                lr_x = 1.0 / (rho * eigmax_approx + 1e-8)

        # Evaluate results
        Ax_final = x @ self.A.T
        viol = torch.max(Ax_final - b_exp, dim=1).values
        objs = x @ self.c

        results = []
        for i in range(B):
            if infeasible[i] or viol[i].item() > 1e-3:
                results.append((-float('inf'), None, False))
            else:
                results.append((objs[i].item(), x[i], True))
        return results

    # ------------------------------------------------------------------
    # Integrality checks
    # ------------------------------------------------------------------
    @staticmethod
    def _is_integer(x: torch.Tensor, tol: float = 5e-2) -> bool:
        return torch.all(torch.abs(x - torch.round(x)) < tol).item()

    @staticmethod
    def _most_fractional(x: torch.Tensor) -> int:
        frac = torch.abs(x - torch.round(x))
        return torch.argmax(frac).item()

    # ------------------------------------------------------------------
    # Main solve
    # ------------------------------------------------------------------
    def solve(self, batch_size: int = 32):
        start_time = time.time()

        lb0 = torch.zeros(self.n, dtype=DTYPE, device=self.device)
        ub0 = self._var_ub_global.clone()

        root = BBNode(neg_bound=0.0, depth=0, lb=lb0, ub=ub0, node_id=0)
        heap: list[BBNode] = []
        heapq.heappush(heap, root)

        best_obj = -float('inf')
        best_x = None
        nodes_explored = 0
        next_id = 1

        while heap and nodes_explored < self.max_nodes:
            batch_nodes = []
            for _ in range(min(batch_size, len(heap))):
                if heap:
                    batch_nodes.append(heapq.heappop(heap))

            batch_nodes = [nd for nd in batch_nodes
                           if -nd.neg_bound > best_obj + 1e-6]
            if not batch_nodes:
                continue

            if len(batch_nodes) == 1:
                results = [self._solve_lp_relaxation(
                    batch_nodes[0].lb, batch_nodes[0].ub)]
            else:
                results = self._solve_lp_batch(batch_nodes)

            for node, (obj, x_opt, feasible) in zip(batch_nodes, results):
                nodes_explored += 1

                if not feasible or obj <= best_obj + 1e-6:
                    continue

                if self._is_integer(x_opt):
                    rounded = torch.round(x_opt)
                    # Verify rounded solution is feasible
                    if torch.max(self.A @ rounded - self.b).item() <= 1e-3:
                        r_obj = (self.c @ rounded).item()
                        if r_obj > best_obj:
                            best_obj = r_obj
                            best_x = rounded.clone()
                            if self.verbose:
                                print(f"  [Node {nodes_explored}] "
                                      f"New incumbent: {best_obj:.6f}")
                else:
                    branch_var = self._most_fractional(x_opt)
                    val = x_opt[branch_var].item()
                    floor_val = float(int(val))

                    # Left child: x_j <= floor(val)
                    ub_left = node.ub.clone()
                    ub_left[branch_var] = floor_val
                    if ub_left[branch_var] >= node.lb[branch_var] - 1e-9:
                        left = BBNode(neg_bound=-obj, depth=node.depth + 1,
                                      lb=node.lb.clone(), ub=ub_left,
                                      node_id=next_id)
                        next_id += 1
                        heapq.heappush(heap, left)

                    # Right child: x_j >= ceil(val)
                    lb_right = node.lb.clone()
                    lb_right[branch_var] = floor_val + 1.0
                    if lb_right[branch_var] <= node.ub[branch_var] + 1e-9:
                        right = BBNode(neg_bound=-obj, depth=node.depth + 1,
                                       lb=lb_right, ub=node.ub.clone(),
                                       node_id=next_id)
                        next_id += 1
                        heapq.heappush(heap, right)

            if self.verbose and nodes_explored % 500 == 0:
                elapsed = time.time() - start_time
                print(f"  Nodes: {nodes_explored}, open: {len(heap)}, "
                      f"best: {best_obj:.6f}, time: {elapsed:.2f}s")

        elapsed = time.time() - start_time

        if self.verbose:
            print(f"\n{'='*50}")
            print(f"  Branch and Bound complete")
            print(f"  Nodes explored : {nodes_explored}")
            print(f"  Device         : {self.device}")
            print(f"  Time           : {elapsed:.4f}s")
            if best_x is not None:
                print(f"  Optimal value  : {best_obj:.6f}")
                x_np = best_x.cpu().numpy().astype(int)
                print(f"  Optimal x      : {x_np}")
                Ax = self.A.cpu().numpy() @ x_np
                b_np = self.b.cpu().numpy()
                print(f"  Ax             : {Ax}")
                print(f"  b              : {b_np}")
                print(f"  Ax <= b        : {np.all(Ax <= b_np + 1e-4)}")
            else:
                print(f"  No feasible integer solution found.")
            print(f"{'='*50}")

        if best_x is not None:
            return best_obj, best_x.cpu().numpy().astype(int)
        return None, None
