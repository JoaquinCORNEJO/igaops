from typing import Callable, Optional, List, Tuple
from abc import abstractmethod
import logging

import numpy as np

from igaops.solvers.linear_solver import LinearSolver

from .schur_solver import SchurSolver
from .template import Template, preconditioner_like

logger = logging.getLogger(__name__)


class ALM_Template(Template):
    """
    Class of Augmented Lagrangian method.
    """

    # Choose a very loose tolerance and few iterations
    # Eventually we can modify this choice in children
    loose_solver = LinearSolver(
        tolerance=1e-3,
        maxiters=25,
        linear_type="gmres",
        verbose=False,
    )

    @property
    def local_solver(self) -> SchurSolver:
        "Local solver"
        if self._local_solver is None:
            raise RuntimeError("Local solver is undefined")
        return self._local_solver

    @property
    def is_penalty_necessary(self):
        return True

    @property
    def inner_residual(self) -> List[np.ndarray]:
        "Inner residual"
        if self._inner_residual is None:
            self._inner_residual = []
        return self._inner_residual

    def _get_loose_solution(self, apply_M: Callable, x: np.ndarray, apply_P: Callable):
        return self.loose_solver.solve(apply_M, x, apply_P).solution

    def _set_local_solver(self, preconditioner: preconditioner_like):
        self._local_solver = SchurSolver(
            P=preconditioner,
            B=self.dual_matrix,
            C=self.constraint_matrix,
            mu=1.0 / self.lagrange_penalty,
            solver_type="lu",
        )

    def compute_residual_lag(
        self,
        current_res: np.ndarray,
        lagrange_multiplier: np.ndarray,
        current_sol: Optional[np.ndarray],
    ):
        if not isinstance(current_sol, np.ndarray):
            raise TypeError("Current solution should be array in ALM.")

        # Current residual =  f - A @ U
        updated_res = current_res.copy()

        # For Lagrange residual f - A @ U - C^T @ lambda + rho C^T @ (g - C u)
        updated_res -= self.dual_matrix.T @ lagrange_multiplier

        rho = self.lagrange_penalty
        res_lam = self._compute_dual_residual(current_sol)
        updated_res += rho * (self.dual_matrix.T @ res_lam)

        return updated_res

    def compute_increment_lag(
        self,
        apply_T: Callable,
        preconditioner: Optional[preconditioner_like],
        lagrange_res: np.ndarray,
        current_sol: np.ndarray,
        reuse: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:

        RHO = self.lagrange_penalty
        NR = len(self.constraint_vector)
        residual = lagrange_res.copy()
        solution = current_sol.copy()

        def matvec_alm(z: np.ndarray) -> np.ndarray:
            "Computes y = [T x + C^T (rho C x + lam); C x]. Here z = (x, lam)"
            mvup = apply_T(z[:-NR])
            mvdw = self.constraint_matrix @ z[:-NR]
            mvup += self.dual_matrix.T @ (RHO * mvdw + z[-NR:])
            return np.hstack((mvup, mvdw))

        def preconditioner_alm(rz: np.ndarray) -> np.ndarray:
            """
            Apply a preconditioner for the ALM matrix: [M11, C^T; 0, -I/rho]
            Here M11 is solved with a loose tolerance using preconditioner P.
            """
            if preconditioner is None:
                return rz

            dlam = -RHO * rz[-NR:]
            rhs_x = rz[:-NR] - self.dual_matrix.T @ dlam
            dx = self._solve_local_system(apply_T, rhs_x, preconditioner, reuse)
            self.inner_residual.append(self.loose_solver.last_simulation.residual)
            return np.hstack((dx, dlam))

        res_lam = self._compute_dual_residual(solution)
        res = np.hstack((residual, res_lam))
        delta = self._get_solution(matvec_alm, res, preconditioner_alm)

        if self.verbose:
            self.send_message()

        return delta[:-NR], delta[-NR:]

    def send_message(self):
        logger.info(f"Loose solver info : {self.loose_solver}")
        message = "\nIT. | NO. MATVEC | LAST RESIDUAL\n"
        for i, x in enumerate(self.inner_residual):
            message += f"{i} \t {len(x) - 1} \t {x[-1]:.1e} \n"
        logger.info(f"Residuals of loose solver: {message}")

    @abstractmethod
    def _solve_local_system(
        self,
        apply_T: Callable,
        rhs: np.ndarray,
        preconditioner: Optional[preconditioner_like],
        reuse: bool,
    ):
        raise NotImplementedError("To implement in children")
