from typing import Callable, Optional
import logging

import numpy as np

from .alm_template import ALM_Template, preconditioner_like

logger = logging.getLogger(__name__)


class AugmentedLagrange(ALM_Template):
    """
    Class of Augmented Lagrangian method.
    """

    def _solve_local_system(
        self,
        apply_T: Callable,
        rhs: np.ndarray,
        preconditioner: Optional[preconditioner_like],
        reuse: bool,
    ):
        "Solve the system A + rho C C^T"

        if (not reuse or self._local_solver is None) and preconditioner is not None:
            self._set_local_solver(preconditioner)

        def new_matvec(x: np.ndarray) -> np.ndarray:
            "Computes M11 x where M11 = (T + rho * C^T C)"
            CT_C_x = self.dual_matrix.T @ self.constraint_matrix @ x
            return apply_T(x) + self.lagrange_penalty * CT_C_x

        def new_precond(x: np.ndarray):
            if preconditioner is None:
                return x

            zz = preconditioner.apply(x)
            ss = np.asarray(self.constraint_matrix @ zz)
            ww = self.local_solver.solve(ss)
            tt = np.asarray(self.dual_matrix.T @ ww)
            uu = zz - preconditioner.apply(tt)
            return uu

        return self._get_loose_solution(new_matvec, rhs, new_precond)
