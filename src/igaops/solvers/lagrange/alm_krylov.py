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
        """
        Solve the system A_aug x = (A + rho B B^T) x = r_x as a linear system
        [A      B  ][x] = [rx]
        [B^T -I/rho][w]   [0 ]
        The preconditioner to this new system is:
        [I      0][P 0][I P^-1B^T]
        [BP^-1  I][0 S][0    I   ]
        where the Schur complement S = -(I/rho + B P^-1 B^T)
        """

        RHO = self.lagrange_penalty
        NR = len(self.constraint_vector)

        if (not reuse or self._local_solver is None) and preconditioner is not None:
            self._set_local_solver(preconditioner)

        def new_matvec(xw: np.ndarray):
            "Computes matvec product with [A, B^T; B, -I/rho]"
            x = xw[:-NR]
            w = xw[-NR:]
            mvup = apply_T(x) + self.dual_matrix.T @ w
            mvdw = self.constraint_matrix @ x - w / RHO
            return np.hstack((mvup, mvdw))

        def new_precond(rxw: np.ndarray):
            """
            Computes the matvec product with
            [I, 0; BP^-1, I][P, 0; 0, S][I, P^-1B^T; 0, I].
            Here S is the Schur complement written like:
            S = -I/rho - B P^-1 B^T.
            """
            if preconditioner is None:
                return rxw

            rx = rxw[:-NR]
            rw = rxw[-NR:]

            # Solve [I, 0; BP^-1, I]
            dx1 = rx
            P_dx1 = preconditioner.apply(dx1)
            dw1 = rw - self.constraint_matrix @ P_dx1

            # Solve [P, 0; 0, S]
            dx2 = P_dx1
            dw2 = -self.local_solver.solve(dw1)

            # Solve [I, P^-1B^T; 0, I]
            dw = dw2
            dx = dx2 - preconditioner.apply(self.dual_matrix.T @ dw)

            return np.hstack((dx, dw))

        new_rhs = np.hstack((rhs, np.zeros(NR)))
        return self._get_loose_solution(new_matvec, new_rhs, new_precond)[:-NR]
