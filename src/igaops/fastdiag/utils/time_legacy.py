from typing import List, Optional, Any
from time import time
import logging

from scipy import linalg as sclin
import numpy as np

from igaops.common import ParametricDirection
from igaops.operators import MatrixFree
from .time_template import SpTmFDTemplate
from .space_precond import SpaceFD

logger = logging.getLogger("ISOFEM.FASTDIAG")


class SpTimeFD(SpTmFDTemplate):
    """
    Class of space-time fast-diagonalization using block decomposition.
    This is a legacy class. The CPU time is at least twice the arrow-like FD.
    """

    def __init__(self, spacefd: SpaceFD):
        super().__init__(spacefd)
        self._schur_adv: np.ndarray = np.array([])
        self._schur_mass: np.ndarray = np.array([])
        self._schur_VSL: np.ndarray = np.array([])
        self._schur_VSR: np.ndarray = np.array([])

    @property
    def schur_adv(self):
        "Matrix S in qz decomposition"
        return self._schur_adv

    @property
    def schur_mass(self):
        "Matrix T in qz decomposition"
        return self._schur_mass

    @property
    def schur_VSL(self):
        "Matrix Q in qz decomposition"
        return self._schur_VSL

    @property
    def schur_VSR(self):
        "Matrix Z in qz decomposition"
        return self._schur_VSR

    def compute_time_schurdecomposition(self, time_quadrule: Any):
        Wt, Mt = self._compute_matrices(time_quadrule)

        S, T, Q, Z = sclin.qz(Wt, Mt, output="complex")
        self._schur_adv = S
        self._schur_mass = T
        self._schur_VSL = Q
        self._schur_VSR = Z

        self._advection_time_corrector = [1.0] * self.nbDoFsPerNode
        self._sptm_free_nodes = self._propagate_nodes_in_time()

    def add_scalar_time_correctors(
        self, advection_corrector: Optional[List[float]] = None
    ):

        def is_verified(entry):
            return isinstance(entry, (list, tuple)) and len(entry) == self.nbDoFsPerNode

        if advection_corrector is not None and is_verified(advection_corrector):
            self._advection_time_corrector = advection_corrector

    def apply(self, array_in: np.ndarray) -> np.ndarray:
        start = time()
        adv_corr = self.advection_time_corrector
        n3 = len(self.indices_by_dir[(0, ParametricDirection.TAU)])

        tail_shape = array_in.shape[1:]
        n1 = self.nbDoFsPerNode
        n2 = array_in.shape[0] // n1

        array_in = np.reshape(array_in, (n1, n2, -1))
        array_out = np.zeros_like(array_in)
        n4 = array_in.shape[2]

        for ii in range(n1):
            free_nodes = self.sptm_free_nodes[ii]
            array_to_apply = array_in[ii, free_nodes]

            active_columns = np.any(array_to_apply != 0.0, axis=0)
            if not np.any(active_columns):
                continue

            array_active = array_to_apply[:, active_columns]
            array_active = MatrixFree.apply(
                self.space_fd.eigenvec_by_dir_space[ii] + [self.schur_VSL.conj()],
                array_active,
                is_transpose=True,
            )

            # NOTE: Here, the order "F" has the meaning of slicing in time
            # so maybe it's not worth spending time in changing it to "C"
            array1_reshape = np.reshape(array_active, (-1, n3, n4), order="F")
            array2_reshape = np.zeros_like(array1_reshape)

            # FIXME: Could we apply multi-threading here since we have
            # to solve many independent triangular systems?
            eigenvalues = self.space_fd.space_eigenvalues[ii]
            for idx, row in enumerate(array1_reshape):
                mat = adv_corr[ii] * self.schur_adv + eigenvalues[idx] * self.schur_mass
                array2_reshape[idx] = sclin.solve_triangular(mat, row, lower=False)

            array_active = np.real(
                MatrixFree.apply(
                    self.space_fd.eigenvec_by_dir_space[ii] + [self.schur_VSR],
                    np.reshape(array2_reshape, (-1, n4), order="F"),
                    is_transpose=False,
                )
            )

            array_out[ii][np.ix_(free_nodes, active_columns)] = array_active

        logger.debug(
            f"Single patch fast-diagonalization in {time() - start:.2e} seconds"
        )
        return np.reshape(array_out, (-1, *tail_shape))

    def apply_transpose(self, array_in: np.ndarray) -> np.ndarray:
        start = time()
        adv_corr = self.advection_time_corrector
        n3 = len(self.indices_by_dir[(0, ParametricDirection.TAU)])

        tail_shape = array_in.shape[1:]
        n1 = self.nbDoFsPerNode
        n2 = array_in.shape[0] // n1

        array_in = np.reshape(array_in, (n1, n2, -1))
        array_out = np.zeros_like(array_in)
        n4 = array_in.shape[2]

        for ii in range(n1):
            free_nodes = self.sptm_free_nodes[ii]
            array_to_apply = array_in[ii, free_nodes]

            active_columns = np.any(array_to_apply != 0.0, axis=0)
            if not np.any(active_columns):
                continue

            array_active = array_to_apply[:, active_columns]
            array_active = MatrixFree.apply(
                self.space_fd.eigenvec_by_dir_space[ii] + [self.schur_VSR],
                array_active,
                is_transpose=True,
            )

            # NOTE: Here, the order "F" has the meaning of slicing in time
            # so maybe it's not worth spending time in changing it to "C"
            array1_reshape = np.reshape(array_active, (-1, n3, n4), order="F")
            array2_reshape = np.zeros_like(array1_reshape)

            # FIXME: Could we apply multi-threading here since we have
            # to solve many independent triangular systems?
            eigenvalues = self.space_fd.space_eigenvalues[ii]
            for idx, row in enumerate(array1_reshape):
                mat = adv_corr[ii] * self.schur_adv + eigenvalues[idx] * self.schur_mass
                array2_reshape[idx] = sclin.solve_triangular(mat.T, row, lower=True)

            array_active = np.real(
                MatrixFree.apply(
                    self.space_fd.eigenvec_by_dir_space[ii] + [self.schur_VSL.conj()],
                    np.reshape(array2_reshape, (-1, n4), order="F"),
                    is_transpose=False,
                )
            )

            array_out[ii][np.ix_(free_nodes, active_columns)] = array_active

        logger.debug(
            f"Single patch fast-diagonalization in {time() - start:.2e} seconds"
        )
        return np.reshape(array_out, (-1, *tail_shape))
