"""Separate fine-to-coarse *iterate* restrictions for the P1 obstacle benchmark.

This module deliberately NEVER replaces:
  - the weighted-adjoint gradient restriction R = Wc^{-1} P.T Wf,
  - nodal prolongation P,
  - the Galerkin Hessian Bc = R Bf P.

Modes for zc = Q zf:
  adjoint:  Q = R                     (original reference method)
  injection: coarse-vertex samples    (QI P = I)
  l2:       (P.T Wf P)^{-1} P.T Wf   (lumped L2 projection)
  energy:   (P.T Af P)^{-1} P.T Af   (elliptic energy projection)

The two projection solvers cache sparse LU factorizations.  Since the
obstacle energy A is SPD, the energy projection is well defined.
"""
from __future__ import annotations

import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

MODES = ("adjoint", "injection", "l2", "energy")


def _injection_indices(coarse, fine):
    nc, nf = int(coarse.n), int(fine.n)
    if nf != 2 * nc:
        raise ValueError("Injection requires nested 2:1 Cartesian grids")
    expected_c = (nc + 1)**2
    expected_f = (nf + 1)**2
    if len(coarse.nodes) != expected_c or len(fine.nodes) != expected_f:
        raise ValueError("Unexpected node counts for structured P1 meshes")
    indices = np.arange(expected_f).reshape(nf + 1, nf + 1)[::2, ::2].ravel()
    if not np.allclose(fine.nodes[indices], coarse.nodes, rtol=0, atol=1e-12):
        raise ValueError("Coarse and fine node ordering is not compatible with injection")
    return indices


class IterateRestrictionManager:
    """Install as solver._iterate_restrict(ell, z); ell is fine-level index.

    We precompute restriction operators only once for all continuation stages.
    build_seconds includes LU factorizations and is recorded in runner wall time.
    """
    def __init__(self, solver, mode="adjoint"):
        if mode not in MODES:
            raise ValueError(f"Unknown iterate restriction {mode!r}; choose {MODES}")
        if getattr(solver, "control_space", None) != "p1":
            raise ValueError("These iterate restrictions are intended for P1 obstacle meshes")
        self.mode = mode
        self.operators = {}
        self.build_seconds = 0.0
        self.apply_seconds = 0.0
        self.applications = 0
        t0 = time.perf_counter()
        for ell in range(1, len(solver.levels)):
            fine_level = solver.levels[ell]
            coarse = solver.levels[ell - 1].mesh
            fine = fine_level.mesh
            R = fine_level.R
            P = fine_level.P
            if mode == "adjoint":
                apply = lambda z, R=R: np.asarray(R @ z).ravel()
            elif mode == "injection":
                idx = _injection_indices(coarse, fine)
                apply = lambda z, idx=idx: np.asarray(z)[idx].copy()
            elif mode == "l2":
                # W_f is diagonal, but P.T W_f P is not diagonal.
                Wf = np.asarray(fine.W, dtype=float)
                C = (P.T @ sp.diags(Wf) @ P).tocsc()
                factor = splu(C)
                apply = lambda z, P=P, Wf=Wf, factor=factor: factor.solve(
                    np.asarray(P.T @ (Wf * z)).ravel())
            else:
                Af = fine.A.tocsr()
                C = (P.T @ Af @ P).tocsc()
                factor = splu(C)
                apply = lambda z, P=P, Af=Af, factor=factor: factor.solve(
                    np.asarray(P.T @ (Af @ z)).ravel())
            self.operators[ell] = (apply, P.shape[1], P.shape[0])
        self.build_seconds = time.perf_counter() - t0

    def apply(self, ell, z):
        t0 = time.perf_counter()
        func, nc, nf = self.operators[ell]
        z = np.asarray(z, dtype=float).ravel()
        if z.size != nf:
            raise ValueError(f"Fine iterate has {z.size} entries, expected {nf}")
        out = np.asarray(func(z), dtype=float).ravel()
        if out.size != nc or not np.all(np.isfinite(out)):
            raise RuntimeError("Iterate restriction returned invalid coarse coefficients")
        self.applications += 1
        self.apply_seconds += time.perf_counter() - t0
        return out


def install_iterate_restriction(solver, mode="adjoint"):
    """Register independent Q for the ONE coarse-iterate assignment in irmtr.py.

    Requires the accompanying one-line core patch; existing solver classes
    not configured this way continue using R @ z, unchanged.
    """
    manager = IterateRestrictionManager(solver, mode)
    solver._iterate_restrict = manager.apply
    return manager
