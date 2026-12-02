"""Plots for the P1 obstacle IRMTR / Moreau--Yosida benchmark.

Keeps the original 2D diagnostic figures and adds a publication-ready figure
with two horizontal 3D panels for each available solution:
    (a) numerical solution u_h;
    (b) obstacle psi_h with approximate contact nodes.

Compatible with make_plots(data, out, *, source_dir=None, show=False) and
with the benchmark's --replot-data workflow.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np


# Adjust these two constants for presentation only; the solver is unchanged.
CONTACT_TOL = 1.0e-6
MAX_SURFACE_GRID = 110   # Limits 3D plot complexity on regular P1 meshes.
MAX_CONTACT_POINTS = 2500


def _regular_grid(nodes, field, max_grid=MAX_SURFACE_GRID):
    """Return (X, Y, Z) for a complete rectangular nodal grid, else None.

    This is only a plotting optimization: all contact nodes and all original
    solution values remain untouched. Unstructured meshes use plot_trisurf.
    """
    nodes = np.asarray(nodes, dtype=float)
    field = np.asarray(field, dtype=float).reshape(-1)
    if len(nodes) != len(field) or nodes.shape[1] != 2:
        return None

    # Rounding groups numerically identical mesh coordinates safely.
    ux, ix = np.unique(np.round(nodes[:, 0], 12), return_inverse=True)
    uy, iy = np.unique(np.round(nodes[:, 1], 12), return_inverse=True)
    nx, ny = len(ux), len(uy)
    if nx * ny != len(field) or nx < 2 or ny < 2:
        return None
    loc = iy * nx + ix
    if np.unique(loc).size != len(loc):
        return None

    Z = np.empty((ny, nx), dtype=float)
    Z[iy, ix] = field
    sx = max(1, int(np.ceil((nx - 1) / (max_grid - 1))))
    sy = max(1, int(np.ceil((ny - 1) / (max_grid - 1))))
    x_idx = np.unique(np.r_[np.arange(0, nx, sx), nx - 1])
    y_idx = np.unique(np.r_[np.arange(0, ny, sy), ny - 1])
    X, Y = np.meshgrid(ux[x_idx], uy[y_idx])
    return X, Y, Z[np.ix_(y_idx, x_idx)]


def _draw_3d_field(ax, nodes, triangles, field, *, cmap):
    """Plot actual P1 values as a surface, using a fast regular-grid path."""
    sampled = _regular_grid(nodes, field)
    if sampled is not None:
        X, Y, Z = sampled
        surf = ax.plot_surface(
            X, Y, Z, cmap=cmap, linewidth=0, antialiased=True,
            rstride=1, cstride=1, shade=False,
        )
    else:
        # Works on general triangular P1 meshes (may be slower for fine grids).
        surf = ax.plot_trisurf(
            nodes[:, 0], nodes[:, 1], np.asarray(field),
            triangles=np.asarray(triangles, dtype=int),
            cmap=cmap, linewidth=0, antialiased=True,
        )
    ax.set_xlabel(r'$x_1$', labelpad=5)
    ax.set_ylabel(r'$x_2$', labelpad=5)
    ax.view_init(elev=27, azim=-62)
    ax.set_box_aspect((1, 1, 0.65))
    return surf


def _plot_3d_solution_contact(solution, out, key, *, show=False):
    """Save one figure with two side-by-side 3D axes (PNG and PDF)."""
    import matplotlib.pyplot as plt

    required = ('nodes', 'triangles', 'z', 'psi')
    missing = [k for k in required if k not in solution]
    if missing:
        print(f"Skipping 3D plot for {key}: missing {missing}")
        return

    nodes = np.asarray(solution['nodes'], dtype=float)
    triangles = np.asarray(solution['triangles'], dtype=int)
    u = np.asarray(solution['z'], dtype=float).reshape(-1)
    psi = np.asarray(solution['psi'], dtype=float).reshape(-1)
    if nodes.ndim != 2 or nodes.shape[1] != 2:
        raise ValueError(f'{key}: expected nodes of shape (N, 2)')
    if u.size != nodes.shape[0] or psi.size != nodes.shape[0]:
        raise ValueError(f'{key}: z and psi must have one value per node')

    # Absolute tolerance only: default np.isclose has an additional rtol.
    contact = np.abs(u - psi) <= CONTACT_TOL
    contact_idx = np.flatnonzero(contact)
    if contact_idx.size > MAX_CONTACT_POINTS:
        # Draw an evenly spaced representative subset for legibility.
        take = np.linspace(0, contact_idx.size - 1,
                           MAX_CONTACT_POINTS, dtype=int)
        contact_idx = contact_idx[take]

    fig = plt.figure(figsize=(13.8, 5.7), constrained_layout=True)
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')

    # (a) Numerical solution, named z in the data but denoted u_h in the paper.
    surf1 = _draw_3d_field(ax1, nodes, triangles, u, cmap='viridis')
    ax1.set_title(r'(a) Numerical solution $u_h$', pad=14)
    ax1.set_zlabel(r'$u_h$', labelpad=4)
    fig.colorbar(surf1, ax=ax1, shrink=0.60, pad=0.08)

    # (b) Obstacle surface and the *approximate* contact nodes of the
    # saved feasible solution. This is not a verified KKT active set.
    surf2 = _draw_3d_field(ax2, nodes, triangles, psi, cmap='plasma')
    if contact_idx.size:
        ax2.scatter(
            nodes[contact_idx, 0], nodes[contact_idx, 1],
            psi[contact_idx],
            color='crimson', s=7, alpha=0.95,
            depthshade=False, label='Approximate contact nodes',
        )
        ax2.legend(loc='upper left', fontsize=8)
    ax2.set_title(r'(b) Obstacle $\psi_h$ and contact region', pad=14)
    ax2.set_zlabel(r'$\psi_h$', labelpad=4)
    fig.colorbar(surf2, ax=ax2, shrink=0.60, pad=0.08)

    for suffix in ('png', 'pdf'):
        fig.savefig(
            out / f'obstacle_{key}_solution_contact_3d.{suffix}',
            dpi=200, bbox_inches='tight',
        )
    if not show:
        plt.close(fig)


def make_plots(data, out, *, source_dir=None, show=False):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = out if source_dir is None else Path(source_dir)
    results = data['results']
    if not results:
        return

    def save(name):
        plt.tight_layout()
        plt.savefig(out / name, dpi=160, bbox_inches='tight')
        if not show:
            plt.close()

    # 1. Certified smoothed-gradient residual across all finest-level steps.
    plt.figure(figsize=(8, 4.8))
    for result in results:
        maxlevel = 0 if result['key'] == 'single' else len(data['mesh_ns']) - 1
        rows = [r for r in result['trace'] if r['level'] == maxlevel]
        if rows:
            y = np.array([r['certified_residual'] for r in rows], float)
            plt.semilogy(np.arange(1, len(y) + 1), np.maximum(y, 1e-15),
                         label=result['method'])
    plt.xlabel('Finest-level trust-region iterations')
    plt.ylabel(r'Smoothed gradient norm $\|G_\mu\|_W$ (varying $\mu$)')
    plt.title('Single-level versus multilevel: inner convergence')
    plt.grid(alpha=.2)
    if plt.gca().has_data():
        plt.legend()
    save('obstacle_convergence.png')

    # 2. Original problem's stationarity_upper field, as in the original code.
    # Important: check whether this corresponds to the run's --stop-on setting.
    plt.figure(figsize=(8, 4.8))
    for result in results:
        st = result['stages']
        if st:
            plt.loglog([r['mu'] for r in st],
                       np.maximum([r['stationarity_upper'] for r in st], 1e-15),
                       marker='o', label=result['method'])
    plt.axhline(data['eps'], linestyle='--', color='gray', label='target eps')
    plt.gca().invert_xaxis()
    plt.xlabel(r'Moreau parameter $\mu$')
    plt.ylabel('Projected-gradient residual at feasible iterate')
    plt.title('Original constrained stationarity by Moreau stage')
    plt.grid(alpha=.2)
    plt.legend()
    save('obstacle_moreau_continuation.png')

    # 3. Iterations for each continuation stage.
    plt.figure(figsize=(8, 4.8))
    for result in results:
        st = result['stages']
        if st:
            plt.plot([r['mu'] for r in st],
                     [r['inner_iterations'] for r in st],
                     marker='o', label=result['method'])
    plt.gca().invert_xaxis()
    plt.xscale('log')
    plt.xlabel(r'Moreau parameter $\mu$')
    plt.ylabel('Inner iterations')
    plt.title('Trust-region work by continuation stage')
    plt.grid(alpha=.2)
    if plt.gca().has_data():
        plt.legend()
    save('obstacle_iterations_by_mu.png')

    # 4. Trust-region radius history.
    plt.figure(figsize=(8, 4.8))
    for result in results:
        maxlevel = 0 if result['key'] == 'single' else len(data['mesh_ns']) - 1
        rows = [r for r in result['trace'] if r['level'] == maxlevel]
        if rows:
            plt.semilogy(np.arange(1, len(rows) + 1),
                         np.maximum([r['delta'] for r in rows], 1e-15),
                         label=result['method'])
    plt.xlabel('Finest-level iteration')
    plt.ylabel('Trust-region radius')
    plt.title('Trust-region radius history')
    plt.grid(alpha=.2)
    if plt.gca().has_data():
        plt.legend()
    save('obstacle_radius_history.png')

    # 5. Spatial plots: preserve the original 2D figures and add combined 3D.
    solutions = {}
    for result in results:
        key = result['key']
        path = source / f'obstacle_{key}_solution.npz'
        if not path.is_file():
            print(f'No saved solution for {key}: {path}')
            continue
        with np.load(path) as arr:
            s = {k: arr[k].copy() for k in arr.files}
        solutions[key] = s
        triang = mtri.Triangulation(s['nodes'][:, 0],
                                   s['nodes'][:, 1], s['triangles'])

        for field, label in (
            ('z', 'Feasible obstacle solution'),
            ('psi', 'Obstacle'),
            ('forcing', r'Forcing $g(x)$'),
            ('diffusion', r'Diffusion coefficient $a(x)$'),
        ):
            if field not in s:
                continue
            plt.figure(figsize=(6, 5))
            plt.tripcolor(triang, s[field], shading='gouraud')
            plt.colorbar(label=label)
            plt.axis('equal')
            plt.xlabel(r'$x_1$')
            plt.ylabel(r'$x_2$')
            plt.title(result['method'] + ': ' + label)
            save(f'obstacle_{key}_{field}.png')

        if 'z' in s and 'psi' in s:
            # Original 2D nodal contact indicator, retained for compatibility.
            plt.figure(figsize=(6, 5))
            is_contact = (np.abs(s['z'] - s['psi']) <= CONTACT_TOL)
            plt.tripcolor(triang, is_contact.astype(float),
                          shading='flat', vmin=0, vmax=1)
            plt.colorbar(label='Contact indicator (nodal approximate)')
            plt.axis('equal')
            plt.xlabel(r'$x_1$')
            plt.ylabel(r'$x_2$')
            plt.title(result['method'] + ': contact set')
            save(f'obstacle_{key}_contact.png')

            # New: exactly two 3D panels arranged horizontally.
            _plot_3d_solution_contact(s, out, key, show=show)

    # 6. Difference of final feasible solutions (same nodal grid required).
    if 'single' in solutions and 'multi' in solutions:
        s, m = solutions['single'], solutions['multi']
        if np.array_equal(s['nodes'], m['nodes']):
            triang = mtri.Triangulation(m['nodes'][:, 0],
                                       m['nodes'][:, 1], m['triangles'])
            plt.figure(figsize=(6, 5))
            plt.tripcolor(triang, m['z'] - s['z'], shading='gouraud')
            plt.colorbar(label='Multilevel minus single-level')
            plt.axis('equal')
            plt.xlabel(r'$x_1$')
            plt.ylabel(r'$x_2$')
            plt.title('Final feasible solution difference')
            save('obstacle_solution_difference.png')

    if show:
        plt.show()
