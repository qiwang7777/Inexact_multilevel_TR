#!/usr/bin/env python3
"""Compare Q=R, injection, lumped-L2, and energy restriction on saved MY iterates.

No IRMTR solve is run and no solver files are modified. Mismatch uses the same
coarse FE G_c and weighted-adjoint fine gradient restriction R as IRMTR.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from optimal_control.obstacle_mesh import mesh_level
from optimal_control.transfer_operators import p1_transfers
from optimal_control.iterate_restrictions import IterateRestrictionManager, MODES


def wnorm(v, w):
    v = np.asarray(v).ravel()
    return float(np.sqrt(max(0., np.dot(w, v*v))))


def make_solver_for_probe(coarse, fine, R, P):
    return SimpleNamespace(
        control_space='p1',
        levels=[SimpleNamespace(mesh=coarse),
                SimpleNamespace(mesh=fine, R=R, P=P)])


def compare_one(path, coarse, fine, R, managers, kappa_ml=.25, kappa_et=.2):
    with np.load(path) as ar:
        zf = np.asarray(ar['raw'], dtype=float).ravel()
        mu = float(ar['mu'])
    if len(zf) != len(fine.nodes):
        raise ValueError(f'{path}: incorrect fine DOF {len(zf)}')
    gf_smooth = np.asarray((fine.A @ zf - fine.load)/fine.W)
    gf_moreau = np.minimum(zf - fine.psi, 0.)/mu
    gf = gf_smooth + gf_moreau
    rgf_smooth = np.asarray(R @ gf_smooth).ravel()
    rgf_moreau = np.asarray(R @ gf_moreau).ravel()
    gf_norm = wnorm(gf, fine.W)
    stage = int(path.name.split('_stage_')[1].split('_')[0])
    result=[]
    for mode, manager in managers.items():
        zc=manager.apply(1,zf)
        gc_smooth=(coarse.A @ zc - coarse.load)/coarse.W
        gc_moreau=np.minimum(zc-coarse.psi,0.)/mu
        smooth=gc_smooth-rgf_smooth
        my=gc_moreau-rgf_moreau
        total=smooth+my
        zeta=wnorm(total,coarse.W)
        gc_norm=wnorm(gc_smooth+gc_moreau,coarse.W)
        result.append(dict(stage=stage,mu=mu,mode=mode,
                 zeta_smooth=wnorm(smooth,coarse.W),
                 zeta_moreau=wnorm(my,coarse.W),
                 zeta_total=zeta,
                 fine_gradient_norm=gf_norm,coarse_gradient_norm=gc_norm,
                 zeta_over_gf=zeta/max(gf_norm,1e-300),
                 ml_ratio=zeta/max(kappa_ml*gf_norm,1e-300),
                 passes_ml_without_delta=(zeta<=kappa_ml*gf_norm),
                 passes_et=(gc_norm>=kappa_et*gf_norm),
                 coarse_representation_error=wnorm(zf-P@zc,fine.W)))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,default=Path('obstacle_ml_diag_baseline'))
    ap.add_argument('--prefix',choices=['single','multi'],default='multi')
    ap.add_argument('--coarse-n',type=int,default=128)
    ap.add_argument('--fine-n',type=int,default=256)
    ap.add_argument('--stages',default='0,6,12,16',help='comma-separated or all')
    ap.add_argument('--kappa-ml',type=float,default=.25)
    ap.add_argument('--kappa-et',type=float,default=.2)
    ap.add_argument('--csv',type=Path,default=Path('obstacle_restriction_probe.csv'))
    args=ap.parse_args()
    if args.fine_n != 2*args.coarse_n:
        ap.error('require fine-n = 2 * coarse-n')
    coarse, fine = mesh_level(args.coarse_n), mesh_level(args.fine_n)
    R, P = p1_transfers(coarse,fine)
    solver=make_solver_for_probe(coarse,fine,R,P)
    managers={mode:IterateRestrictionManager(solver,mode) for mode in MODES}
    files=sorted(args.run_dir.glob(f'{args.prefix}_stage_*_mu_*.npz'))
    if args.stages.lower() != 'all':
        selected={int(x) for x in args.stages.split(',')}
        files=[f for f in files if int(f.name.split('_stage_')[1].split('_')[0]) in selected]
    if not files:
        ap.error('no matching saved raw-stage NPZ files found')
    all_rows=[]
    print('stage   mu          Q          smooth_gap    MY_gap        full_gap      zeta/||Gf||  ML_possible')
    for path in files:
        rows=compare_one(path,coarse,fine,R,managers,args.kappa_ml,args.kappa_et)
        all_rows.extend(rows)
        for row in rows:
            print(f'{row["stage"]:>3}   {row["mu"]:>10.3e}  '
                  f'{row["mode"]:>10}   {row["zeta_smooth"]:>10.3e}  '
                  f'{row["zeta_moreau"]:>10.3e}  {row["zeta_total"]:>10.3e}  '
                  f'{row["zeta_over_gf"]:>10.3e}    {row["passes_ml_without_delta"]}')
    args.csv.parent.mkdir(parents=True,exist_ok=True)
    with args.csv.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader(); writer.writerows(all_rows)
    print(f'Saved {args.csv}')
    print('ML_possible uses zeta <= kappa_ml*||Gf|| only; actual IRMTR also requires '
          'zeta <= kappa_ml*delta and the coarse-gradient threshold.')

if __name__=='__main__':
    main()
