"""Per 0.04 um bin: in/out-of-transit depth of the column sums (rows 10-20) minus SOSS, for the
CRDS correction of the groups kept and the models of wasp39_charge_sharing.py (its JSON); the
same estimator for all (median ramps, 1 - in/out; deeper than a fitted depth by ~1000-2000 ppm,
so only the scatter between bins compares). Run after wasp39_charge_sharing.py.
  python wasp39_charge_sharing_bins.py
"""
import sys, json; sys.path.insert(0,'tests'); import _support
import numpy as np
from astropy.io import fits
from transitspectroscopy.core.linearity import SelfLinearity
R='validation/runs/wasp39/'
cube=np.load(R+'prism/joint_cube.npy',mmap_mode='r')
seg = np.cumsum([0, 5400, 5400, 5350, 5350])
inside = np.arange(seg[2] + 500, seg[2] + 3500)
outside = np.r_[seg[0] + 1000:seg[1], seg[3] + 1000:seg[4]]
kept=np.load(R+'prism/trunc_groups.npy')[9:22,40:206]
from pathlib import Path
CRDS = Path.home()/'crds_cache/references/jwst/nirspec/jwst_nirspec_linearity_0024.fits'
lin = fits.getdata(CRDS, 'COEFFS').astype(float)
lin = lin[:, 959 - 895 + 9:959 - 895 + 22, 1024 + 40:1024 + 206]
xo=np.median(cube[outside],0); xi=np.median(cube[inside],0)
def colsums(h):
    out={}
    for name,x in (('o',xo),('i',xi)):
        g=h(x); r=np.zeros(g.shape[1:])
        for kk in range(2,6):
            tc=np.arange(kk)-(kk-1)/2
            r=np.where(kept==kk, np.tensordot(tc,g[:kk],axes=(0,0))/np.sum(tc**2), r)
        out[name]=r[1:12].sum(0)
    return out['i'],out['o']
methods={'CRDS (group cut)':colsums(lambda x: sum(lin[j]*x**j for j in range(len(lin))))}
res=json.load(open('validation/wasp39/results/prism_charge_sharing.json'))
for k,v in res.items():
    if k.startswith('test 1'): continue
    methods[k]=(np.array(v['lambda_in_columns']),np.array(v['lambda_out_columns']))
spec=np.load(R+'prism/spec_trunccrds_seg001.npz'); x=spec['x']; w=spec['wavelengths']
wl=np.full(166,np.nan)
for c in range(166):
    i=np.nonzero(x==c+40)[0]
    if len(i): wl[c]=w[i[0]]
so={o:np.load(R+f'soss/spectrum_self_ld_order{o}.npz') for o in (1,2)}
sd={round(e,2):d for o in (2,1) for e,d in zip(so[o]['edges'][:-1],so[o]['depth'])}
edges=np.round(np.arange(0.60,2.0801,0.04),2)
print('per 0.04 um bin: offline depth - SOSS (ppm); mean and rms after removing the mean')
for name,(li,lo) in methods.items():
    for lo_b,hi_b in ((0.64,0.86),(0.86,1.70),(1.70,2.06)):
        diffs=[]
        for e in edges:
            if e<lo_b-1e-9 or e>=hi_b-1e-9 or e not in sd or not np.isfinite(sd[e]): continue
            m=(wl>=e)&(wl<e+0.04)
            if not m.any(): continue
            diffs.append(1e6*((1-li[m].sum()/lo[m].sum())-sd[e]))
        d=np.array(diffs)
        print(f'  {name[:62]:62s} {lo_b}-{hi_b}: n {len(d):2d} mean {d.mean():+6.0f} '
              f'rms {d.std():5.0f}')
