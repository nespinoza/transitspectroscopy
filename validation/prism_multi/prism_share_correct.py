"""Correct the ramps of every WASP-39 b PRISM integration with the detector model fitted out of
transit (prism_share_model.py), so that the standard jump detection and ramp fitting can be run
on them as in a normal reduction.

The detector model is a forward model (light in, recorded ramp out) and moves charge between
pixels, so the correction needs the light of each integration first. That light is modelled as
the out-of-transit light of the fit scaled per column (transit, wavelength-dependent drifts) and
shifted across the rows (jitter): lambda = (lambda_out + dy d lambda_out/d row) s_column. It is
solved by linear least squares about the nearest of a few precomputed scalings (anchors), then
the exact model gives the correction:

  corrected = data - [model(lambda) - lambda t],

which keeps the noise and cosmic rays of the data and leaves the ramp a linear detector would
have recorded. Region pixels only (the ring is not modelled); preprocessing as in
prism_reduce_ramps.py (CRDS superbias, background-row median per integration, group, column).

  python prism_share_correct.py <uncal.fits> <fit npz> <out.npz> [ROOM0 of the fit (0.01)]
      [fixed Q_on of the fit; - for free] [first column (100)] [last column + 1 (113)]
      [integrations (all; for tests)]
"""
import sys, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prism_share_model as M                                        # noqa: E402
from prism_reduce_ramps import references                           # noqa: E402

ANCHORS = (1.0, 0.989, 0.978)          # column scalings the least squares are linearised about
SIGMA_READ, GAIN = 7.07, 1.40          # DN per read, electrons per DN (prism_noise.py)
CHUNK = 200


def detector_model(fit_npz, col_range):
    """Detector of a fit and the map from (s_columns, dy) to the recorded ramp."""
    P = M.prepare('runs/prism_multi', col_range)
    prob = M.Problem(P, M.DATASETS)
    v = prob.unpack(jnp.asarray(np.load(fit_npz)['theta']))
    b, g, full, knee, bloom = prob.physical(v)
    i_w = M.DATASETS.index('wasp39')
    tau, n_sub = float(v['tau'][i_w]), prob.n_sub['wasp39']
    lam = prob.lam(v, 'wasp39')
    dlam = jnp.gradient(lam, axis=0)
    nc = lam.shape[1]
    bias = np.asarray(prob.put(jnp.zeros(prob.shape), 60.*v['e_bias_wasp39']))

    def light(theta):
        s = jnp.concatenate([theta[:1], theta[:nc - 2], theta[nc - 3:nc - 2]])  # ring = neighbour
        return (lam + theta[-1]*dlam)*s[None, :]

    def ramp(theta, n_groups):
        return M.simulate(light(theta), b, g, full, knee, bloom, n_groups, n_sub, tau)
    return P, light, ramp, bias, tau, nc


def main():
    path, fit_npz, out = sys.argv[1:4]
    if len(sys.argv) > 4:
        M.ROOM0 = float(sys.argv[4])
    if len(sys.argv) > 5 and sys.argv[5] != '-':
        M.Q_ON_FIX = float(sys.argv[5])
    col_range = (int(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (100, 113)
    limit = int(sys.argv[8]) if len(sys.argv) > 8 else None
    t0 = time.time()
    header = fits.getheader(path)
    n_groups = header['NGROUPS']
    P, light, ramp, bias, tau, nc = detector_model(fit_npz, col_range)
    r0, c0 = P['r0'], P['c0']
    nr = P['shape'][0]
    use = P['use']
    sim = jax.jit(lambda th: ramp(th, n_groups))
    jac = jax.jit(jax.jacfwd(lambda th: ramp(th, n_groups)))
    times = np.arange(1, n_groups + 1) + tau                 # group ends since reset
    # anchors: model ramp, Jacobian, weights (increments of the use pixels) and LS operator
    anchors = []
    for s in ANCHORS:
        th = jnp.r_[jnp.full(nc - 2, s), 0.]
        x = np.asarray(sim(th))
        J = np.asarray(jac(th))
        inc = np.diff(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), axis=0)[:, use]
        Jinc = np.diff(np.concatenate([np.zeros((1,) + J.shape[1:]), J]), axis=0)[:, use]
        w = 1/(2*SIGMA_READ**2 + np.maximum(inc, 0)/GAIN)
        A = Jinc.reshape(-1, nc - 1)*np.sqrt(w.reshape(-1, 1))
        K = np.linalg.solve(A.T @ A, A.T*np.sqrt(w.reshape(1, -1)))
        anchors.append(dict(theta=np.asarray(th), inc=inc.ravel(), K=K))
    group1 = np.asarray(sim(jnp.r_[jnp.ones(nc - 2), 0.]))[0]
    rows_lc = slice(10 - r0, 21 - r0)
    g1_use = use[rows_lc]
    print(f'anchors ready; {time.time() - t0:.0f} s', flush=True)
    # data: preprocessing of prism_reduce_ramps.py, cropped to the window
    refs = references(header)
    bias_full = fits.getdata(refs['superbias'], 'SCI').astype(np.float32)
    if bias_full.shape != (header['SUBSIZE2'], header['SUBSIZE1']):
        sr, sc = header['SUBSTRT2'] - 1, header['SUBSTRT1'] - 1
        bias_full = bias_full[sr:sr + header['SUBSIZE2'], sc:sc + header['SUBSIZE1']]
    background_rows = np.r_[0:5, 27:32]
    rows, cols = slice(r0, r0 + nr), slice(c0, c0 + nc)
    raw_all, corr_all, theta_all, resid_all = [], [], [], []
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdul:
        sci = hdul['SCI']
        bzero = sci.header.get('BZERO', 0)
        n = sci.shape[0] if limit is None else min(limit, sci.shape[0])
        first = header['INTSTART'] - 1
        int_times = hdul['INT_TIMES'].data
        for start in range(0, n, CHUNK):
            raw = np.asarray(sci.data[start:min(start + CHUNK, n)], dtype=np.float32) + bzero
            background = raw[:, :, background_rows] - bias_full[background_rows]
            raw = raw[:, :, rows, cols] - bias_full[rows, cols]
            raw -= np.median(background, axis=2, keepdims=True)[..., cols]
            inc = np.diff(np.concatenate([np.zeros((len(raw), 1) + raw.shape[2:]), raw], 1),
                          axis=1)
            inc[:, 0] -= bias
            # nearest anchor from the group-1 light of rows 10-20 (nearly linear there)
            s_est = (raw[:, 0, rows_lc] - bias[rows_lc])[:, g1_use].sum(1)/group1[rows_lc][
                g1_use].sum()
            pick = np.abs(np.asarray(ANCHORS)[None] - s_est[:, None]).argmin(1)
            for k, raw_k in enumerate(raw):
                a = anchors[pick[k]]
                d = inc[k][:, use].ravel() - a['inc']
                d = np.where(np.abs(d) < 5e3, d, 0.)          # cosmic rays: no pull
                th = a['theta'] + a['K'] @ d
                x = np.asarray(sim(jnp.asarray(th)))
                lin = np.asarray(light(jnp.asarray(th)))[None]*times[:, None, None]
                corr_all.append(raw_k - (x - lin))
                resid_all.append(float(np.std((raw_k - bias - x)[:, use])))
                theta_all.append(th)
            raw_all.append(raw)
            print(f'integrations {first + start}-{first + start + len(raw) - 1} of '
                  f'{first + n - 1}; {time.time() - t0:.0f} s', flush=True)
    part = str(out).removesuffix('.npz') + '.part.npz'
    np.savez_compressed(part, corrected=np.asarray(corr_all, np.float32),
                        raw=np.concatenate(raw_all).astype(np.float32),
                        theta=np.asarray(theta_all), resid_rms=np.asarray(resid_all),
                        integration=first + np.arange(n),
                        mid_time=int_times['int_mid_BJD_TDB'][:n], use=use, r0=r0, c0=c0,
                        bias=bias, tgroup=header['TGROUP'], fit=fit_npz)
    Path(part).replace(out)
    print(f'saved {out}; {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
