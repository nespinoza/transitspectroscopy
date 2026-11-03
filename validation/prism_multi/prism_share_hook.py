"""Stage 2 with the non-linearity split as the CRDS files and our ramps say it should be: one
curve shared by every pixel, plus a per-pixel amplitude of the high-charge "hook".

Why: per-pixel differences of the CRDS non-linearity repeat between the two files (0024, 0022)
and between our visits only above ~20 kDN, and there they are mostly one shape (the first
shared mode of the two files' pixel deviations, prism_crds_chebyshev.py), a hook that is ~0
below 10 kDN and rises to ~0.01 in f_g at 55 kDN. Below 20 kDN the differences are noise. So:

  f_g,p(Q) = mean CRDS 0024 curve + GLOB_SCALE sum_k c_k (T_k(x) - T_k(-1))
             + HOOK_AMP sum_m e_hook[m, p] mode_m(Q),     x = 2Q/55k - 1, k = 1..6,

with c_k (g_glob, 6 global, prior N(0, 3)) and e_hook (N_HOOK per pixel, prior N(0, 1.5)); the
modes are normalised to 1 at their largest. Everything else as stage 2 (per-pixel sharing,
full well, exponential refusal, spill split, halo). As the model stores f_g as u^1..u^6
coefficients (u = Q/U), the Chebyshev terms and the modes are converted to that basis.

  python prism_share_hook.py <out prefix> <start npz> <iterations> [first col (100)]
      [last col + 1 (113)]
The start is a stage-2 fit (_fit.npz of prism_share_model.py: its fitted per-pixel f_g curves
are projected on the new terms) or an earlier run of this script (resumed).
Run from validation/. Saves <prefix>_ckpt.npz per iteration and <prefix>.npz (theta, chi2 per
dataset, b, g, full, bloom, e_hook map, globals).
PRISM_NHOOK: hook modes per pixel (1); PRISM_HOOK_PRIOR: prior width of the amplitudes (1.5);
PRISM_HOOK_ZERO=1: start the amplitudes at zero.
"""
import sys, os, json, time
from pathlib import Path
import numpy as np
from numpy.polynomial import chebyshev as C
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault('PRISM_DATASETS', 'all')
os.environ.setdefault('PRISM_GHOST_BASE', 'crds')
os.environ.setdefault('PRISM_NGHOST', '6')
os.environ.setdefault('PRISM_REFUSAL', 'exp')
os.environ.setdefault('PRISM_HALO', '1')
import prism_share_model as M                                        # noqa: E402
import prism_crds_chebyshev as CC                                    # noqa: E402

N_HOOK = int(os.environ.get('PRISM_NHOOK', '1'))
# prior width of e_hook; PRISM_HOOK_ZERO=1: a resumed start with the hook amplitudes at zero
HOOK_PRIOR = float(os.environ.get('PRISM_HOOK_PRIOR', '1.5'))
HOOK_ZERO = os.environ.get('PRISM_HOOK_ZERO', '0') == '1'
HOOK_AMP, GLOB_SCALE = 0.01, 0.02       # f_g per unit e_hook (at the mode's peak), per c_k
MODES = Path('runs/prism_multi/crds_hook_modes.npz')


def hook_modes():
    """Shared modes of the 0024 and 0022 pixel deviations (0024 side, on CC.Q), normalised to
    a largest value of +1; cached."""
    if MODES.exists():
        return np.load(MODES)['modes']
    a, ok_a = CC.ghost('0024')
    b, ok_b = CC.ghost('0022')
    ok = ok_a & ok_b
    a, b = a[ok] - np.median(a[ok], 0), b[ok] - np.median(b[ok], 0)
    u, sv, _ = np.linalg.svd(a.T @ b/len(a))
    modes = u[:, :4].T
    modes = modes/modes[np.arange(4), np.argmax(np.abs(modes), 1)][:, None]
    np.savez(MODES, modes=modes, q=CC.Q, fraction=sv[:4]/sv.sum())
    return modes


def to_power(curves):
    """u^1..u^N_GHOST coefficients (rows) of curves (columns) on CC.Q, least squares."""
    A = np.stack([(CC.Q/M.U)**(k + 1) for k in range(M.N_GHOST)], -1)
    coef, *_ = np.linalg.lstsq(A, curves, rcond=None)
    return coef, float(np.sqrt(np.mean((A @ coef - curves)**2)))


CHEB = np.stack([C.chebval(CC.X, np.eye(M.N_GHOST + 1)[k]) - C.chebval(-1., np.eye(
    M.N_GHOST + 1)[k]) for k in range(1, M.N_GHOST + 1)], -1)      # (Q, N_GHOST), zero at Q = 0
CHEB_POW, CHEB_RMS = to_power(CHEB)
MODE_POW, MODE_RMS = to_power(hook_modes()[:N_HOOK].T)              # (N_GHOST, N_HOOK)


class HookProblem(M.Problem):
    """Stage-2 problem with a global non-linearity curve and per-pixel hook amplitudes."""

    def __init__(self, P, datasets):
        super().__init__(P, datasets)
        n = self.n
        sizes = []
        for name, s in self.sizes:
            sizes += ([('g_glob', (M.N_GHOST,)), ('e_hook', (N_HOOK, n))] if name == 'e_g'
                      else [(name, s)])
        self.sizes = sizes
        self.n_par = int(sum(np.prod(s) for _, s in sizes))
        self.offsets = dict(zip([name for name, _ in sizes],
                                zip(np.cumsum([0] + [int(np.prod(s)) for _, s in sizes]),
                                    [int(np.prod(s)) for _, s in sizes])))
        self.base = jnp.asarray(np.asarray(self.ghost0).reshape(M.N_GHOST, -1)[:, self.idx]
                                .mean(1))                         # mean CRDS curve (u^k terms)
        print(f'hook problem: {self.n_par} parameters ({N_HOOK} hook mode(s) per pixel); '
              f'basis rms: Chebyshev {CHEB_RMS:.1e}, modes {MODE_RMS:.1e}', flush=True)

    def unpack(self, theta):
        out = super().unpack(theta)
        out['e_g'] = jnp.zeros((M.N_GHOST, self.n))
        return out

    def ghost(self, v):
        """f_g as u^k coefficients (N_GHOST, rows, cols); ring pixels at the global curve."""
        glob = self.base + GLOB_SCALE*jnp.asarray(CHEB_POW) @ v['g_glob']
        hook = HOOK_AMP*jnp.asarray(MODE_POW) @ v['e_hook']                 # (N_GHOST, n)
        return jnp.stack([self.put(jnp.full(self.shape, glob[k]), glob[k] + hook[k])
                          for k in range(M.N_GHOST)])

    def physical(self, v):
        b, _, full, knee, bloom = super().physical(v)
        return b, self.ghost(v), full, knee, bloom

    def prior(self, v):
        return jnp.concatenate([super().prior(v), v['g_glob']/3,
                                v['e_hook'].ravel()/HOOK_PRIOR])


def start_from_stage2(prob, d):
    """Named start values from a stage-2 fit: its per-pixel f_g curves projected on the global
    Chebyshev terms (their mean) and the hook modes (each pixel's deviation)."""
    known, _ = M.warm_values(np.asarray(d['theta']), prob.n, M.DATASETS)
    v0 = {}
    for name, s in prob.sizes:
        if name == 'tau':
            v0[name] = np.array([known['tau'].get(t, 0.) for t in M.DATASETS])
        elif name in known:
            v0[name] = np.asarray(known[name]).reshape(s)
    A = np.stack([(CC.Q/M.U)**(k + 1) for k in range(M.N_GHOST)], -1)
    g = np.asarray(d['g']).reshape(M.N_GHOST, -1)[:, prob.idx]       # stage-2 f_g (u^k terms)
    curves = A @ g                                                      # (Q, n)
    mean = curves.mean(1)
    v0['g_glob'] = np.linalg.lstsq(GLOB_SCALE*CHEB, mean - A @ np.asarray(prob.base),
                                   rcond=None)[0]
    modes = hook_modes()[:N_HOOK].T
    v0['e_hook'] = np.linalg.lstsq(HOOK_AMP*modes, curves - mean[:, None], rcond=None)[0]
    left = curves - mean[:, None] - HOOK_AMP*modes @ v0['e_hook']
    print(f'start from stage 2: global c {np.round(v0["g_glob"], 2).tolist()}; e_hook sd '
          f'{np.std(v0["e_hook"], 1).round(2).tolist()}; per-pixel f_g rms left out '
          f'{np.sqrt(np.mean(left**2)):.4f} of {np.sqrt(np.mean((curves - mean[:, None])**2)):.4f}',
          flush=True)
    return prob.pack({k: jnp.asarray(x) for k, x in v0.items()})


def finish(prob, theta, prefix):
    parts = {key: np.asarray(x) for key, x in prob.residuals(theta, split=True).items()}
    chi2 = {t: float(parts[t] @ parts[t])/parts[t].size for t in M.DATASETS}
    total = float(sum(parts[key] @ parts[key] for key in parts))
    v = prob.unpack(theta)
    b, g, full, knee, bloom = prob.physical(v)
    summary = dict(g_glob=np.asarray(v['g_glob']).round(3).tolist(),
                   e_hook_sd=np.std(np.asarray(v['e_hook']), 1).round(3).tolist(),
                   b_median=np.median(M.B0*np.exp(np.asarray(v['b_log'])), -1).round(4).tolist(),
                   L=float(knee[0]), full=float(M.F_REF + 1000*v['full_z']),
                   bloom=np.asarray(bloom).round(3).tolist())
    print(f'chi2 + prior {total:.4g}; chi2/obs {json.dumps(chi2)}; {summary}', flush=True)
    hook = np.full((N_HOOK,) + prob.shape, np.nan).reshape(N_HOOK, -1)
    hook[:, prob.idx] = np.asarray(v['e_hook'])
    np.savez(f'{prefix}.npz', theta=np.asarray(theta), total=total, chi2=json.dumps(chi2),
             summary=json.dumps(summary), b=np.asarray(b), g=np.asarray(g),
             full=np.asarray(full), bloom=np.asarray(bloom),
             e_hook=hook.reshape((N_HOOK,) + prob.shape))
    print('saved', f'{prefix}.npz', flush=True)


def main():
    prefix, start, iterations = sys.argv[1], sys.argv[2], int(sys.argv[3])
    cols = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (100, 113)
    t0 = time.time()
    M.ROOM0 = 1e6
    P = M.prepare('runs/prism_multi', cols)
    prob = HookProblem(P, M.DATASETS)
    d = np.load(start)
    theta = (jnp.asarray(d['theta']) if d['theta'].size == prob.n_par
             else start_from_stage2(prob, d))
    if HOOK_ZERO:
        theta = prob.pack({**{k: prob.unpack(theta)[k] for k, _ in prob.sizes},
                           'e_hook': jnp.zeros((N_HOOK, prob.n))})
    r = prob.residuals(theta)
    print(f'start: chi2 + prior {float(r @ r):.4g}; {time.time() - t0:.0f} s', flush=True)
    theta = M.levenberg_marquardt(prob, theta, iterations, t0, 'hook fit',
                                  checkpoint=f'{prefix}_ckpt.npz')
    finish(prob, theta, prefix)


if __name__ == '__main__':
    main()
