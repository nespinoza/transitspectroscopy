"""Self non-linearity of the PRISM pixels up to the actual full well, by polynomial degree.

The mean ramps of wasp39_fullwell_ramps.py are used up to the actual full well, whatever the
CRDS saturation flag (about 55 kDN above the bias in all pixels; the CRDS thresholds are at
46-54 kDN): a group is used if under 0.1% of the integrations are at the pixel's plateau there
and its increment is not under half the previous one (the pixel filled during the group),
contiguous from group 0. As a pixel fills, part of its charge goes to its neighbours (the rows
next to the trace peak steepen while the peak flattens), and once it is full its charge
spills to pixels several rows and columns away, which no function of their own counts
describes; so the groups of a pixel from the first one in which a pixel within ``spill
rows`` and ``spill columns`` of it is full are not used either.

A pixel has 5 groups, so a per-pixel polynomial has at most degree 3 (zero point, slope, a2,
a3: 1 degree of freedom), and the pixels that fill (the trace peak, row 15) keep 2-3 groups.
The models, with Chebyshev terms T_j(u), u = 2x/T - 1, one T per row:

    x + (T/2) [sum_{j in P} a_pj T_j(u) + sum_{j in S} a_j T_j(u)] = z_p + b_p t,

with per-pixel terms P (fitted with the pixel's zero point z_p and slope b_p, profiled out)
and terms S shared by the pixels of a row (the ramp shape depends on the place of a pixel in
the trace profile, the same at all columns):
- 'shared d': P = {}, S = {2..d};
- 'pixel 3': P = {2, 3}, S = {} (the package's per-pixel cubic);
- 'hybrid d': P = {2}, S = {3..d}; 'hybrid3 d': P = {2, 3}, S = {4..d}.
Generalized least squares (read noise and Poisson noise accumulated along the ramp, over the
number of integrations). Shared terms are fitted on the even columns and tested on the odd.
  python wasp39_fullwell_fit.py <fullwell_ramps.npz> <out.json> <out.npz>
      [rows, e.g. 13,14,15,16,17] [degrees, e.g. 3,4,5,6,8] [spill rows] [spill columns]
      [read noise DN] [gain e/DN]
"""
import sys, json
import numpy as np

FULL, DROP, BRIGHT, MIN_COUNTS, TOP_FACTOR = 1e-3, 0.5, 20000., 500., 1.02


def usable_groups(ramps, spill_rows, spill_cols):
    """(group, row, column) groups below full well; and also before any spill from around."""
    mean, fraction = ramps['mean'], ramps['full_fraction']
    ngroups, nrows, ncols = mean.shape
    full = fraction > FULL
    increments = np.diff(mean, axis=0)
    drop = np.zeros_like(full)
    drop[2:] = (increments[1:] < DROP*increments[:-1]) & (mean[2:] > BRIGHT)
    full = np.cumsum(full | drop, axis=0) > 0
    below = np.cumprod(~full & np.isfinite(mean), axis=0).astype(bool)
    padded = np.pad(full, ((0, 0), (spill_rows, spill_rows), (spill_cols, spill_cols)))
    full_near = np.zeros_like(full)
    for dy in range(2*spill_rows + 1):
        for dx in range(2*spill_cols + 1):
            full_near |= padded[:, dy:dy + nrows, dx:dx + ncols]
    return below, np.cumprod(below & ~full_near, axis=0).astype(bool), full


def chebyshev_terms(x, top, terms):
    u = 2*x/top - 1
    if not terms:
        return np.zeros(x.shape + (0,))
    return np.stack([top/2*np.cos(j*np.arccos(np.clip(u, -1, 1))) for j in terms], -1)


def inverse_covariance(x, use, n, read_noise, gain):
    ngroups = x.shape[1]
    charge = np.maximum(x, 0.)
    covariance = (read_noise**2*np.eye(ngroups)[None]
                  + np.minimum(charge[:, :, None], charge[:, None, :])/gain)
    covariance /= np.maximum(np.maximum(n[:, :, None], n[:, None, :]), 1.)
    pair = use[:, :, None] & use[:, None, :]
    covariance = np.where(pair, covariance, 0.)
    np.einsum('pgg->pg', covariance)[...] = np.where(use, np.einsum('pgg->pg', covariance), 1.)
    return np.linalg.inv(covariance)*pair


def local_design(x, use, top, pixel_terms):
    """Per-pixel columns: 1, t and the per-pixel Chebyshev terms (moved to the right side)."""
    t = np.broadcast_to(np.arange(x.shape[1], dtype=float), x.shape)
    terms = -chebyshev_terms(x, top, pixel_terms)
    return np.concatenate([np.stack([np.ones_like(x), t], -1), terms], -1)*use[..., None]


def projected(weight, line):
    wa = weight @ line
    inner = np.swapaxes(line, 1, 2) @ wa
    return weight - wa @ np.linalg.pinv(inner) @ np.swapaxes(wa, 1, 2)


class RowModel:
    """Fit of one row's pixels: shared terms on a training subset, per-pixel terms profiled."""

    def __init__(self, x, use, n, top, pixel_terms, shared_terms, read_noise, gain):
        self.x, self.use, self.top = x, use, top
        self.pixel_terms, self.shared_terms = list(pixel_terms), list(shared_terms)
        self.weight = inverse_covariance(x, use, n, read_noise, gain)
        self.line = local_design(x, use, top, self.pixel_terms)
        self.projection = projected(self.weight, self.line)
        self.shared = chebyshev_terms(x, top, self.shared_terms)*use[..., None]
        self.dof = use.sum(1) - self.line.shape[-1]
        self.a = np.zeros(len(self.shared_terms))

    def fit(self, train):
        if self.shared_terms:
            d, p, x = self.shared[train], self.projection[train], self.x[train]
            self.a = -np.linalg.solve(np.einsum('pgi,pgh,phj->ij', d, p, d),
                                      np.einsum('pgi,pgh,ph->i', d, p, x))
        return self.a

    def target(self):
        return np.where(self.use, self.x + self.shared @ self.a, 0.)

    def chi2(self):
        y = self.target()
        return np.einsum('pg,pgh,ph->p', y, self.projection, y)

    def local(self):
        """Per-pixel (z, b, a_P) and residuals of x + shared terms from their model (DN)."""
        y, w, line = self.target(), self.weight, self.line
        normal = np.swapaxes(line, 1, 2) @ w @ line
        local = (np.linalg.pinv(normal) @ (np.swapaxes(line, 1, 2) @ w @ y[..., None]))[..., 0]
        return local, np.where(self.use, y - (line @ local[..., None])[..., 0], 0.)


def models(degrees):
    out = {'pixel 3': ([2, 3], [])}
    for d in degrees:
        out[f'shared {d}'] = ([], list(range(2, d + 1)))
        if d >= 3:
            out[f'hybrid {d}'] = ([2], list(range(3, d + 1)))
        if d >= 4:
            out[f'hybrid3 {d}'] = ([2, 3], list(range(4, d + 1)))
    return out


def main():
    ramps = np.load(sys.argv[1])
    out_json, out_npz = sys.argv[2:4]
    fit_rows = [int(r) for r in (sys.argv[4] if len(sys.argv) > 4 else '13,14,15,16,17')
                .split(',')]
    degrees = [int(d) for d in (sys.argv[5] if len(sys.argv) > 5 else '2,3,4,5,6,8')
               .split(',')]
    spill_rows = int(sys.argv[6]) if len(sys.argv) > 6 else 6
    spill_cols = int(sys.argv[7]) if len(sys.argv) > 7 else 10
    read_noise = float(sys.argv[8]) if len(sys.argv) > 8 else 7.0
    gain = float(sys.argv[9]) if len(sys.argv) > 9 else 1.41
    _, used, _ = usable_groups(ramps, spill_rows, spill_cols)
    mean, n = ramps['mean'], ramps['counts'].astype(float)
    results = {'spill_rows': spill_rows, 'spill_cols': spill_cols, 'read_noise': read_noise,
               'gain': gain, 'rows': {}}
    saved = {}
    for row in fit_rows:
        use_all = used[:, row].T
        x_all = np.where(use_all, mean[:, row].T, 0.)
        cols = np.nonzero((x_all.max(1) > MIN_COUNTS) & (use_all.sum(1) >= 3))[0]
        x, use, nn = x_all[cols], use_all[cols], n[:, row, cols].T
        top = TOP_FACTOR*x.max()
        train = cols % 2 == 0
        # Pixels that fill (fewer than 5 groups up to full well, bright):
        fills = (use.sum(1) < 5) & (x.max(1) > 4e4)
        entry = {'top': top, 'columns': cols.tolist(), 'fits': {}}
        for name, (pixel_terms, shared_terms) in models(degrees).items():
            model = RowModel(x, use, nn, top, pixel_terms, shared_terms, read_noise, gain)
            a = model.fit(train)
            c2 = model.chi2()
            local, residual = model.local()
            relative = np.abs(residual)/np.maximum(np.abs(local[:, 1:2]), 1.)
            stats = {}
            for group, sel in (('all', np.ones(len(cols), bool)), ('fills', fills)):
                for half, h in (('train', train), ('test', ~train)):
                    s = sel & h & (model.dof > 0)
                    if s.any():
                        stats[f'{group} / {half}'] = dict(
                            pixels=int(s.sum()), chi2_dof=float(c2[s].sum()/model.dof[s].sum()),
                            rms_dn=float(np.sqrt(np.sum(residual[s]**2)/use[s].sum())),
                            rms_relative=float(np.sqrt(np.sum(relative[s]**2)/use[s].sum())))
            entry['fits'][name] = dict(a=a.tolist(), **stats)
            saved[f'row{row}_{name.replace(" ", "")}'] = a
            test, fill = stats.get('all / test', {}), stats.get('fills / test', {})
            print(f'row {row} {name:>11}: test chi2/dof {test.get("chi2_dof", np.nan):9.1f} '
                  f'({test.get("pixels", 0)} px), rms {1e2*test.get("rms_relative", np.nan):.3f}%'
                  f' of the rate; fills: {fill.get("chi2_dof", np.nan):9.1f} '
                  f'({fill.get("pixels", 0)} px), {1e2*fill.get("rms_relative", np.nan):.3f}%',
                  flush=True)
        results['rows'][str(row)] = entry
        saved[f'row{row}_top'] = top
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=1)
    np.savez(out_npz, **saved)


if __name__ == '__main__':
    main()
