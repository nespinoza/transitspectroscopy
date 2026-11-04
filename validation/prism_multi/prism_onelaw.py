"""One transport law from the first electron to full well (Model C of cloude_brainstorming.md), in
one dimension per column.

Picture: a photo-electron wanders above the junctions (hop strength h between rows) until a junction
captures it (strength sigma) or it recombines (beta). A junction captures less as it fills:
sigma = (1 - Q/Q_F)^gamma, nothing when full. Early on this is the brighter-fatter effect, near full it
is refusal, once full the pixel is a wall that charge walks past, and what walks far recombines.

    (D + diag(sigma + beta)) n = lambda          dQ/dt = sigma n

In uniform light dQ/dT = sigma/(sigma + beta), with T = lambda t. The read-out is fixed so that uniform
light reproduces the lamp curve g: X = g(T(Q)), T(Q) = int (sigma + beta)/sigma dQ, capped softly at the
pixel's plateau. Global parameters: h, beta, Q_F, gamma.
"""

from pathlib import Path

import numpy as np
import jax

jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

SC = 6e4
CURVE = 'runs/prism_multi/brainstorm/lamp_own_curve.npy'


class OneLaw:
    def __init__(self, curve=CURVE, cap_width=150.0):
        e = np.load(curve)
        self.gu = jnp.linspace(0, 3.0, 12001)
        self.lu = self.gu + sum(c * self.gu ** (n + 2) for n, c in enumerate(e))
        self.cap = cap_width

    def g(self, t_linear):
        return jnp.interp(t_linear / SC, self.lu, self.gu) * SC

    def uniform_t(self, q, p):
        """T(Q) by quadrature on a grid (table in Q/Q_F)."""
        h, beta, qf, gam = p
        grid = jnp.linspace(0.0, 0.9995, 2000)
        sig = (1 - grid) ** gam
        dT = (sig + beta) / sig
        tab = (
            jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (dT[1:] + dT[:-1]) * jnp.diff(grid))])
            * qf
        )
        return jnp.interp(q / qf, grid, tab)

    def record(self, q, full, p):
        x = self.g(self.uniform_t(q, p))
        return full - self.cap * jax.nn.softplus((full - x) / self.cap)

    def rate(self, q, lam, p):
        """dQ/dt; q, lam: (cols, rows)."""
        h, beta, qf, gam = p
        nr = q.shape[1]
        sig = jnp.clip(1 - q / qf, 1e-5, 1.0) ** gam
        diag = sig + beta + 2 * h
        m = jnp.zeros(q.shape + (nr,))
        idx = jnp.arange(nr)
        m = m.at[:, idx, idx].set(diag)
        m = m.at[:, idx[1:], idx[:-1]].set(-h)
        m = m.at[:, idx[:-1], idx[1:]].set(-h)
        # reflecting ends
        m = m.at[:, 0, 0].add(-h).at[:, -1, -1].add(-h)
        n = jnp.linalg.solve(m, lam[:, :, None])[:, :, 0]
        return sig * n

    def simulate(self, lam, full, p, n_reads, steps_per_read, tau=0.0, groups_per_read=1.0):
        """Recorded counts (reads, cols, rows). Light in charge per group."""
        dt = groups_per_read / steps_per_read

        def step(q, _):
            k1 = self.rate(q, lam, p)
            return q + dt * self.rate(q + 0.5 * dt * k1, lam, p), None

        def read(q, _):
            q, _ = jax.lax.scan(step, q, None, length=steps_per_read)
            return q, self.record(q, full, p)

        q0 = jnp.zeros_like(lam)
        if tau:
            q0 = q0 + tau * lam
        _, x = jax.lax.scan(read, q0, None, length=n_reads)
        return x

    def light(self, x_ref, k_ref, full, p, steps, iterations=4):
        """Light so that the model matches read k_ref (index) of the data, by fixed point."""
        lam = jnp.maximum(x_ref, 1.0) / (k_ref + 1.0)
        for _ in range(iterations):
            m = self.simulate(lam, full, p, k_ref + 1, steps)[-1]
            lam = lam * jnp.where(m > 20.0, x_ref / jnp.maximum(m, 1.0), 1.0)
        return lam
