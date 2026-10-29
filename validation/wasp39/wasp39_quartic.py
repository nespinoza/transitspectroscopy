"""A self non-linearity correction of degree 4 (core.linearity.SelfLinearity with an a4 term).

    g(x) = x + (top/2) [a2 T2(u) + a3 T3(u) + a4 T4(u)],    u = 2x/top - 1,
    h(x) = gain (g(x) - g(0)) / g'(0),

continued as straight lines below 0 and above top, as in the package (a4 = 0 is its cubic).
The trace peak of the PRISM data needs the degree-4 term up to the actual full well
(wasp39_fullwell_fit.py), which the per-pixel cubic of the package cannot follow over the
counts of the pixels that fill. The file is a SelfLinearity file with an extra 'a4' map.
"""
import numpy as np
from transitspectroscopy.core.linearity import SelfLinearity


class QuarticLinearity(SelfLinearity):
    """SelfLinearity with a4 ((row, column), zero where absent)."""

    def __init__(self, a2, a3, a4, top, metadata=None):
        super().__init__(a2, a3, top, metadata=metadata)
        self.a4 = np.where(np.isfinite(a4), np.asarray(a4, dtype=float), 0.)

    @classmethod
    def load(cls, path):
        base = SelfLinearity.load(path)
        with np.load(path) as data:
            a4 = data['a4'] if 'a4' in data.files else np.zeros(base.shape)
        return cls(base.a2, base.a3, a4, base.top, metadata=base.metadata)

    def save(self, path):
        super().save(path)
        with np.load(path) as data:
            arrays = {key: data[key] for key in data.files}
        np.savez(path, a4=self.a4, **arrays)

    def correct(self, x, gain=None, rows=None, columns=None):
        index = (slice(None), slice(None)) if rows is None else (rows, columns)
        defined = self.pixels[index]
        a2, a3, a4 = (np.where(defined, a[index], 0.) for a in (self.a2, self.a3, self.a4))
        top = np.where(defined, self.top[index], 1.)
        gain = 1. if gain is None else np.asarray(gain, dtype=float)
        x = np.asarray(x, dtype=float)
        u = 2*np.clip(x, 0., top)/top - 1
        g = (np.clip(x, 0., top)
             + top/2*(a2*(2*u**2 - 1) + a3*(4*u**3 - 3*u) + a4*(8*u**4 - 8*u**2 + 1)))
        g0 = top/2*(a2 - a3 + a4)
        d0 = 1 - 4*a2 + 9*a3 - 16*a4
        d1 = 1 + 4*a2 + 9*a3 + 16*a4
        h = gain*(g - g0)/d0
        h = np.where(x > top, h + gain*d1/d0*(x - top), np.where(x < 0, gain*x, h))
        return np.where(defined, h, x)
