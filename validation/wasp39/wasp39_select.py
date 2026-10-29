"""Per-bin choice of the PRISM extraction with the lowest noise (wasp39_prism_extractions.sh).

For every 0.04 um bin, the point-to-point scatter of its light curve (std of the differences
of consecutive integrations / sqrt 2, over the median; insensitive to the transit) is measured
on one segment, after the first ``skip`` integrations, for every candidate extraction; the bin
takes the candidate with the lowest scatter, and its columns take that candidate's spectra in
every segment (so that each column is the same extraction throughout). Only the noise is used
for the choice, not the depths.
  python wasp39_select.py <prism folder> <prefix> <candidate,...> <out prefix> <choice.json>
      [--segment 001] [--skip 1000]
Candidates are suffixes of <prefix>: '' for <prefix>_seg*.npz, 'r3' for <prefix>_r3_seg*.npz.
Writes <out prefix>_seg*.npz (the wasp39_stage2.py format).
"""
import sys, json
from pathlib import Path
import numpy as np

folder, prefix, candidates, out_prefix, out_json = (Path(sys.argv[1]), sys.argv[2],
                                                    sys.argv[3].split(','), sys.argv[4],
                                                    sys.argv[5])
options = dict(zip(sys.argv[6::2], sys.argv[7::2]))
segment, skip = options.get('--segment', '001'), int(options.get('--skip', 1000))
edges = np.round(np.arange(0.60, 5.3401, 0.04), 2)


def name(candidate, s):
    return folder/(f'{prefix}_{candidate}_seg{s}.npz' if candidate else f'{prefix}_seg{s}.npz')


def scatter(spectra, wavelengths):
    good = np.isfinite(wavelengths) & (np.mean(~np.isfinite(spectra), 0) < 0.01)
    values = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        use = good & (wavelengths >= lo) & (wavelengths < hi)
        flux = np.nansum(spectra[:, use], 1)
        values.append(np.std(np.diff(flux))/np.sqrt(2)/np.median(flux) if use.any()
                      else np.inf)
    return np.array(values)


reference = np.load(name(candidates[0], segment))
wavelengths = reference['wavelengths']
noise = np.array([scatter(np.load(name(c, segment))['spectra'][skip:], wavelengths)
                  for c in candidates])
choice = np.argmin(noise, axis=0)
column_choice = np.zeros(len(wavelengths), int)
for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
    column_choice[(wavelengths >= lo) & (wavelengths < hi)] = choice[k]
for s in ('001', '002', '003', '004'):
    data = [np.load(name(c, s)) for c in candidates]
    assert all(np.allclose(d['times'], data[0]['times']) for d in data)
    spectra = np.array([d['spectra'] for d in data])
    combined = spectra[column_choice, :, np.arange(len(wavelengths))].T
    np.savez(f'{out_prefix}_seg{s}.npz', times=data[0]['times'], wavelengths=wavelengths,
             spectra=combined, x=data[0]['x'], trace=data[0]['trace'])
summary = {'segment': segment, 'skip': skip, 'candidates': candidates,
           'bins': [dict(lo=float(lo), hi=float(hi), choice=candidates[c],
                         noise_ppm={cand: round(1e6*float(n), 1) for cand, n in
                                    zip(candidates, noise[:, k]) if np.isfinite(n)})
                    for k, (lo, hi, c) in enumerate(zip(edges[:-1], edges[1:], choice))]}
Path(out_json).write_text(json.dumps(summary, indent=1))
best = noise[choice, np.arange(len(choice))]
for lo_band, hi_band in ((0.6, 2.06), (2.06, 3.0), (3.0, 4.0), (4.0, 5.34)):
    band = (edges[:-1] >= lo_band) & (edges[:-1] < hi_band) & np.isfinite(noise[0])
    print(f'{lo_band}-{hi_band} um: chosen/{candidates[0] or "default"} noise median '
          f'{np.median(best[band]/noise[0][band]):.3f}; choices '
          + ', '.join(f'{candidates[c] or "default"} {np.sum(choice[band] == c)}'
                      for c in range(len(candidates))))
