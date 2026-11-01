"""Download the uncal segments of PRISM SUB512 exposures from MAST, reduce each to compact ramps
(prism_reduce_ramps.py) and delete it, one segment at a time (the uncal files are 1-3 GB each).
  python prism_fetch_reduce.py <label> <exposure> [<exposure> ...]
exposure: file-set name, e.g. jw01331001001_04101_00001. Output: runs/prism_multi/
ramps_<label>_<GGSAA>_<EEEEE>-segNNN.npz (skipped when present). Run from validation/.
"""
import sys, shutil, subprocess, urllib.request
from pathlib import Path
from astroquery.mast import MastMissions

HERE = Path(__file__).resolve().parent
TMP = Path('data/prism_multi_tmp')
OUT = Path('runs/prism_multi')
MIN_FREE = 4e9                                          # bytes free needed before a download


def main():
    label, exposures = sys.argv[1], sys.argv[2:]
    TMP.mkdir(parents=True, exist_ok=True)
    mission = MastMissions(mission='jwst')
    for fs in exposures:
        products = mission.get_product_list(fs)
        names = sorted({p["filename"] for p in products
                       if p["filename"].startswith(fs) and p["filename"].endswith("_uncal.fits")})
        print(fs, len(names), 'segments', flush=True)
        for name in names:
            seg = name.split('-')[1].split('_')[0]
            out = OUT/f"ramps_{label}_{fs[14:]}-{seg}.npz"
            if out.exists():
                print('  have', out, flush=True)
                continue
            if shutil.disk_usage('.').free < MIN_FREE:
                sys.exit(f'less than {MIN_FREE/1e9:.0f} GB free; stopping before {name}')
            path = TMP/name
            urllib.request.urlretrieve('https://mast.stsci.edu/api/v0.1/Download/file?uri='
                                       f'mast:JWST/product/{name}', path)
            subprocess.run([sys.executable, str(HERE/'prism_reduce_ramps.py'), str(path),
                            str(out)], check=True)
            path.unlink()
            print('  reduced', out, flush=True)


if __name__ == '__main__':
    main()
