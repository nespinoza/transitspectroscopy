"""Fetch the Carter & May (2024) transmission-spectrum CSVs from Zenodo 10161743 via HTTP range reads (the zip is 1.7 GB).
  python prism_multi/doc/model_overview/scripts/carter_may_fetch.py runs/prism_multi/external/carter_may
(the CSVs land under <dir>/ZENODO/4_TRANSMISSION_SPECTRA; move that folder to <dir>/4_TRANSMISSION_SPECTRA)"""
import io, sys, time, zipfile, urllib.request
URL = 'https://zenodo.org/api/records/10161743/files/ERS_DataSynthesis_Zenodo.zip/content'
SIZE = 1738391871
class R(io.RawIOBase):
    pos = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else s.pos + o if w == 1 else SIZE + o; return s.pos
    def read(s, n=-1):
        if n < 0: n = SIZE - s.pos
        if n == 0 or s.pos >= SIZE: return b''
        end = min(s.pos + n, SIZE) - 1
        for k in range(40):
            try:
                d = urllib.request.urlopen(urllib.request.Request(URL, headers={'Range': f'bytes={s.pos}-{end}'}), timeout=120).read()
                if len(d) == end - s.pos + 1: break
                print('short read', len(d), flush=True)
            except Exception as ex:
                print(time.strftime('%H:%M:%S'), 'retry', k, ex, flush=True); time.sleep(60)
        else:
            raise SystemExit('gave up')
        s.pos += len(d); return d
    def readinto(s, b):
        d = s.read(len(b)); b[:len(d)] = d; return len(d)
z = zipfile.ZipFile(io.BufferedReader(R(), buffer_size=1 << 18))
names = [i.filename for i in z.infolist()]
open(sys.argv[1] + '/listing.txt', 'w').write('\n'.join(names))
want = [n for n in names if n.endswith(('.csv', '.txt')) and '/._' not in n and
        ('4_TRANSMISSION_SPECTRA' in n and ('PRISM' in n or 'R100' in n) or 'README' in n or 'Archival' in n)]
for n in want:
    z.extract(n, sys.argv[1]); print('got', n, flush=True)
print('done')
