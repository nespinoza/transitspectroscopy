# bash validation/prism_multi/prism_levels_fetch.sh: seg001 of each candidate PRISM TSO, one at a
# time: download from MAST, run prism_levels.py, delete the uncal.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
P=${PYTHON:-python}
tmp=validation/data/prism_multi_tmp
out=validation/runs/prism_multi
mkdir -p $tmp $out
for f in jw05924010001_04101_00001-seg001_nrs1_uncal.fits:hats72 \
         jw03235001001_04101_00001-seg001_nrs1_uncal.fits:ph2 \
         jw02454001001_04101_00001-seg001_nrs1_uncal.fits:kepler51 \
         jw03171013001_04101_00001-seg001_nrs1_uncal.fits:toi3714; do
  name=${f%%:*}; tag=${f##*:}
  [ -f $out/levels_$tag.json ] && continue
  df -h . | tail -1
  curl -sfL -o $tmp/$name "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/$name"
  $P "$HERE/prism_levels.py" $tmp/$name $out/levels_$tag.json > $out/levels_$tag.log 2>&1
  rm -f $tmp/$name
  echo "done $tag"
done
