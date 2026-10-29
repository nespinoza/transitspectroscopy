# bash validation/prism_multi/prism_reduce_all.sh: compact ramps (prism_reduce_ramps.py) of every
# NRS1 uncal segment of the PRISM TSOs used for the multi-target detector model, one segment at a
# time: download from MAST (unless local), reduce, delete the download. Stops if disk < 3 GB.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
P=${PYTHON:-python}
tmp=validation/data/prism_multi_tmp
out=validation/runs/prism_multi
local=validation/data/wasp39_prism
mkdir -p $tmp $out
files="
wasp39:jw01366004001_04101_00001-seg001 wasp39:jw01366004001_04101_00001-seg002
wasp39:jw01366004001_04101_00001-seg003 wasp39:jw01366004001_04101_00001-seg004
hats72:jw05924010001_04101_00001-seg001 hats72:jw05924010001_04101_00001-seg002
hats72:jw05924010001_04101_00001-seg003 hats72:jw05924010001_04101_00001-seg004
ph2:jw03235001001_04101_00001-seg001 ph2:jw03235001001_04101_00001-seg002
ph2:jw03235001001_04101_00001-seg003 ph2:jw03235001001_04101_00001-seg004
ph2:jw03235001001_04102_00001-seg001 ph2:jw03235001001_04102_00001-seg002
ph2:jw03235001001_04102_00001-seg003 ph2:jw03235001001_04102_00001-seg004
kepler51:jw02454001001_04101_00001-seg001 kepler51:jw02454001001_04101_00001-seg002
kepler51:jw02454001001_04101_00001-seg003 kepler51:jw02454001001_04101_00001-seg004
toi3714:jw03171013001_04101_00001-seg001 toi3714:jw03171013001_04101_00001-seg002
toi3714:jw03171013001_04101_00001-seg003
"
for f in $files; do
  tag=${f%%:*}; name=${f##*:}_nrs1_uncal.fits
  result=$out/ramps_${tag}_$(echo $name | cut -d_ -f2,3).npz
  [ -f $result ] && continue
  free=$(df -k . | tail -1 | awk '{print int($4/1048576)}')
  if [ $free -lt 3 ]; then echo "stop: $free GB free"; exit 1; fi
  if [ -f $local/$name ]; then path=$local/$name; else
    path=$tmp/$name
    curl -sfL -o $path "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/$name"
  fi
  $P "$HERE/prism_reduce_ramps.py" $path $result > $out/$(basename $result .npz).log 2>&1
  if [ $path = $tmp/$name ]; then rm -f $path; fi
  echo "done $(basename $result) ($free GB free before)"
done
echo "all done"
