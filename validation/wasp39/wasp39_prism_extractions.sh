# bash validation/wasp39/wasp39_prism_extractions.sh <variant> <mask name>: PRISM box extractions
# of radius 3, 4 and 6 (package stage 2) and the fixed-profile optimal extraction
# (wasp39_optimal.py) of every segment, with the static mask saturation_mask_<mask name>.npy,
# for the per-bin choice of wasp39_select.py. The radius-10 box is spec_<variant>_<mask>_seg*.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/../.."
P=${PYTHON:-python}
out=validation/runs/wasp39/prism
logs=validation/runs/wasp39/logs
v=$1; m=$2
for s in 001 002 003 004; do
  firsts=$(ls $out/seg$s/${v}_?????.fits | sed -E 's/.*_0*([0-9]+)\.fits/\1/' | sort -n | paste -sd, -)
  for r in 3 4 6; do
    spec=$out/spec_${v}_${m}_r${r}_seg$s.npz
    if [ ! -f $spec ]; then
      WASP39_APERTURE=$r $P "$HERE/wasp39_stage2.py" $out/seg$s $v $firsts $spec \
        $out/spec_crds_seg001 $out/saturation_mask_$m.npy > $logs/prism_stage2_${v}_${m}_r${r}_seg$s.log 2>&1
      rm -rf ${spec%.npz}/pipeline_outputs/products_*
      echo "box r$r seg$s: $(tail -1 $logs/prism_stage2_${v}_${m}_r${r}_seg$s.log)"
    fi
  done
  spec=$out/spec_${v}_${m}_opt_seg$s.npz
  [ -f $spec ] || $P "$HERE/wasp39_optimal.py" $out/seg$s $v $spec $out/spec_${v}_${m}_seg$s.npz \
    $out/profile_${v}_${m}.npz $out/saturation_mask_$m.npy | tail -1
done
echo "EXTRACTIONS DONE"
