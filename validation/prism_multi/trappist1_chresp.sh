# bash validation/prism_multi/trappist1_chresp.sh [state|step|chresp|chresprw ...]
# A second end-to-end run of the package flow with the charge-response correction: TRAPPIST-1, GO 1981 obs 53 (2023-07-14,
# 5 groups, 10550 integrations in two segments), a visit left out of the training (joint_depletion.HELD). Same scripts,
# chunks and variants as ../wasp39/wasp39_prism_chresp.sh (see there). 'step' checks the pipeline Step on one chunk
# against the package's own path (charge_decoupling_check.py). The two uncal files (1.7 GB) come from MAST into
# data/trappist1_01981o053.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
P=${PYTHON:-python}
export CRDS_PATH=${CRDS_PATH:-$HOME/crds_cache}
export CRDS_SERVER_URL=${CRDS_SERVER_URL:-https://jwst-crds.stsci.edu}
data=data/trappist1_01981o053
root=jw01981053001_04101_00001
out=runs/prism_multi/trappist1_chresp
ref=$PWD/runs/prism_multi/ref
response=$ref/prism_nrs1_sub512_charge_response.fits
limit=$ref/prism_nrs1_calibration_limit.fits
export WASP39_READ_ERRORS=$ref/prism_nrs1_sub512_read_errors_t1.fits
export WASP39_DEPTH=${T1_DEPTH:-0.003359} WASP39_LEVERAGE=${T1_LEVERAGE:-1896.6}
mkdir -p $out/logs
bounds() {  # first,last of the $2 chunks of a segment
  n=$($P -c "from astropy.io import fits; print(fits.getval('$1', 'NAXIS4', 1))")
  for ((j = 0; j < $2; j++)); do echo "$(( n * j / $2 )) $(( n * (j + 1) / $2 ))"; done
}
state() {
  for s in 001 002; do
    u=$data/$root-seg${s}_nrs1_uncal.fits
    bounds $u 3 > $out/chunks.txt
    while read a b <&3; do
      tag=$(printf %05d $a)
      [ -f $out/seg$s/chrespstate_$tag.npz ] && continue
      $P wasp39/wasp39_stage1.py $u $out/seg$s $a $b chrespstate $response $limit > $out/logs/state_seg${s}_$a.log 2>&1
      echo "state seg$s $a-$b: $(tail -1 $out/logs/state_seg${s}_$a.log)"
    done 3< $out/chunks.txt
  done
  $P - <<PY
import glob, sys
sys.path.insert(0, '../tests')
import _support
from transitspectroscopy.jwst_references import combine_exposure_summaries
combine_exposure_summaries(sorted(glob.glob('$out/seg00?/chrespstate_*.npz')), '$out/state_exposure.npz')
PY
}
run_chunk() {  # variant segment first last
  u=$data/$root-seg${2}_nrs1_uncal.fits
  tag=$(printf %05d $3)
  box=$out/spec_$1_box_seg${2}_$tag.npz
  opt=$out/spec_$1_opt_seg${2}_$tag.npz
  if [ -f $box ] && [ -f $opt ]; then return; fi
  log=$out/logs/stage2_$1_seg${2}_$3.log
  export WASP39_RATE=$out/rate_$1.fits WASP39_WORK=$out/work_$1
  $P wasp39/wasp39_stage1.py $u $out/seg$2 $3 $4 $1 $response $limit $out/state_exposure.npz > $out/logs/$1_seg${2}_$3.log 2>&1
  : > $log
  [ -f $box ] || $P wasp39/wasp39_stage2.py $out/seg$2 $1 $3 $box >> $log 2>&1
  WASP39_OPTIMAL=1 WASP39_PROFILE=$out/profile_$1.npy \
    $P wasp39/wasp39_stage2.py $out/seg$2 $1 $3 $opt >> $log 2>&1
  echo "$1 seg$2 $3-$4: $(tail -1 $log)"
}
run() {  # variant; the trace and profile come from the first chunk of segment 002
  run_chunk $1 002 $(bounds $data/$root-seg002_nrs1_uncal.fits 6 | head -1)
  for s in 001 002; do
    bounds $data/$root-seg${s}_nrs1_uncal.fits 6 > $out/chunks.txt
    while read a b <&3; do run_chunk $1 $s $a $b; done 3< $out/chunks.txt
  done
}
for step in ${@:-state step chresp chresprw}; do
  case $step in
    state) state ;;
    step) $P prism_multi/charge_decoupling_check.py $data/$root-seg001_nrs1_uncal.fits $out $response $limit ;;
    *) run $step ;;
  esac
done
echo "TRAPPIST-1 CHRESP DONE"
