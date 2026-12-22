# bash validation/wasp39/wasp39_prism_chresp.sh [state|chresp|chrespseg ...]
# WASP-39 b NIRSpec PRISM (ERS 1366 obs 4) through stage 1 with the charge-response correction in
# place of the linearity step and the calibration-limit file in the saturation step, in chunks of
# a third of a segment for the state, a sixth for the rates (memory and disk), and stage 2 per chunk.
#   state      what the correction fixes per exposure, from every chunk (median ramp, saturation
#              counts), joined per segment (state_seg00N.npz) and for the exposure
#              (state_exposure.npz)
#   chresp     stage 1 + stage 2 with the exposure's state
#   chrespseg  the same with each segment's own state (what a pipeline step that gets one
#              segment per call would do)
#   chresprw   as chresp, with the rates from the zero group and the group differences, weighted by
#              their errors on training transits (prism_multi/read_weight_reference.py writes the file)
#   chresprwbg the same, under a name of its own: the run after two changes of 2026-12-22 (pedestal from
#              the rows without starlight; a level per column fitted in the optimal extraction)
#   reference  only the chunk whose trace and profile the others use (run first by the two above)
# Default: state, chresp, chrespseg. Box and optimal spectra come from the same rates, with the
# mode's default aperture: spec_<variant>_<box|opt>_seg00N_<first>.npz. Every chunk's rates
# overwrite the previous one's (rate_<variant>.fits; disk). All chunks use one trace and one spatial
# profile, measured on the first chunk of segment 002 (past the settling at the start of the
# exposure), so that neither can step between chunks. (The first version of this run, 2026-12-21,
# used the trace of the CRDS run, ~3 pixels low where its saturated core pixels had been zeroed.)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
P=${PYTHON:-python}
export CRDS_PATH=${CRDS_PATH:-$HOME/crds_cache}
export CRDS_SERVER_URL=${CRDS_SERVER_URL:-https://jwst-crds.stsci.edu}
data=data/wasp39_prism
out=runs/wasp39/prism_chresp
ref=$PWD/runs/prism_multi/ref
response=$ref/prism_nrs1_sub512_charge_response.fits
limit=$ref/prism_nrs1_calibration_limit.fits
# read weights: WASP-39 b's depth, and the sum over the integrations of (transit shape - its mean)^2
export WASP39_READ_ERRORS=$ref/prism_nrs1_sub512_read_errors.fits
export WASP39_DEPTH=0.0213215 WASP39_LEVERAGE=3856.8
mkdir -p $out/logs
chunks() {  # first,last of the $2 chunks of a segment
  n=$($P -c "from astropy.io import fits; print(fits.getval('$1', 'NAXIS4', 1))")
  for ((j = 0; j < $2; j++)); do echo "$(( n * j / $2 )) $(( n * (j + 1) / $2 ))"; done
}
state() {
  for s in 001 002 003 004; do
    u=$data/jw01366004001_04101_00001-seg${s}_nrs1_uncal.fits
    chunks $u 3 | while read a b; do
      tag=$(printf %05d $a)
      [ -f $out/seg$s/chrespstate_$tag.npz ] && continue
      $P wasp39/wasp39_stage1.py $u $out/seg$s $a $b chrespstate $response $limit > $out/logs/state_seg${s}_$a.log 2>&1
      echo "state seg$s $a-$b: $(tail -1 $out/logs/state_seg${s}_$a.log)"
    done
  done
  $P - <<EOF
import glob, sys
sys.path.insert(0, '../tests')
import _support
from transitspectroscopy.jwst_references import combine_exposure_summaries
for s in ('001', '002', '003', '004'):
    combine_exposure_summaries(sorted(glob.glob('$out/seg' + s + '/chrespstate_*.npz')), '$out/state_seg' + s + '.npz')
combine_exposure_summaries(sorted(glob.glob('$out/seg00?/chrespstate_*.npz')), '$out/state_exposure.npz')
EOF
}
run_chunk() {  # variant segment first last
  u=$data/jw01366004001_04101_00001-seg${2}_nrs1_uncal.fits
  tag=$(printf %05d $3)
  box=$out/spec_$1_box_seg${2}_$tag.npz
  opt=$out/spec_$1_opt_seg${2}_$tag.npz
  if [ -f $box ] && [ -f $opt ]; then return; fi
  st=$out/state_exposure.npz
  if [ "$1" = chrespseg ]; then st=$out/state_seg$2.npz; fi
  log=$out/logs/stage2_$1_seg${2}_$3.log
  export WASP39_RATE=$out/rate_$1.fits WASP39_WORK=$out/work_$1
  $P wasp39/wasp39_stage1.py $u $out/seg$2 $3 $4 $1 $response $limit $st > $out/logs/$1_seg${2}_$3.log 2>&1
  : > $log
  [ -f $box ] || $P wasp39/wasp39_stage2.py $out/seg$2 $1 $3 $box >> $log 2>&1
  WASP39_OPTIMAL=1 WASP39_PROFILE=$out/profile_$1.npy \
    $P wasp39/wasp39_stage2.py $out/seg$2 $1 $3 $opt >> $log 2>&1
  echo "$1 seg$2 $3-$4: $(tail -1 $log)"
}
reference() {  # variant
  run_chunk $1 002 $(chunks $data/jw01366004001_04101_00001-seg002_nrs1_uncal.fits 6 | head -1)
}
run() {  # variant
  reference $1
  for s in 001 002 003 004; do
    chunks $data/jw01366004001_04101_00001-seg${s}_nrs1_uncal.fits 6 > $out/chunks.txt
    while read a b <&3; do run_chunk $1 $s $a $b; done 3< $out/chunks.txt
  done
}
steps=${@:-state chresp chrespseg}
for step in $steps; do
  case $step in state) state ;; reference) reference chresp ;; *) run $step ;; esac
done
echo "PRISM CHRESP DONE"
