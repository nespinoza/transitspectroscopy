#!/bin/bash
# Queue of prism_fetch_frame.py over the reduced PRISM visits that have no full-frame product (from validation/).
PY=~/anaconda3/envs/transitspectroscopy-py313/bin/python
F=prism_multi/prism_fetch_frame.py
$PY $F wd0145 40 jw01647001001_03101_00001 || exit 1
$PY $F kepler51 200 jw02454001001_04101_00001 || exit 1
$PY $F toi3714 200 jw03171013001_04101_00001 || exit 1
$PY $F kepler167 200 jw06491001001_04101_00001 || exit 1
$PY $F hats72 200 jw05924010001_04101_00001 || exit 1
$PY $F lp791 200 jw01201401001_04101_00001 || exit 1
$PY $F ph2 200 jw03235001001_04101_00001 jw03235001001_04102_00001 || exit 1
$PY $F teegarden 200 jw03784001001_04101_00001 || exit 1
$PY $F toi3984 200 jw03171001001_04101_00001 || exit 1
$PY $F toi4010 200 jw05894001001_04102_00001 || exit 1
$PY $F toi4010b 200 jw05894002001_04102_00001 || exit 1
$PY $F toi4010c 200 jw05894003001_04102_00001 || exit 1
$PY $F wasp103 200 jw05022001001_04102_00001 || exit 1
$PY $F wasp19a 200 jw05924012001_04101_00001 || exit 1
$PY $F wasp19b 200 jw01274009001_04102_00001 || exit 1
$PY $F wasp6 200 jw05924016001_04101_00001 || exit 1
echo ALL DONE
