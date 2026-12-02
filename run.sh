#!/bin/bash
set -e
cd "$(dirname "$0")/src"
P=${PYTHON:-python}
SETS="candidates_public candidates_private candidates2_public candidates2_private test_public test_private test2_public test2_private"
AUXS="kgq,ext1,ext2"

# 1. data processing
$P parse.py
for n in train $SETS; do $P feats.py $n; $P goeng.py $n; $P pattern.py $n; $P cropgen.py $n; done
$P make_aux.py
for n in $SETS kgq ext1 ext2; do $P kg_extract.py $n; done

# 2. sequence models
for s in "sf1|" "sf2|T=192 NL=6" "sf3|" "sf4|" "sf5|T=192" "sf6|DM=384"; do
  env EVERY=100000 EPI=8000 ${s#*|} $P seqnet.py 10000 1 ${s%%|*}
done
for s in "cf1|EPI=4000|6000" "cf2|EPI=4000 DM=384|6000" "cf3|EPI=6000|8000" \
         "tf1|EPI=4000 TRANS=1|6000" "tf2|EPI=4000 TRANS=1 DM=384|6000" "tf3|EPI=6000 TRANS=1|8000"; do
  IFS='|' read -r tag e st <<< "$s"
  env EVERY=100000 $e $P seqnet3.py $st 1 $tag
done

# 3. KataGo-feature heads
for sp in public private; do
  for s in 0 1 2 3 4 5 6 7 8 9; do
    o=$([ $s -lt 5 ] && echo 0 || echo 30)
    AUX=$AUXS $P kg_head.py $sp full 6000 256 $((s + o)) g$s
    AUX=$AUXS SIDES=own $P kg_head.py $sp full 6000 256 $((s + o + 10)) o$s
    AUX=$AUXS VPD=96 $P kg_head.py $sp full 6000 256 $((s + o + 20)) v$s
  done
  for s in 0 1 2 3 4; do AUX=$AUXS EPIW=1.0 $P kg_head.py $sp full 6000 256 $((s + 60)) q$s; done
done

# 4. pseudo labels + self-training
BASE=$(echo g{0..9} o{0..9} v{0..9} q{0..4} | tr ' ' ',')
$P blend.py --t2-kg $BASE --dump stage1
$P pseudo.py stage1 0.7
for sp in public private; do
  for s in 0 1 2 3 4 5 6 7; do PSEUDO=1 AUX=$AUXS $P kg_head.py $sp full 6000 256 $((s + 80)) u$s; done
done

# 5. final submission
$P blend.py ../submission.csv
