#!/bin/bash
# Regression of this code against the released dataset, on the machine that holds the dataset (~/sim_video/data).
#   bash data_generation/tests/regress_against_dataset.sh [scratch folder, default ~/sim_video/regress_check]
# A. renders 5 MimicGen, 2 LIBERO and 3 ALOHA clips and compares every file with the dataset's file;
# B. rebuilds the three schema-3 manifests and compares them line by line with the dataset's manifests;
# C. unit tests; D. --help of every script; E. the inputs of the GRPO test-set step.
# The scripts run with HOME set to a folder inside the scratch folder: its sim_video/ holds links to the inputs, so
# every output lands in the scratch folder and the dataset is only read. Step F lists files changed elsewhere.
C=$(realpath -m "${1:-$HOME/sim_video/regress_check}"); mkdir -p "$C"; T=$(cd "$(dirname "$0")" && pwd); CODE=$(cd "$T/../.." && pwd); DG=$CODE/data_generation; REAL=~/sim_video; RT=$REAL/data/train_v1; PY=$REAL/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1
say() { echo; echo "=== $(date +%T) $*"; }
touch $C/marker
say "resources"; free -g | sed -n 2p; nvidia-smi --query-gpu=memory.used --format=csv,noheader
# ---------- home for renders
FH=$C/home_render; D=$FH/sim_video/data; mkdir -p $D/libero $D/aloha $D/train_v1
ln -sfn $REAL/third_party $FH/sim_video/third_party; ln -sfn $REAL/data/mimicgen $D/mimicgen
ln -sfn $REAL/data/libero/hdf5 $D/libero/hdf5; ln -sfn $REAL/data/libero_inspect $D/libero_inspect
cp -p $REAL/data/libero/task_prompts.json $REAL/data/libero/selection.json $D/libero/
ln -sfn $REAL/data/aloha/scripted_mj233 $D/aloha/scripted_mj233; ln -sfn $REAL/data/aloha/hf_human $D/aloha/hf_human
say "A1 MimicGen: render the 5 pilot clips"
(cd $DG/mimicgen && HOME=$FH MUJOCO_GL=egl nice -n 10 $PY mimicgen_clips.py --jobs jobs_pilot.json 2>&1 | cut -c1-200 | tail -6)
say "A2 LIBERO: render 2 jobs of the final job list"
$PY -c "import json; j = json.load(open('$REAL/data/libero/jobs_final.json')); json.dump([j[0], j[1051]], open('$FH/jobs2.json', 'w'))"
(cd $DG/libero && HOME=$FH MUJOCO_GL=egl nice -n 10 $PY render_libero.py $FH/jobs2.json --log regress 2>&1 | cut -c1-200 | tail -4)
say "A3 ALOHA scripted: render one episode of each task"
for t in transfer_cube insertion; do
  e=$(ls $RT/aloha/top | grep "^aloha_${t}_scripted_.*_top.mp4" | head -1 | sed 's/.*scripted_\([0-9]*\)_top.mp4/\1/')
  (cd $DG/aloha && HOME=$FH MUJOCO_GL=egl nice -n 10 $PY render_aloha_scripted.py --task $t --episodes $((10#$e)) 2>&1 | cut -c1-200 | tail -2)
done
say "A4 ALOHA human: convert one episode"
e=$(ls $RT/aloha/top | grep "^aloha_transfer_cube_human_.*_top.mp4" | head -1 | sed 's/.*human_\([0-9]*\)_top.mp4/\1/')
(cd $DG/aloha && HOME=$FH nice -n 10 $PY convert_aloha_human.py --episodes $((10#$e)) 2>&1 | cut -c1-200 | tail -2)
say "A: rendered files against the dataset"
$PY $T/compare_tree.py $D/train_v1/mimicgen $RT/mimicgen; $PY $T/compare_tree.py $D/train_v1/libero $RT/libero; $PY $T/compare_tree.py $D/train_v1/aloha $RT/aloha
# ---------- home for manifests (clip folders of the dataset are only read)
FM=$C/home_manifest; M=$FM/sim_video/data; mkdir -p $M/train_v1 $M/libero $M/aloha
ln -sfn $REAL/third_party $FM/sim_video/third_party; ln -sfn $REAL/data/mimicgen $M/mimicgen
for s in mimicgen libero aloha; do ln -sfn $RT/$s $M/train_v1/$s; done
cp -p $REAL/data/libero/manifest_libero_v2.jsonl $M/libero/; cp -p $REAL/data/aloha/human_list.json $M/aloha/
say "B1 ALOHA manifest"
(cd $DG/aloha && HOME=$FM nice -n 10 $PY make_manifest_aloha_v3.py --no-reviews 2>&1 | tail -2 | cut -c1-200)
$PY $T/compare_manifest.py $M/train_v1/manifest_aloha.jsonl $RT/manifest_aloha.jsonl.bak_before_test_split_2026-11-19
$PY $T/compare_manifest.py $M/train_v1/manifest_aloha.jsonl $RT/manifest_aloha.jsonl split
say "B2 LIBERO manifest"
(cd $DG/libero && HOME=$FM nice -n 10 $PY make_manifest_v3.py 2>&1 | tail -3 | cut -c1-200)
$PY $T/compare_manifest.py $M/train_v1/manifest_libero.jsonl $RT/manifest_libero.jsonl split
cmp -s $M/libero/v3_variants.json $REAL/data/libero/v3_variants.json && echo "  v3_variants.json identical" || echo "  v3_variants.json DIFFERENT"
say "B3 MimicGen manifest"
(cd $DG/mimicgen && HOME=$FM nice -n 10 $PY reprompt_v3.py --src $RT/scripts/mimicgen/parts/manifest_v2_final.jsonl --rejected $C/rejected_v3.jsonl 2>&1 | tail -3 | cut -c1-200)
$PY $T/compare_manifest.py $M/train_v1/manifest_mimicgen.jsonl $RT/manifest_mimicgen.jsonl split
say "C tests"
(cd $DG/simclip && MUJOCO_GL=egl nice -n 10 $PY tests/test_unit.py 2>&1 | tail -2 | cut -c1-200)
mkdir -p $C/tmp; (cd $DG/checker/v3_1 && TMPDIR=$C/tmp nice -n 10 $PY tests/test_v3.py 2>&1 | tail -1)
(cd $CODE/bonus_RL && nice -n 10 $PY tests/test_math.py 2>&1 | tail -1)
say "D command-line help of every script with arguments"
for f in $(grep -l "add_argument" $DG/mimicgen/*.py $DG/libero/*.py $DG/aloha/*.py $DG/assemble/*.py $CODE/bonus_RL/*.py $CODE/evaluation/flow/*.py $CODE/baseline/*.py); do
  p=$PY; case $f in */record_act_mj233.py) p=$REAL/third_party/aloha_env/bin/python;; esac
  (cd $(dirname $f) && HOME=$FM MUJOCO_GL=egl timeout 120 $p $(basename $f) --help > $C/help.out 2>&1) && echo "  ok   ${f#$CODE/}" || { echo "  FAIL ${f#$CODE/}"; tail -3 $C/help.out | cut -c1-200; }
done
say "E GRPO: inputs of the test-set step (no model loaded)"
(cd $CODE/bonus_RL && nice -n 10 $PY -u val_eval.py --conditions $REAL/grpo/conditions/test50_baseline_frames/conditions.csv --run $REAL/grpo/runs/grpo_main --out $C/grpo_out --iters 50 --max_videos 50 --check_only --frozen_check $REAL/grpo/conditions/test50_baseline_frames/check3.csv --frozen_ref $REAL/grpo/conditions/test50_baseline_frames/baseline_videos 2>&1 | tail -4 | cut -c1-220)
say "F files changed outside the scratch folder since the start"
find $REAL/data $REAL/grpo -newer $C/marker -not -path "$C/*" -not -path "$REAL/clean_check/*" 2>/dev/null | head -10; echo "  (end of list)"
find $CODE -name __pycache__ | head -3
echo "REGRESS END $(date +%T)"
