#!/usr/bin/env bash
# Scale study, step 2 (docs/roadmap.md, pre-registered 2026-11-26): the 5e18 point 18f on corpus
# track_c_v2g, then its compute-matched Branch-Train-MiX baseline.
#   setsid nohup bash experiments/track_c/run_scale_v2g.sh > logs/scale_v2g.log 2>&1 &
# The GPU is shared: each step starts only with enough free memory, and a step that fails (an
# out-of-memory error) is tried again; steps whose checkpoint exists are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
export TRACK_C_DATA=track_c_v2g HF_HUB_OFFLINE=1
PY=.venv/bin/python
CK=checkpoints/track_c
p=sc18f
mkdir -p logs
[ -f data/track_c_v2g/ctxv_code_train.bin ] || { echo "build data/track_c_v2g first (data.py docstring)"; exit 1; }

wait_gpu() {   # $1 MiB free
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)" -ge "$1" ]; do sleep 120; done
}
retry() {      # $1 MiB free, then the command
  local need=$1 n=0; shift
  until wait_gpu $need && "$@"; do
    n=$((n + 1)); [ $n -ge 40 ] && { echo "scale v2g: giving up after $n failures: $*"; exit 1; }
    echo "scale v2g: failed ($n), retrying in 120 s: $*"; sleep 120
  done
}

# WAIT_PID: a run_scale.py still running from an earlier driver; wait for it before going on
if [ -n "${WAIT_PID:-}" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 120; done
fi

# the mono step waits for 10 GB (mono_s); run_scale.py waits for 18 GB free before mono_m (free_m)
for step in seed experts mono gates eval diag; do
  need=10000
  retry $need $PY experiments/track_c/run_scale.py --point 18f --only $step
done

gate_flops=$($PY -c "import json; print(json.load(open('results/track_c/train_${p}_gate_conf.json'))['data']['flops'])")
[ -f $CK/${p}_btx_init.pt ] || retry 8000 $PY experiments/track_c/btx.py --point 18f
[ -f $CK/${p}_btx.pt ] || retry 16000 $PY experiments/track_c/train.py --name ${p}_btx --init $CK/${p}_btx_init.pt \
  --mix mixed=4 lang=1 facts=1 math=1 code=1 --flops "$gate_flops" --lr 1e-3 --batch-tokens 8192 --micro 2
retry 12000 $PY experiments/track_c/evaluate.py --tag ${p}_btx --systems model:${p}_btx
for dset in mixed_val mixed_long_val mixed_inline_val mixed_marked_val; do
  tag=${p}_btx; [ $dset = mixed_val ] || tag=${dset:6:-4}_${p}_btx
  retry 12000 $PY experiments/track_c/diag_mixed.py --tag $tag --data $dset --models ${p}_btx --gates ${p}_gate_conf
done
echo "scale v2g: all done"
