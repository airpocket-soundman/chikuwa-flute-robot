#!/usr/bin/env bash
# PC: take the model parameters again after the actuator's motor is changed.  Only the twin and the two
# networks that drive the plunger depend on the motor; the ear, the memory, the key and the end networks do not,
# so they are kept as they are.  Give the calibration record pulled from the UNO Q:
#
#   bash scripts/yamabiko_refit_motor.sh runs/real/calibration_y1f80_06.npz y1f80_06
#   FIT_STEPS=30 TRAIN_STEPS=20 bash scripts/yamabiko_refit_motor.sh <cal> rehearsal   # a short rehearsal
#
# Writes runs/refit_<tag>/ and prints what to copy into a new models/<step>/ folder.  Needs torch (GPU helps).
# Before this: check that pwm > 0 raises the pitch (otherwise every program needs --flip), then calibrate on
# the rig (the play page's キャリブレーション, or scripts/yamabiko_twin_calibrate.py).
set -e
cd "$(dirname "$0")/.."
CAL="${1:?give the calibration .npz pulled from the UNO Q}"
TAG="${2:-$(basename "$CAL" .npz)}"
O="runs/refit_$TAG"
BASE="${BASE:-models/step8p8}"          # the actuator and valve to start from (step8p8 / step8p9 share them)
PLANT="${PLANT:-yamabiko1_fan80}"      # the fan the step8 profiles use ("fan": 0.8); yamabiko1 is fan 50 %
FIT_STEPS="${FIT_STEPS:-300}"
TRAIN_STEPS="${TRAIN_STEPS:-400}"
mkdir -p "$O"

# 1. the twin: the motor's speed and torque, the friction, the deadband, the tube and the delays
python scripts/yamabiko_twin_fit.py "$CAL" --out "$O/twin" --plant "$PLANT" --fit-steps "$FIT_STEPS" \
    2>&1 | tee "$O/twin.log"

# 2. the actuator network, re-learnt around the new twin (the flags of runs/tick20/chain_off2.sh: 20 ms tick,
#    the record of the previous play, the flute's offset spread over +-15 cent)
python scripts/yamabiko_nn_train.py "$O/twin.json" --teacher runs/yamabiko_residual_v1.pt \
    --init "$BASE/nn_f80_t20_off_02.pt" --prev-play --offset-spread 15 --plays 4 --eval-plays 5 \
    --soft-deadband 0.05 --steps "$TRAIN_STEPS" --smooth 0.6 --spread 0.12 --batch 32 --lr 7e-4 \
    --song-steps 400 --out "$O/nn_f80_t20_$TAG" 2>&1 | tee "$O/actuator.log" | tail -3

# 3. its valve network
python scripts/yamabiko_valve_train.py "$O/twin.json" --actuator "$O/nn_f80_t20_$TAG.pt" --target travel \
    --twin-free --out "$O/valve_t20_$TAG" 2>&1 | tee "$O/valve.log" | tail -3

cat <<MSG

Done: $O
  twin.json                      the new twin (check its fit error: over about 10 cent means calibrating again)
  nn_f80_t20_$TAG{.pt,_runtime.npz}   the actuator
  valve_t20_$TAG{.pt,_runtime.npz}    its valve

To make a step of it (keeping the ear, the memory, the key and the end networks of $BASE):

  S=models/step8p9m && mkdir -p \$S && cp $BASE/profile.json \$S/
  cp $BASE/{ear_*,mem_*,heads_*}*.npz \$S/ 2>/dev/null || true
  cp $O/nn_f80_t20_$TAG_runtime.npz \$S/ && cp $O/valve_t20_$TAG_runtime.npz \$S/
  \$EDITOR \$S/profile.json          # name, title, runtime, valve_runtime
  python scripts/export_step8_run_onnx.py --step step8p9m
  python scripts/yamabiko_step8_sim.py --step step8p9m --baseline classic_ear2 --songs 12 --rigs 1 --plays 2 --seed 41
MSG
