"""PC: the rig's microphone background while playing, for the simulator's FluteSound (yamabiko_step8_sim.py --hear sound).

    python scripts/yamabiko_noise_bank.py          # -> runs/step8r/noise_bank.npy and .json

Cut from the rig's eval recordings (runs/real/eval/*_step8_rig/*_play*.npz) where the valve had been shut for 12
steps or more (the fan, the motor, the room; pieces of 0.2 s or longer, the low-gain sessions left out), and the
level of the flute when the valve is open (rms per 10 ms block: median, 10th and 90th percentile).
"""
import glob, numpy as np, json
import pathlib
pathlib.Path('runs/step8r').mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob('runs/real/eval/*_step8_rig/*_play*.npz'))
bank, rms_open, rms_shut = [], [], []
for f in files:
    d = np.load(f, allow_pickle=True)
    if '0/pcm' not in d.files: continue
    pcm = d['0/pcm'].astype(np.float32) / 32768.0; valve = d['0/valve'][0] > .5; pwm = d['0/pwm'][0]
    T = len(valve)
    if len(pcm) < T * 160 or np.abs(pcm).max() < .05: continue      # skip the low-gain sessions
    blocks = pcm[:T * 160].reshape(T, 160)
    shut = np.convolve(~valve, np.ones(12), 'full')[:T] >= 12
    open_ = np.convolve(valve, np.ones(12), 'full')[:T] >= 12
    r = np.sqrt((blocks ** 2).mean(1))
    rms_open += list(r[open_]); rms_shut += list(r[shut])
    # runs of shut blocks, 160 samples each, kept as continuous pieces of at least 0.2 s
    t = 0
    while t < T:
        if shut[t]:
            u = t
            while u < T and shut[u]: u += 1
            if u - t >= 20: bank.append(blocks[t:u].reshape(-1))
            t = u
        else: t += 1
bank = np.concatenate(bank).astype(np.float32)
print(len(files), 'takes; bank', len(bank) / 16000, 's; rms open median %.4f shut median %.4f ratio %.1f dB' % (
    np.median(rms_open), np.median(rms_shut), 20 * np.log10(np.median(rms_open) / np.median(rms_shut))))
np.save('runs/step8r/noise_bank.npy', bank)
json.dump({'rms_open': float(np.median(rms_open)), 'rms_shut': float(np.median(rms_shut)),
           'rms_open_p10_p90': [float(np.percentile(rms_open, 10)), float(np.percentile(rms_open, 90))]},
          open('runs/step8r/noise_bank.json', 'w'))
