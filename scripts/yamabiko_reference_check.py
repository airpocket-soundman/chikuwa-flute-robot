"""PC: the reference ear (flute_rl/yamabiko/reference_ear.py) and the old transcription (whistle.whistle_track,
YIN, then whistle.clean_track) against the truth.

    python scripts/yamabiko_reference_check.py

1. Synthetic whistles (ear_synth.phrase with detail=True: the pitch and the tone's level per sample).  A frame
   sounds when the tone's level at its centre is over 0.1 of the loudest.  Pitch error, voicing agreement, the
   notes' onsets and offsets (signed / absolute, ms), rests the transcription invents inside a note, and the true
   rests it keeps, by length.  Also with a loud room.
2. Real whistles (runs/real/whistle_data/*_whistle.npz) with rests of known length cut into their long notes
   (3 ms fades, a quiet take's room in the hole): how many are found and the error of their length.

(scripts/yamabiko_truth_check.py's synthetic part took the truth from phrase's causal training labels, where
the frames at a note's edges are "unsure" and count as silence: it made YIN look worse than it is.)
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from flute_rl.yamabiko.ear_synth import phrase
from flute_rl.yamabiko.whistle import whistle_track, clean_track, _runs
from flute_rl.yamabiko.reference_ear import reference_track
BINS=((0,40),(40,60),(60,120),(120,250),(250,10**6))
def truth(pitch, env, n, thr):
    # frame i centred at i*160+320; sounding if tone level over thr at the centre (10 ms mean)
    c=np.arange(n)*160+320
    lvl=np.array([env[max(0,k-80):k+80].mean() for k in c]); p=np.array([pitch[min(k,len(pitch)-1)] for k in c])
    v=(lvl>thr)&np.isfinite(p)
    return np.where(v,p,np.nan)
def score(est,tr):
    ev,tv=np.isfinite(est),np.isfinite(tr); both=ev&tv; e=np.abs(est[both]-tr[both])
    rests=[((b-a)*10, bool((~ev[a:b]).any())) for a,b in _runs(~tv)[1:-1]]
    false=[((b-a)*10) for a,b in _runs(~ev)[1:-1] if tv[a:b].all()]
    on=np.flatnonzero(np.diff(np.r_[0,ev.astype(int)])==1); off=np.flatnonzero(np.diff(np.r_[ev.astype(int),0])==-1)+1
    ons=[];offs=[]
    for a,b in _runs(tv):
        if len(on): ons.append((on[np.abs(on-a).argmin()]-a)*10)
        if len(off): offs.append((off[np.abs(off-b).argmin()]-b)*10)
    return e,np.mean(ev==tv),rests,false,ons,offs,len(_runs(tv))
def run(fn,name,thr=.1,songs=60,noise=(-75,-60)):
    rng=np.random.default_rng(11); E=[];A=[];R=[];F=[];ON=[];OFF=[];N=0
    for _ in range(songs):
        x,_,_,pitch,env=phrase(rng,float(rng.uniform(4,12)),detail=True)
        x=x+rng.normal(0,10**(rng.uniform(*noise)/20),len(x)).astype(np.float32)
        est=fn(x); tr=truth(pitch,env,len(est),thr)
        e,a,r,f,on,off,n=score(est,tr); E+=list(e);A.append(a);R+=r;F+=f;ON+=on;OFF+=off;N+=n
    E=np.array(E);ON=np.array(ON);OFF=np.array(OFF);near=lambda x:x[np.abs(x)<=100]
    print(f"{name:14s} pitch med {np.median(E):.1f} p90 {np.percentile(E,90):.1f} in25 {np.mean(E<=25):.3f} >100 {np.mean(E>100):.4f} | voicing {np.mean(A):.3f} | onset {near(ON).mean():+.0f}/{np.abs(near(ON)).mean():.0f} offset {near(OFF).mean():+.0f}/{np.abs(near(OFF)).mean():.0f} ms | false rests {len(F)}/{N} notes | rests kept "+" ".join(f"{a}-{b if b<10**6 else ''}:{np.mean([k for ms,k in R if a<=ms<b] or [np.nan]):.2f}({sum(a<=ms<b for ms,_ in R)})" for a,b in BINS))


def gaps():
    rng=np.random.default_rng(5)
    files=[p for p in sorted(pathlib.Path("runs/real/whistle_data").glob("*_whistle.npz"))]
    quiet=np.load(sorted(pathlib.Path("runs/real/whistle_data").glob("*_quiet.npz"))[0])["pcm"].astype(np.float64)
    GAPS=(30,50,80,120)
    res={k:{g:[0,0,[],[]] for g in GAPS} for k in ("yin","ref")}
    for p in files[::2]:
        pcm=np.load(p)["pcm"].astype(np.float64); y=clean_track(whistle_track(pcm,16000),max_gap_steps=2); r=reference_track(pcm,16000)
        n=min(len(y),len(r)); both=np.isfinite(y[:n])&np.isfinite(r[:n])
        x=pcm.copy(); cuts=[]
        for a,b in _runs(both):
            if b-a<35: continue
            g=int(rng.choice(GAPS)); mid=(a+b)//2; s0=mid*160+320-g*8; s1=s0+g*16; f=48   # 3 ms fades
            env=np.ones(len(x)); env[s0:s1]=0; env[s0-f:s0]=np.linspace(1,0,f); env[s1:s1+f]=np.linspace(0,1,f)
            q0=rng.integers(0,len(quiet)-(s1-s0)-2*f); x[s0-f:s1+f]=x[s0-f:s1+f]*env[s0-f:s1+f]+quiet[q0:q0+s1-s0+2*f]*(1-env[s0-f:s1+f])
            cuts.append((g,(s0-320)/160,(s1-320)/160,a,b))
        for k,fn in (("yin",lambda z: clean_track(whistle_track(z,16000),max_gap_steps=2)),("ref",lambda z: reference_track(z,16000))):
            v=np.isfinite(fn(x))
            for g,t0,t1,a,b in cuts:
                seg=~v[a:b]; rr=_runs(seg); res[k][g][1]+=1
                if rr:
                    a2,b2=max(rr,key=lambda ab:ab[1]-ab[0]); res[k][g][0]+=1; res[k][g][2].append((a2+a-t0)*10); res[k][g][3].append((b2+a-t1)*10)
    for k in res:
        print(k," ".join(f"{g}ms: found {res[k][g][0]}/{res[k][g][1]} len err {np.mean(np.array(res[k][g][3])-np.array(res[k][g][2])) if res[k][g][2] else float('nan'):+.0f}ms" for g in GAPS))


if __name__=="__main__":
    yin=lambda x: clean_track(whistle_track(x,16000),max_gap_steps=2)
    ref=lambda x: reference_track(x,16000)
    run(lambda x: whistle_track(x,16000),"yin raw"); run(yin,"yin clean"); run(ref,"reference")
    print("-- loud room (-55..-40 dB)"); run(yin,"yin clean",noise=(-55,-40),songs=30); run(ref,"reference",noise=(-55,-40),songs=30)
    print("-- real whistles, rests cut in"); gaps()
