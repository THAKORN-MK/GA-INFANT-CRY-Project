"""Clip-local summary; no fitted statistics and no input from other clips."""
import librosa
import numpy as np

BINS = [f"{block}_{i+1:02}" for block,n in (("mfcc",40),("delta",40),("delta2",40),("logmel",64),("chroma",12)) for i in range(n)]
NAMES = [f"{stat}_{b}" for stat in ("mean","std") for b in BINS]

def extract(path):
    y,sr=librosa.load(path,sr=22050,mono=True,res_type="soxr_hq")
    y,_=librosa.effects.trim(y,top_db=20)
    if not len(y) or not np.isfinite(y).all() or np.max(np.abs(y))==0:
        raise ValueError(f"Empty, silent or invalid clip: {path}")
    y=y/np.max(np.abs(y))
    real_frames=min(128,1+len(y)//512)
    y=np.pad(y,(0,max(0,4096-len(y))))
    kw=dict(y=y,sr=sr,n_fft=2048,hop_length=512)
    m=librosa.feature.mfcc(**kw,n_mfcc=40)
    mel=librosa.power_to_db(librosa.feature.melspectrogram(**kw,n_mels=64),ref=np.max)
    matrix=np.vstack([m,librosa.feature.delta(m,width=9),librosa.feature.delta(m,order=2,width=9),
                      mel,librosa.feature.chroma_stft(**kw,n_chroma=12)])[:,:real_frames]
    x=np.concatenate([matrix.mean(axis=1),matrix.std(axis=1)])
    if x.shape!=(392,) or not np.isfinite(x).all(): raise ValueError(path)
    return x
