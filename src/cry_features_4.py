"""Clip-local features. Neither names nor other recordings enter the extractor."""
import librosa
import numpy as np
from acoustics import NAMES as ORIGINAL, extract as original

TRACKS = ['pitch_hz','rms','centroid','bandwidth','rolloff','flatness','zcr','flux',
          'periodicity'] + [f'mfcc_full_{i}' for i in range(20)]
STATS = ['p10','median','p90','std','mean_abs_step','p90_abs_step']
NAMES = ORIGINAL + [f'{k}_{s}' for s in STATS for k in TRACKS] + [
    f'rms_acf_{i}' for i in (2,4,8,16,32)] + ['rms_active','rms_onsets_per_sec','pitch_valid']


def extract(path):
    base = original(path)
    y, sr = librosa.load(path, sr=22050, mono=True, res_type='soxr_hq')
    y, _ = librosa.effects.trim(y, top_db=20)
    y = y/np.max(np.abs(y))
    y = np.pad(y, (0,max(0,4096-len(y))))
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    power = S*S
    m = librosa.feature.melspectrogram(S=power,sr=sr,n_mels=64)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(m,ref=np.max),n_mfcc=20)
    rms = librosa.feature.rms(S=S)[0]
    active = rms > .15*rms.max()
    pitch = librosa.yin(y,sr=sr,fmin=100,fmax=1200,frame_length=2048,hop_length=512)
    ac = np.fft.irfft(power,axis=0)
    periodicity = ac[19:221].max(0)/np.maximum(ac[0],1e-8)
    valid = active & (periodicity>.3) & np.isfinite(pitch)
    pitch[~valid] = np.median(pitch[valid]) if valid.any() else 0.
    norm = S/np.maximum(S.sum(0),1e-8)
    flux = np.linalg.norm(np.diff(norm,axis=1,prepend=norm[:,:1]),axis=0)
    tracks = np.vstack([pitch,rms,librosa.feature.spectral_centroid(S=S,sr=sr),
        librosa.feature.spectral_bandwidth(S=S,sr=sr),librosa.feature.spectral_rolloff(S=S,sr=sr),
        librosa.feature.spectral_flatness(S=S),librosa.feature.zero_crossing_rate(y),
        flux,periodicity,mfcc])
    step = np.abs(np.diff(tracks,axis=1))
    z = rms-rms.mean()
    acf = [np.dot(z[:-k],z[k:])/max(np.dot(z,z),1e-10) for k in (2,4,8,16,32)]
    rhythm = [active.mean(),np.sum(active[1:] & ~active[:-1])*sr/len(y),valid.mean()]
    vec = np.concatenate([base,np.percentile(tracks,[10,50,90],axis=1).ravel(),
             tracks.std(1),step.mean(1),np.percentile(step,90,axis=1),acf,rhythm]).astype(np.float64)
    if len(vec)!=len(NAMES) or not np.isfinite(vec).all():
        raise ValueError(f'Invalid acoustic vector for {path}')
    return vec
