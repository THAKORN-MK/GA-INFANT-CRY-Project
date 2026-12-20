import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cry_features_4 import extract,NAMES
from discovery_4 import freeze
from dual_ga_4 import gpu_info,read,verify
from open_set_4 import P,C,simulate,choose_level,kernel_contrast,rates


class TestDual4(unittest.TestCase):
    def test_features(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'tone.wav'
            sf.write(path,np.sin(2*np.pi*440*np.arange(22050)/22050),22050)
            x=extract(path)
            self.assertEqual(len(x),574)
            self.assertEqual(len(set(NAMES)),len(x))
            self.assertTrue(np.isfinite(x).all())
            self.assertAlmostEqual(x[NAMES.index('pitch_hz_median')],440.,delta=4.)

    def test_splits(self):
        outer=C['labels'][0]
        rows=[dict(label=h,validation_fold=f) for h in C['labels'][1:] for f in range(1,4)]
        trials=list(simulate(rows,outer))
        self.assertEqual(len(trials),12)
        for tr,ca,k,u in trials:
            self.assertEqual(len(set(np.r_[tr,ca,k,u])),12)
            self.assertFalse(set(rows[i]['label'] for i in np.r_[tr,ca,k]) &
                             set(rows[i]['label'] for i in u))
        with self.assertRaises(ValueError):
            list(simulate(rows+[dict(label=outer,validation_fold=3)],outer))
        with self.assertRaises(ValueError):
            list(simulate(rows+[dict(label=rows[0]['label'],validation_fold=5)],outer))

    def test_threshold_direction(self):
        self.assertEqual(rates(np.array([1,2,3,1,3,4,5]),3,2,.5),(1.,.5))
        grid=[dict(recall=.78,frr=.18,q=.2),dict(recall=.95,frr=.33,q=.35)]
        self.assertEqual(choose_level(grid),grid[0])

    @unittest.skipUnless(os.getenv('GA_TEST_GPU')=='1','GPU')
    def test_loo_matches_explicit_refits(self):
        gpu_info()
        x=np.random.default_rng(4).normal(size=(33,24))
        ref,batch,cal=x[:16],x[16:28],x[28:]
        scores=kernel_contrast(ref,batch,cal)
        z=StandardScaler().fit(ref).transform(x).clip(-4,4)
        d=((z[:,None,:]-z[None,:,:])**2).sum(2)
        d/=np.median(d[:16,:16])
        kernel=.55*np.exp(-.45*d)+.45*np.exp(-2.5*d)
        targets=np.r_[np.zeros(16),np.ones(12)]-12/28
        for i,q in enumerate(np.r_[28:33,16:28]):
            ids=np.flatnonzero(np.arange(28)!=q)
            alpha=np.linalg.solve(kernel[np.ix_(ids,ids)]+.08*np.eye(len(ids)),targets[ids])
            self.assertAlmostEqual(scores[i],kernel[q,ids]@alpha,places=9)

    @unittest.skipUnless(os.getenv('GA_TEST_GPU')=='1','GPU')
    def test_search_freezes_both_arms(self):
        gpu_info()
        x=np.random.default_rng(5).normal(0.,.1,(160,574))
        x[:40]+=1
        for bank in [None,x[80:]]:
            with TemporaryDirectory() as tmp, patch.dict(P,seeds=[42],ga2_budget=17,
                    shortlist=2,screen_draws=2,selection_draws=3,audit_draws=4):
                d=Path(tmp)
                freeze(d,x[:80],bank)
                for f,sha in read(d/'frozen.json').items():
                    verify(d/f,sha)
                self.assertEqual(read(d/'selection.json')['primary'],'seed_42')
                self.assertEqual(len(read(d/'seed_42_trace.json')),17)
                with np.load(d/'coordinates.npz') as a:
                    self.assertEqual(a['z'].shape,(80,574 if bank is None else 592))
