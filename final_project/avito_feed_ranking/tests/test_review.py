from pathlib import Path
import unittest,sys,json,hashlib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path('research').resolve()))
from evaluate import measure
from policy03 import decision
from decision03 import Selector,fields
import torch

class Audit(unittest.TestCase):
    @unittest.skipUnless(Path('models.sha256.json').is_file(),'Private weight manifest is not distributed')
    def test_weights(self):
        m=json.loads(Path('models.sha256.json').read_text())
        self.assertEqual(len(m),75)
        for f,h in m.items():
            self.assertEqual(hashlib.sha256(Path(f).read_bytes()).hexdigest(),h)
    def test_metric(self):
        x=pd.DataFrame(dict(feed_id=[1]*5+[2]*5,target=[1,0,0,0,0]*2))
        np.testing.assert_allclose(measure(x,x.target.to_numpy().astype(float))[0],1)
        np.testing.assert_allclose(measure(x,np.ones(10))[0],1/np.log2(6))
        np.testing.assert_allclose(measure(x,None,2)[1],.4)
    def test_prefix(self):
        p=np.array([[.04,.02,.01],[.05,.04,.01],[.03,.2,.9]])
        ok=np.array([[1,1,1],[1,1,1],[1,1,0]],bool)
        np.testing.assert_array_equal(decision(p,ok),[0,1,2])
    def test_economy(self):
        e=pd.read_csv('research/test_econ04.csv')
        np.testing.assert_allclose(e.hits*100-e.places*4000,e.rub_1000)
    @unittest.skipUnless(Path('research/frozen.json').is_file(),'Requires locally trained models')
    @unittest.skipUnless(torch.cuda.is_available(),'Requires CUDA')
    def test_synthetic_inference(self):
        x=np.random.default_rng(42).random((45,len(fields))).astype('f')
        x[:,fields.index('category_id')]=1
        sizes=[5,40]
        s,k,ix,p=Selector().select(x,sizes)
        self.assertTrue(np.isfinite(s).all())
        for j,n in enumerate(sizes):
            self.assertEqual(k[j],np.argmax([sum(p[j,:q])*100-4*q for q in range(min(n,30)+1)]))
            self.assertEqual(len(set(ix[j])),k[j])
            self.assertTrue(all(0<=i<n for i in ix[j]))
