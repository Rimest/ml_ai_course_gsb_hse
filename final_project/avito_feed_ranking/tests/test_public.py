"""Checks against the published tables, independent of the training environment."""
import csv,unittest
from pathlib import Path
from statistics import mean

R=Path(__file__).resolve().parents[1]/'research'
def rows(name):
    with (R/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

class Presentation(unittest.TestCase):
    def test_value(self):
        table={row['policy']:float(row['hits'])*100-float(row['places'])*4000 for row in rows('test_econ04.csv')}
        delta=table['Prob03']-table['Blend12']
        self.assertEqual(round(delta),7633)
        self.assertEqual(round(delta/table['Blend12']*100,1),52.4)
        seg=[r for r in rows('segments05.csv') if r['by']=='length']
        self.assertEqual(sum(int(r['feeds']) for r in seg),14423)
        gains={r['group']:(float(r['prob03'])-float(r['blend12']))*int(r['feeds'])/14423 for r in seg}
        self.assertAlmostEqual(sum(gains.values()),delta,places=6)
        self.assertEqual(round(gains['101–301']/delta*100,1),84.6)

    def test_control_model(self):
        a=rows('abl_f15_cpu.csv')
        ref=next(float(i['ndcg']) for i in a if i['variant']=='random')
        def gain(key):
            runs=[i for i in a if i['variant']==key and int(i['trees'])==120]
            self.assertEqual(sorted(int(i['seed']) for i in runs),[7,42,123])
            return mean(float(i['ndcg']) for i in runs)-ref
        self.assertEqual(round(100*gain('without_f1_f5')/gain('all'),1),85.3)

    def test_length_mix(self):
        dev=sorted((r for r in rows('segments03.csv') if r['group']=='length'), key=lambda r:int(r['bin']))
        val=[r for r in rows('segments05.csv') if r['by']=='length']
        self.assertEqual([r['group'] for r in val],['5–20','21–50','51–100','101–301'])
        self.assertEqual(len(dev),4)
        ndcg=sum(float(d['old'])*int(v['feeds']) for d,v in zip(dev,val))/14423
        self.assertEqual(round(ndcg,4),0.3686)
