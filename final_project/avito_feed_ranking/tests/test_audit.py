"""Regression tests added by the independent review. Synthetic data only; no competition records."""
from pathlib import Path
import unittest, sys, json, subprocess, shutil, tempfile, os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / 'research'
sys.path.insert(0, str(RESEARCH))
os.environ.setdefault('AVITO_SHARDS', tempfile.mkdtemp(prefix='shards_'))  # wide.py creates this folder on import
from evaluate import measure
from policy03 import decision


def reference_ndcg(labels, scores, cutoff=None):
    """Same formula as reference/baseline/calculate_metrics.py, NumPy branch."""
    ranked = labels[np.lexsort((labels, -scores))]
    ideal = np.sort(labels)[::-1]
    disc = 1 / np.log2(np.arange(len(labels)) + 2)
    den = ideal[:cutoff] @ disc[:cutoff]
    return ranked[:cutoff] @ disc[:cutoff] / den if den else 1.0


def random_feeds(rng, groups):
    n = rng.integers(5, 40, groups)
    y = (rng.random(n.sum()) < .15).astype(int)
    a = np.r_[0, np.cumsum(n)[:-1]]
    for j, m in zip(a, n):
        if not y[j:j + m].any():
            y[j + rng.integers(m)] = 1
    return n, a, y


class Metric(unittest.TestCase):
    def test_ndcg_matches_reference_with_ties(self):
        from catboost.utils import eval_metric
        rng = np.random.default_rng(0)
        for _ in range(100):
            n, a, y = random_feeds(rng, rng.integers(1, 8))
            s = rng.integers(0, 3, len(y)).astype(float)  # many exact ties
            x = pd.DataFrame(dict(feed_id=np.repeat(np.arange(len(n)), n), target=y))
            z, h = measure(x, s, 12)
            ref = [reference_ndcg(y[j:j + m], s[j:j + m]) for j, m in zip(a, n)]
            np.testing.assert_allclose(z, ref, atol=1e-12)
            hits = [y[j:j + m][np.lexsort((y[j:j + m], -s[j:j + m]))][:12].sum() for j, m in zip(a, n)]
            np.testing.assert_array_equal(h, hits)
            cb = eval_metric(y.tolist(), s.tolist(), 'NDCG:type=Base',
                             group_id=np.repeat(np.arange(len(n)), n).tolist())[0]
            self.assertAlmostEqual(z.mean(), cb, places=12)

    def test_random_expectation(self):
        rng = np.random.default_rng(1)
        n, a, y = random_feeds(rng, 3)
        x = pd.DataFrame(dict(feed_id=np.repeat(np.arange(len(n)), n), target=y))
        z, h = measure(x, None, 5)
        sims = np.mean([measure(x, rng.random(len(y)), 5)[0] for _ in range(4000)], 0)
        np.testing.assert_allclose(z, sims, atol=.01)
        np.testing.assert_allclose(h, np.minimum(5, n) * np.add.reduceat(y, a) / n)

    def test_feed_without_positive_is_a_precondition(self):
        x = pd.DataFrame(dict(feed_id=[1] * 5, target=[0] * 5))
        with self.assertRaises(AssertionError):
            measure(x, np.arange(5.))
        self.assertEqual(reference_ndcg(np.zeros(5, int), np.arange(5.)), 1.0)


class Decision(unittest.TestCase):
    def test_prefix_rule_bruteforce(self):
        rng = np.random.default_rng(3)
        for cost in [2, 4, 6, 8]:
            sizes = rng.integers(5, 60, 400)
            ok = np.arange(30)[None, :] < np.minimum(sizes, 30)[:, None]
            # Dyadic probabilities make 100*p - cost exact, so ties are real ties.
            p = rng.integers(0, 8, (400, 30)) / 64 * ok
            k = decision(p, ok, cost)
            for j in range(400):
                obj = [100 * p[j, :q].sum() - cost * q for q in range(min(sizes[j], 30) + 1)]
                best = max(obj)
                self.assertEqual(k[j], min(q for q, v in enumerate(obj) if abs(v - best) < 1e-9))
            k1 = decision(p, ok, cost, at_least_one=True)
            self.assertTrue((k1 >= 1).all() and (k1 <= np.minimum(sizes, 30)).all())


@unittest.skipUnless((RESEARCH/'frozen.json').exists(), 'Requires locally trained models')
class Inference(unittest.TestCase):
    def test_selector_without_cuda(self):
        """The frozen selector must also run where CUDA is unavailable (previously RuntimeError)."""
        from decision03 import Selector, fields
        x = np.random.default_rng(42).random((45, len(fields))).astype('f')
        x[:, fields.index('category_id')] = 1
        sizes = [5, 40]
        s, k, ix, p = Selector().select(x, sizes)
        self.assertTrue(np.isfinite(s).all())
        for j, n in enumerate(sizes):
            self.assertEqual(k[j], np.argmax([sum(p[j, :q]) * 100 - 4 * q for q in range(min(n, 30) + 1)]))
            self.assertEqual(len(set(ix[j])), k[j])
            self.assertTrue(all(0 <= i < n for i in ix[j]))
        # Feed order must not matter: score the two feeds in reverse order.
        y = np.vstack([x[5:], x[:5]])
        s2, k2, _, _ = Selector().select(y, sizes[::-1])
        np.testing.assert_allclose(np.r_[s2[40:], s2[:40]], s, atol=1e-6)
        np.testing.assert_array_equal(k2[::-1], k)


class Features(unittest.TestCase):
    def test_canonical_features_are_permutation_invariant(self):
        sys.path.insert(0, str(Path(__file__).parent))
        from synthetic import table, bank
        from wide import compute
        import pyarrow as pa
        rng = np.random.default_rng(5)
        B = bank(rng, 500)
        t = table(rng, 12, len(B), [22, 24], train=False)
        a = compute(t, B)
        rows, ix, off = t.to_pylist(), [], 0
        for r in rows:
            p = rng.permutation(len(r['item_id']))
            for k in ['item_id', 'category_id', 'item_id__embedding_idx', 'f1', 'f2', 'f3', 'f4', 'f5']:
                r[k] = [r[k][i] for i in p]
            ix.extend(p + off)
            off += len(p)
        b = compute(pa.Table.from_pylist(rows, schema=t.schema), B)
        np.testing.assert_array_equal(a['x'][ix], b['x'])

    def test_history_order_is_used_as_recency(self):
        # Course check: candidates have no order, history does. Index 0 is the newest event.
        sys.path.insert(0, str(Path(__file__).parent))
        from synthetic import table, bank
        from wide import compute, fields
        import pyarrow as pa
        rng = np.random.default_rng(9)
        B = bank(rng, 300)
        t = table(rng, 2, len(B), [22], train=False, nmin=6, nmax=6, hmax=0)
        rows = t.to_pylist()
        cat = rows[0]['category_id'][0]
        other = (cat + 1) % 54
        hist = lambda cats: dict(history__item_id=[7] * 20, history__item_id__embedding_idx=[-1] * 20,
                                 history__category_id=cats, history__event_type=[1] * 20, history__event_source=[1] * 20)
        rows[0].update(hist([cat] + [other] * 19))
        rows[1] = dict(rows[0], feed_id=rows[0]['feed_id'] + 1, **hist([other] * 19 + [cat]))
        x = compute(pa.Table.from_pylist(rows, schema=t.schema), B)['x'].astype(float)
        n = len(rows[0]['item_id'])
        first, last = x[0], x[n]
        self.assertEqual(first[fields.index('share')], last[fields.index('share')])
        self.assertEqual(first[fields.index('hist_len')], last[fields.index('hist_len')])
        self.assertGreater(first[fields.index('recent')], last[fields.index('recent')])
        self.assertGreater(first[fields.index('last10')], last[fields.index('last10')])


class Course05(unittest.TestCase):
    """Helpers of the descriptive val tables in research/course05.py."""
    def test_prefix_hits_match_measure_with_ties(self):
        from course05 import prefix_hits
        rng = np.random.default_rng(3)
        n, a, y = random_feeds(rng, 300)
        s = rng.integers(0, 4, n.sum()).astype(float)
        cum, size = prefix_hits(y, s, n)
        f = pd.DataFrame({'feed_id': np.repeat(np.arange(len(n)), n), 'target': y})
        for k in (1, 5, 12, 30):
            np.testing.assert_allclose(cum[:, k], measure(f, s, k)[1])
        np.testing.assert_array_equal(size[:, 12], np.minimum(n, 12))

    def test_best_prefix_matches_decision(self):
        from course05 import best_prefix
        rng = np.random.default_rng(4)
        p = rng.integers(0, 65, (500, 30)) / 64
        ok = np.arange(30)[None, :] < rng.integers(5, 31, 500)[:, None]
        for c in (2, 4, 6, 8):
            np.testing.assert_array_equal(best_prefix(100 * p - c, ok), decision(p, ok, c))

    def test_odds_multiplier(self):
        from course05 import odds
        p = np.linspace(0, 1, 11)
        np.testing.assert_allclose(odds(p, 1.0), p)
        q = odds(p[1:-1], 0.5)
        np.testing.assert_allclose(q / (1 - q), 0.5 * p[1:-1] / (1 - p[1:-1]))


class DataAccess(unittest.TestCase):
    """The notebook explains how to obtain the archive instead of failing deep inside REPLAY."""
    def test_missing_wrong_and_valid_archive(self):
        import hashlib
        import data_access as d
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'competition.zip'
            self.assertEqual(d.status(path), 'нет')
            with self.assertRaises(FileNotFoundError) as e:
                d.verify(path)
            self.assertIn('private_work/competition.zip', str(e.exception))
            path.write_bytes(b'not the archive')
            self.assertEqual(d.status(path), 'другой размер')
            with self.assertRaises(ValueError):
                d.verify(path)
            with self.assertRaises(ValueError):
                d.verify(path, size=15, digest='0' * 64)
            good = hashlib.sha256(b'not the archive').hexdigest()
            self.assertEqual(d.status(path, size=15), 'найден')
            self.assertEqual(d.verify(path, size=15, digest=good), path)
            self.assertEqual(d.sha256(path, chunk=4), good)


class Charts(unittest.TestCase):
    def test_every_notebook_chart_builds_from_saved_tables(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import charts
        charts.setup()
        r = lambda name: pd.read_csv(RESEARCH / f'{name}.csv')
        local = r('explain04')
        figures = [charts.hyper(r('wide16_')), charts.ladder(r('comparison04').set_index('Unnamed: 0')),
                   charts.economics(r('test_econ04').set_index('policy')), charts.money_k(r('fixed_k05'), r('cost05')),
                   charts.calibration(r('calibration05'), r('place05')), charts.segments(r('segments05')),
                   charts.importance(r('importance04')), charts.shapley(local, list(local.columns[5:]))]
        for fig in figures:
            fig.canvas.draw()
            self.assertTrue(fig.axes)
            plt.close(fig)
        self.assertEqual(charts.num(-1234.5, 1), '\u22121\u2009234,5')
        self.assertEqual(charts.num(-0.001, 2), '0,00')


class SavedTables(unittest.TestCase):
    def read(self, name, **kw):
        return pd.read_csv(RESEARCH / name, **kw)

    def test_final_tables_are_consistent(self):
        comp = self.read('comparison04.csv', index_col=0)
        econ = self.read('test_econ04.csv', index_col=0)
        ci = self.read('test_ci04.csv', index_col=0)
        daily = self.read('test_daily04.csv')
        summary = json.loads((RESEARCH / 'test_summary04.json').read_text())
        self.assertEqual(daily.feeds.sum(), summary['feeds'])
        for ref in ['Random12', 'Category12', 'RandomLength', 'RandomSameSize', 'Blend12']:
            self.assertAlmostEqual(ci.loc['Prob03 - ' + ref, 'difference'],
                                   econ.loc['Prob03', 'rub_1000'] - econ.loc[ref, 'rub_1000'], places=6)
        self.assertAlmostEqual(ci.loc['NDCG - MLP', 'difference'],
                               comp.loc['Blend02', 'test_ndcg'] - comp.loc['plain512', 'test_ndcg'], places=10)
        self.assertAlmostEqual(econ.loc['Blend12', 'hits'], comp.loc['Blend02', 'test_hits12'], places=8)
        self.assertTrue((ci.low <= ci.difference).all() and (ci.difference <= ci.high).all())
        # Selected checkpoints and tree counts are the dev maxima of their logs.
        net = self.read('network.csv')
        for run in ['plain512', 'splineAtt512']:
            self.assertAlmostEqual(net[net.run == run].ndcg.max(), comp.loc[run, 'dev_ndcg'], places=10)
        grid = self.read('wide16_.csv')
        self.assertAlmostEqual(grid.ndcg.max(), comp.loc['wide16_7:180', 'dev_ndcg'], places=10)
        self.assertAlmostEqual(self.read('forest.csv').ndcg.iloc[-1], comp.loc['forest32:5120', 'dev_ndcg'], places=10)


class Replay(unittest.TestCase):
    def test_incomplete_archive_is_rejected_before_work(self):
        """A ZIP without val must fail fast, without extracting train.bin or leaving a replay folder."""
        import zipfile, importlib.util
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / 'research').mkdir()
            (tmp / 'private_work').mkdir()
            shutil.copy(RESEARCH / 'replay04.py', tmp / 'research')
            archive = tmp / 'partial.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                z.writestr('competition/train/item_embeddings/data.meta', '{}')
                for i in range(512):
                    z.writestr(f'competition/train/impressions/part-{i:05d}.parquet', b'')
            spec = importlib.util.spec_from_file_location('replay_copy', tmp / 'research' / 'replay04.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with self.assertRaises(ValueError):
                module.replay(archive)
            self.assertEqual(list((tmp / 'private_work').glob('replay_*')), [])


class Packaging(unittest.TestCase):
    @unittest.skipUnless(shutil.which('git'), 'git is not installed')
    def test_env_template_is_not_ignored(self):
        """Allow the empty template, exclude local data, credentials and trained models."""
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(ROOT / '.gitignore', tmp)
            subprocess.run(['git', 'init', '-q', tmp], check=True)
            def ignored(name):
                return subprocess.run(['git', 'check-ignore', '-q', '--no-index', name], cwd=tmp).returncode == 0
            self.assertFalse(ignored('.env.example'), '.env.example is ignored by .gitignore')
            self.assertTrue(ignored('.env'), '.env must stay ignored')
            self.assertTrue(ignored('private_work/competition.zip'))
            self.assertTrue(ignored('private_work/gpu/plain512.pt'))
            self.assertTrue(ignored('private_work/windows/prefix03.cbm'))


class TestLocalExplanation(unittest.TestCase):
    def test_focal_candidate_keeps_competitors(self):
        from course04 import coalition_values

        class ContextRanker:
            def score(self, x, n):
                feeds = x.reshape(len(n), 3, 2)
                raw = feeds[:, :, 0] + feeds[:, :, 1]
                if self.context:
                    raw = raw - feeds[:, :, 0].mean(axis=1, keepdims=True)
                return raw.ravel(), None

        model = ContextRanker()
        feed = np.array([[1., 2.], [7., 10.], [4., 6.]])
        original = feed.copy()
        # The other two candidates always contribute 1 + 4 to the first column.
        for model.context, expected in [(True, [7., 9., 11., 13.]),
                                        (False, [10., 13., 14., 17.])]:
            values = coalition_values(model, feed, 1, [[0], [1]])
            np.testing.assert_allclose(values, expected)
            self.assertAlmostEqual(values[-1], model.score(feed, [3])[0][1])
            np.testing.assert_array_equal(feed, original)


if __name__ == '__main__':
    unittest.main()
