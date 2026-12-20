"""Synthetic data in the documented competition schema. Numbers carry no meaning."""
import numpy as np
import pyarrow as pa

BASIC = ['f1', 'f2', 'f3', 'f4', 'f5']
DAY0 = 1788652800  # 2026-09-06 00:00 UTC


def table(rng, feeds, bank_rows, days, train=True, labels=True, nmin=5, nmax=60, hmax=60,
          missing=0.05, user_pool=400, start_feed=0):
    rows = []
    for j in range(feeds):
        m = int(rng.integers(nmin, nmax + 1))
        h = int(rng.integers(0, hmax + 1))
        day = int(rng.choice(days))
        # Noon Moscow time on the requested day.
        ts = DAY0 + (day - 6) * 86400 + 9 * 3600 + int(rng.integers(0, 3600))
        idx = rng.integers(0, bank_rows, m)
        idx[rng.random(m) < missing] = -1
        hidx = rng.integers(0, bank_rows, h)
        hidx[rng.random(h) < missing] = -1
        y = (rng.random(m) < .08).astype('int8')
        y[rng.integers(m)] = 1
        r = dict(feed_id=start_feed + j, timestamp=ts,
                 user_id=int(rng.integers(0, user_pool)),
                 item_id=rng.permutation(10**6)[:m].astype('int32').tolist(),
                 category_id=rng.integers(0, 54, m).astype('int8').tolist(),
                 item_id__embedding_idx=idx.astype('int32').tolist(),
                 user_embedding=rng.integers(-128, 128, 128).astype('int8').tolist(),
                 history__item_id=rng.integers(1, 10**6, h).astype('int32').tolist(),
                 history__item_id__embedding_idx=hidx.astype('int32').tolist(),
                 history__category_id=rng.integers(0, 54, h).astype('int8').tolist(),
                 history__event_type=rng.integers(0, 11, h).astype('int8').tolist(),
                 history__event_source=rng.integers(0, 31, h).astype('int8').tolist())
        for k in BASIC:
            r[k] = rng.random(m).astype('float32').round(3).tolist()
        if labels:
            r['target'] = y.tolist()
        if train:
            r['pos'] = np.sort(rng.choice(400, m, replace=False)).astype('int16').tolist()
        rows.append(r)
    li = lambda t: pa.list_(t)
    schema = [('feed_id', pa.int32()), ('timestamp', pa.int32()), ('user_id', pa.int32()),
              ('item_id', li(pa.int32())), ('category_id', li(pa.int8())),
              ('item_id__embedding_idx', li(pa.int32())), ('user_embedding', li(pa.int8())),
              ('history__item_id', li(pa.int32())), ('history__item_id__embedding_idx', li(pa.int32())),
              ('history__category_id', li(pa.int8())), ('history__event_type', li(pa.int8())),
              ('history__event_source', li(pa.int8()))] + [(k, li(pa.float32())) for k in BASIC]
    if labels:
        schema.append(('target', li(pa.int8())))
    if train:
        schema.append(('pos', li(pa.int16())))
    return pa.Table.from_pylist(rows, schema=pa.schema(schema))


def bank(rng, rows, zero=0.01):
    b = rng.integers(-128, 128, (rows, 128)).astype('int8')
    b[rng.random(rows) < zero] = 0
    return b
