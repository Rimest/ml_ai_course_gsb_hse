"""Общие функции проекта: загрузка данных, официальная метрика, бутстрэп, экономика."""
import hashlib, os, struct, time, urllib.request, zlib
from pathlib import Path
import numpy as np

GH_RELEASE = "https://github.com/maks-sh/scikit-uplift-data/releases/download/x5-v1"
ODS_ZIP = "https://storage.yandexcloud.net/datasouls-ods/materials/9c6913e5/retailhero-uplift.zip"
# допустимые MD5 (как в scikit-uplift: у train и purchases две допустимые кодировки gzip)
MD5 = {
    "uplift_train.csv.gz": {"2720bbb659daa9e0989b2777b6a42d19", "1e8cc349ec573a25a3ae476938dc6c74"},
    "clients.csv.gz": {"b9cdeb2806b732771de03e819b3354c5"},
    "purchases.csv.gz": {"48d2de13428e24e8b61d66fef02957a8", "9930b62febb9b321b35d6dabc06d5bb1"},
}


def _md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(url, dest, retries=3):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while b := r.read(1 << 22):
                    f.write(b)
            tmp.rename(dest); return dest
        except Exception as e:                       # сеть может моргнуть
            print(f"попытка {k + 1}/{retries} не удалась: {e}"); time.sleep(3)
    raise RuntimeError(f"не удалось скачать {url}")


def ensure_github_file(name, data_dir):
    """Скачивает файл из релиза x5-v1 (если его нет) и проверяет хэш."""
    p = Path(data_dir) / name
    if not p.exists():
        print("скачиваю", name); download(f"{GH_RELEASE}/{name}", p)
    if _md5(p) not in MD5[name]:
        p.unlink(); raise ValueError(f"{name}: хэш не совпал, файл удалён, запустите ячейку ещё раз")
    return p


def extract_from_remote_zip(url, member, dest):
    """Достаёт один файл из большого zip по HTTP Range, не скачивая весь архив."""
    def get(a, b):
        r = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
        return urllib.request.urlopen(r, timeout=120).read()
    size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).headers["Content-Length"])
    tail = get(max(0, size - 70000), size - 1)
    i = tail.rfind(b"PK\x05\x06")
    _, _, _, _, n, cd_size, cd_off, _ = struct.unpack("<4s4H2LH", tail[i:i + 22])
    if cd_off == 0xFFFFFFFF:                         # zip64
        j = tail.rfind(b"PK\x06\x07"); eo = struct.unpack("<4sLQL", tail[j:j + 20])[2]
        z = get(eo, eo + 55); n, cd_size, cd_off = struct.unpack("<QQQ", z[32:56])
    cd = get(cd_off, cd_off + cd_size - 1); p = 0
    while p < len(cd):
        _, _, _, _, method, _, _, crc, csz, usz, fl, el, cl = struct.unpack("<4sHHHHHHLLLHHH", cd[p:p + 34])
        ho = struct.unpack("<L", cd[p + 42:p + 46])[0]; name = cd[p + 46:p + 46 + fl].decode("utf-8", "replace")
        if name.split("/")[-1] == member:
            lh = get(ho, ho + 29); f2, e2 = struct.unpack("<HH", lh[26:30])
            data = get(ho + 30 + f2 + e2, ho + 30 + f2 + e2 + csz - 1)
            raw = zlib.decompress(data, -15) if method == 8 else data
            Path(dest).parent.mkdir(parents=True, exist_ok=True); Path(dest).write_bytes(raw); return Path(dest)
        p += 46 + fl + el + cl
    raise FileNotFoundError(member)


def ensure_products(data_dir):
    p = Path(data_dir) / "products.csv"
    if not p.exists():
        print("достаю products.csv из архива ods.ai (скачивается только этот файл)")
        extract_from_remote_zip(ODS_ZIP, "products.csv", p)
    return p


def uplift_score(pred, t, y, rate=0.3):
    """Официальный Uplift Score соревнования (uplift_solution.py организаторов):
    топ-30% по прогнозу ОТДЕЛЬНО в группе воздействия и ОТДЕЛЬНО в контроле, разность долей покупок."""
    o = np.argsort(-pred)
    tn = int((t == 1).sum() * rate); cn = int((t == 0).sum() * rate)
    return y[o][t[o] == 1][:tn].mean() - y[o][t[o] == 0][:cn].mean()


def bootstrap_scores(scores, t, y, n_boot=200, seed=42):
    """Бутстрэп по клиентам. Возвращает {имя: массив uplift@30% по повторам} — одни и те же клиенты для всех
    моделей, поэтому разности считаются парно."""
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    return {k: np.array([uplift_score(s[i], t[i], y[i]) for i in idx]) for k, s in scores.items()}


def ci(a, lo=2.5, hi=97.5):
    return np.percentile(a, lo), np.percentile(a, hi)


def profit_per_client(uplift, margin_share, check, sms_cost):
    """Прибыль на одного клиента сегмента, руб = uplift × (чек × маржа) − цена SMS."""
    return uplift * check * margin_share - sms_cost
