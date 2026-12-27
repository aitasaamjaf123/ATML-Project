"""ATML 8–12. Run one of A or B per session. No data downloads."""

import base64, zlib, argparse
from pathlib import Path
import hashlib, json, time, zipfile, tempfile, gc, shutil, os
from collections import Counter
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, t as student_t
from threadpoolctl import threadpool_limits

COUNTS = {"train": 160000, "development": 57600, "transfer": 38400, "test": 253248}
SPLITS = ("development", "train", "transfer")
REG_SHA = "990f566fd98bc8cc93dff69f209348b0820e4c9bc73172dfd56041d414381e9c"
P1_SHA = "aad857a08fe615aa1bb4a53e3f09444c4c632358a07c86ab9a018f38a77a66ec"
P2_SHA = "18966e44949da602f0b136fe5b7054f683928f259b68d813c7417bb90e95748f"
P4_SHA = "a4c7641e925a9205c5bd79e9a6d2da9542c09d14f377b9c56fe11d19337fa3e5"
BASE_SHA = "25c881413c701dad0cb60fbe87f902139f8eb6f75b396e1b3e9c7477d458b85d"
FILES = ("primary_features.parquet", "extended_features.parquet", "metadata.parquet")
FIELDS = [
    "key",
    "question_id",
    "family_id",
    "split",
    "seed",
    "attempt",
    "correct",
    "canonical",
    "confidence",
    "invalid",
    "score",
]


def ck(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(8 * 1024 * 1024):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
    )
    os.replace(tmp, p)


def inputs(report, locked):
    p = Path(report)
    ck(
        digest(p) == P4_SHA,
        "Phase 4 report differs from the original reviewed production run. Use the unmodified original report.",
    )
    r = load(p)
    base = p.parent
    ck(
        r["status"] == "COMPLETE" and r["counts"] == COUNTS and r["trajectories"] == 509248,
        "Phase 4 production incomplete",
    )
    ck(
        r["primary_features"] == 119 and r["total_features"] == 3357 and r["representations"] == 181,
        "Feature count mismatch",
    )
    cfg = r["config"]
    ck(
        cfg["phase1_report_sha256"] == P1_SHA and cfg["phase2_report_sha256"] == P2_SHA,
        "Phase 1/2 provenance mismatch",
    )
    ck(cfg["bases_sha256"] == BASE_SHA, "Phase 2 basis provenance mismatch")
    ck(r["provenance"]["bases_sha256"] == BASE_SHA, "Phase 4 basis provenance mismatch")
    ck(
        r["missing_summary"]["columns_with_missing"] == 0
        and r["missing_summary"]["all_missing_columns"] == 0,
        "Unexpected missing feature summary",
    )
    rp = base / "feature_registry.json"
    ck(digest(rp) == cfg["registry_sha256"] == REG_SHA, "Registry mismatch")
    reg = load(rp)
    cols = reg["feature_columns"]
    primary = reg["primary_columns"]
    ext = [x for x in cols if x not in set(primary)]
    ck(len(cols) == len(set(cols)) == 3357 and len(primary) == 119, "Invalid registry")
    entries = r["shards"]
    ck(len(entries) == len({e["path"] for e in entries}) == 107, "Invalid shard count")
    totals = Counter()
    by = {s: [] for s in COUNTS}
    for e in entries:
        e["path"] = e["path"].replace(chr(92), "/")
        s = e["path"].split("/")[0]
        if (s == "test") != locked:
            totals[s] += e["rows"]
            continue
        d = base / e["path"]
        mp = d / "manifest.json"
        ck(mp.is_file() and digest(mp) == e["manifest_sha256"], f"Manifest hash: {d}")
        m = load(mp)
        s = e["path"].split("/")[0]
        ck(
            s in COUNTS and m["complete"] and m["config"] == cfg and m["rows"] == e["rows"],
            f"Shard manifest: {d}",
        )
        ck(all((d / f).is_file() for f in FILES), f"Missing output: {d}")
        totals[s] += m["rows"]
        by[s].append((e, d, m))
    ck(dict(totals) == COUNTS, "Input count mismatch")
    print("Verified requested Phase 4 manifests.", flush=True)
    return p, r, reg, by, ext


def adjust(p, method):
    p = np.asarray(p, float)
    result = np.full(p.shape, np.nan)
    i = np.flatnonzero(np.isfinite(p))
    if not len(i):
        return result
    ix = i[np.argsort(p[i])]
    a = p[ix]
    m = len(p)
    k = np.arange(1, len(ix) + 1)
    if method == "holm":
        z = np.maximum.accumulate(a * (m - k + 1))
    else:
        z = a * m / k
        if method == "by":
            z *= np.sum(1 / np.arange(1, m + 1))
        z = np.minimum.accumulate(z[::-1])[::-1]
    result[ix] = np.minimum(z, 1)
    return result


def read_split(entries, split, reg, ext, work, pilot):

    cols = reg["feature_columns"]
    primary = reg["primary_columns"]
    loc = {c: i for i, c in enumerate(cols)}
    n = 32 if split == "train" else 64
    chosen = [z for z in entries if not pilot or z[0]["path"].endswith("shard_000")]
    sizes = [
        min(e["rows"], (64 if split == "train" else 12) * n) if pilot else e["rows"] for e, d, m in chosen
    ]
    total = sum(sizes)
    ck(total > 0, "No rows")
    path = work / f"{split}_temp.npy"
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(cols), total))
    df = []
    start = 0
    for (e, d, m), size in zip(chosen, sizes):
        for f in FILES:
            ck(digest(d / f) == m["sha256"][f], f"Checksum mismatch: {d/f}")
        meta = pq.ParquetFile(d / FILES[2]).read(columns=FIELDS).slice(0, size).to_pandas()
        ck(len(meta) == size and (meta.split == split).all(), "Metadata row count/split")
        ck(
            not meta[["key", "question_id", "seed", "attempt", "correct", "invalid"]].isna().any().any(),
            "Missing identity/label",
        )
        expected = [
            f"{s}/{r}/{q}/{a}"
            for s, r, q, a in zip(meta.split, meta.seed, meta.question_id, meta.attempt)
        ]
        ck(meta.key.tolist() == expected, "Metadata key format")
        for f, names in [(FILES[0], primary), (FILES[1], ext)]:
            pf = pq.ParquetFile(d / f)
            ck(
                pf.metadata.num_rows == e["rows"] and pf.schema_arrow.names == ["key"] + names,
                "Feature schema",
            )
            # Read one shard at a time, not a 509k x 3357 in-memory matrix.
            tab = pf.read().slice(0, size)
            ck(tab["key"].to_pylist() == expected, "Feature/metadata key disagreement")
            for c in names:
                v = tab[c].to_numpy(zero_copy_only=False)
                ck(
                    v.dtype == np.float32 and np.isfinite(v).all(),
                    f"Invalid or missing feature {c}: inconsistent with reviewed Phase 4 output",
                )
                mm[loc[c], start : start + size] = v
            del tab
        df.append(meta)
        start += size
    mm.flush()
    data = pd.concat(df, ignore_index=True)
    ck(data.key.is_unique and start == total, "Duplicate row key")
    if not pilot:
        ck(total == COUNTS[split], "Split count mismatch")
    return mm, data, path


FROZEN_SHA = "9b3573dcc249f8f82425c66123f2012b89a2beb3dad57c9457a98f7e79857bc3"
FROZEN_DATA = (
    "eNqlfVty3ciS5H+vou1+t8yUgQCq1NuYBchYfFTRWiI1FFV977T13oeiJJJAxsPd8Vml8DyJQ/fjGUik43/+7d///R+f76+u//Gf"
    "//6PLw/3V98uH2/v7/7xH9///9f7bw+Xz/9ydf339af7L5+v7x5//NPni9u7j398u/rz+vHp3xd7/p8P13/efn18+NfHr39d2Lp9"
    "B3748P5m3babqw+//3H5++Xlh+Xq5mb7cGPvPyz++x/vf7f313754Y/L35bxm13dXK3bex9XPnz5fVx/uPzxaV/+uvh67R8frr/c"
    "Pzy+Gf3CL3/b/KnO1osP9n69XP+4+u3D9YeL7cquLj6sbpfvP1wNv1l+++2PD5frdnM9xtX4sCy/3Vws1+vPy7z98+7r03D/8/Qf"
    "T//5f95//Ph4/3jx6ePV09Vc3D1/A+M/Xv/x7vrx+z99+XRxef38jez/+ekbuLj986/Hu+uvXw//9P1LvLx9/NfHJ9TD/Zd/Pf3z"
    "u7f/fvHpaSo/h9z9w+X95y8Xl9GQTwM+zfTr5/v7x79+/vMe+e3h74vHbw/Xx394urTH64+fLx4fbv+ZzedHzfXNzfUTK/6+/vhw"
    "cfdf09V+L7m4u/16/2uI3cc/jXz9cH01f1BYVX7US1X6aZ/v/37+i9Sf9lJVftpL1e7TXr+eUbFk1CwZE0t24wY0efvPb1ny9v8n"
    "JBkNSUZGkpGSZC7Jv8oRcmT/8T1JBkSSkZFk93EASwbEktGzxCqWWM0Sy39LrCaJJSSxlCTWkMQyklhPEutJYg1JDCKJQSSxniQG"
    "kcQgklhPkqUiyVKTZMlJstQkWRKSLClJloYkS0aSpSfJ0pNkaUiyQCRZIJIsPUkWiCQLRJKlJ4lXJPGaJJ6TxJtViScs8ZQl3rDE"
    "M5Z4zxLvWeINSxxiiUMs8Z4lDrHEIZZ4z5K1Yslas2TNWbI2LFkTlqwpS9aGJWvGkrVnydqzZG1YskIsWSGWrD1LVoglK8SStWfJ"
    "VrFkq1myFWvXraHJltBkS2myNTTZMppsPU22niZbQ5MNoskG0WTrabJBNNkgmmwtTZ767O9z+S/7/ePNp4vHgjNTZUGgqTZj01RY"
    "LGam2ohmU1HMuamsIuA8ZsTG4JpLaib16R8zqQf/rD2Dcwg+pYbbU31P9ByCzwqXwH9ffyfp039AMnitxqTwWp9YcFiLKeK1vlHF"
    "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"
    "B4DaGyztOYb6EgQbNM0GTbBB02zQNBs03gZNsUHTbBDeaaAPL1S4ZsHJbTbQJxfKT4JMkN5wUM4t9FDMTeyUB9opDzTZA+2UB9op"
    "DzTFA6mNB+SoQgcBzJDce8COKWTFrUjJ7QfoiEL+5cDuqOxAMOcT0suh7plqmxDg6YQORSlQ24dgDyZ8ur77Oj7e3P7z6Vqal6zN"
    "pYXa5uJMZ3NlobC5OPLAuSoW1VxX+V0wauRy0ZWX3pYB0j91BkD/wr19FRhiVs2Scgb0+igwxMQITQCvP4rLQW20bw6Ni6sVY4zo"
    "dNK94CiuRfXSvNQo+0Zg3cAvMqpADBs4DTGvLWpwoeHEGE5OzDuKGlz1RULv85xLWzkh7++cK1ur6d7XOVdV8kHfzxmMmsuGeB9n"
    "Bmj+0Oj7N4NpgzLh3rdZYNCJodrg3qtZYPqJwVZDvD8zBpRWA7wus5l+pxPMapj3Yiajd5ohrYZ8/2UFYtjAaYi3GvL9ljGI0xPv"
    "NeR7LL+DDG9rjGlrDG5rjGlrDGprDGxrjGprDGtrjG1rjG1rjGprTGhrTGhrjG1rTGhrTGhrjG1rjGtrDGlrmg9ABAK9xDUGdEJB"
    "zMbovsbwvsaUvsaUvsbovsbEvsbEvsbAvqaZJCco1mxMaWwMb2yMaWwMbmyMaWwMamwMbGyMamwMa2yMbWyMbWyMamxMaGxMaGyM"
    "bWxMaGxMaGyMbWyMa2wMaWyaD0AEQpgN2tkY0dkY3dkY3tmY0tmY0tkY3dmY2NmY2NmY0tmY2NmY2NmY0tkseGezMJ3NAnc2C9PZ"
    "LFBns4CdzUJ1NgvW2SxsZ7Ownc1CdTaL0NksQmezsJ3NInQ2i9DZLGxns3CdzcJu2CzMhs3C9jUL3NcsRF+z0H3Ngvc1i9LXLEpf"
    "s9B9zSL2NYvY1yxKX7OIfc0i9jWL0tcseF+zMH3NAvc1C9PXLFBfs4B9zUL1NQvW1yxsX7Owfc1C9TWL0NcsQl+zsH3NIvQ1i9DX"
    "LGxfs3B9zcJu2CzMhs3CdjUL3NUsRFez0F3Ngnc1i9LVLEpXs9BdzSJ2NYvY1SxKV7OIXc0idjWL0tU43tU409V41dXkhY2MHGpq"
    "HGxqnGpqHGtqnG1qnG1qnGpqXGhqXGhqnG1qXGhqXGhqnG1qnGtqnG1qnNqtcbarcbircaKrcbqrcbyrcaWrcaWrcbqrcbGrcbGr"
    "caWrcbGrcbGrcaWrcbyrcaarcbircaarcaircbCrcaqrcayrcbarcbarcaqrcaGrcaGrcbarcaGrcaGrcbarca6rcbarcWqzxtm2"
    "xuG2xom2xum2xvG2xpW2xpW2xum2xsW2xsW2xpW2xsW2xsW2xpW2ZsXbmpVpa1Z4s2Zl+poV6mtWsK9Zqb5mxfqale1rVravWam+"
    "ZhX6mlXoa1a2r1mFvmYV+pqV7WtWrq9Z2b5mZTZrVratWeG2ZiXampVua1a8rVmVtmZV2pqVbmtWsa1ZxbZmVdqaVWxrVrGtWZW2"
    "ZsXbmpVpa1a4rVmZtmaF2poVbGtWqq1ZsbZmZdualW1rVqqtWYW2ZhXampVta1ahrVmFtmZl25qVa2tWtq1Zmc2ale1qVrirWYmu"
    "ZqW7mhXvalalq1mVrmalu5pV7GpWsatZla5mFbuaVexqVqWr2fCuZmO6mg3drNmYpmaDmpoNbGo2qqnZsKZmY5uajW1qNqqp2YSm"
    "ZhOamo1tajahqdmEpmZjm5qNa2o2tqnZqM2aje1qtrKracbuxYJ7zYa3NZvS1mxKW7PRbc0mtjWb2NZsSluziW3NJrY1m9LWbHhb"
    "szFtzQa3NRvT1mxQW7OBbc1GtTUb1tZsbFuzsW3NRrU1m9DWbEJbs7FtzSa0NZvQ1mxsW7Nxbc3GtjUbtVuzsX3NVvY1zdi9WBiz"
    "gRubTWlsNqWx2ejGZhMbm01sbDalsdnExmYTG5uNbWy+3H+9fby9v/v49e+rt6u/77BCYDWsEFoNzARXowrh1cBQgDUkFmKDieTV"
    "QFoqg/iULSBeYU1PcRAvTl6k/NXD7c2jwPmfOIH0P5FJy9+gqpCaBhot0BoIx/tfIIb4vzAy848D0Ow5DiDRRyf/cQB1/iL9eeIr"
    "lKd/4pVfd4rgJLXL5VX+GYwSukVWg6N5Uy618kuShXpCoqo4T8jyhCBhKf5IshWWXwkQEWYCbfWZ4BCZJtB6GZaAGtVmqFKHGQhn"
    "ejdCT6FuBI1JBP27EeRLkMUAL8wypCSHeHGGT1cSBLJAy0CsIqBFWorqI8jxMfLQdHyMMCS2hZ/RBb9ea4dglaFoQlND26TMCKhB"
    "mWEc92nWY+u34HM4mcBruAwpsAlbxwWXdsLfTlmb7mqnhHtKskJ79XIzjr+pdoByDdcBTHReByTXgh3A6E22Awzuyo644FUfAEpp"
    "ZrIxmD4hG0Mll9TnZGOcuJATKhHuwx2xok7QJV8OFZXC3Zc7wnipkPfnJtwptZy5T5cOItPsnGDO3LNLB+GvRROLKhNJIKo0aFEI"
    "cmDv6TU7p813x97bg/dRAaxArXNiPynzMwI/Ke2TopaaOnqlWIDZNo9dLRZY9tYHtWIsgEQvWKwauY/Ueid96YiMojNObKv0BSQy"
    "inI50j1DZRlZ4TUNifcPqcVkBVRURN9LPLGkhIYRmUcuK6sxzkrp3O1FdXEZjqHKSBcQdbsRe3FPA+XlIgmFv/2ILjaz75G/Dckv"
    "OCu0RLizPwenfwjO/QScFv9p2VPd5JsHcZlblBMM7ScnINRQTij4CagJ2d+TnCBAVzlj2u5whnDdVo7HmpYcr9CGbLhyvDh5kfPU"
    "DccZJ7CeePBvRim0R28wzhCO9/CNxQAjM1+7oVgMINFHJ792E7EYgJs/T3yF8izZJZpTBCepjd8kbM8jFd8RfnOQOJ3U4Ei66EI9"
    "IVFVnCdkeUKQZLslrL8SIN5wdWswFEa0XOQyLAFBXRe5FMtA9ENOxHqMHwJ5xIlYk72jh9CvQdYDeR9PW51lWFoS9K07comWgVhN"
    "ELfrmIWaMIZCKeXRv1PrtXYItEnX12wTXpGEJgZeBqIpkNynWc/ce8PXcNH3xdxzU9ZxGZIm0Sktn1MxeYdNXNMVYOVr5lss6eG/"
    "EMo1XcrDfyGS7MPop/9CGNyaUfu4OUxpac49/lePodJL6nbOPf5Xj8FfiHA3Tn38L0YrUtFuzdHP/8UwXizkbbqTz/81g0g0k2/Z"
    "nXz+rxnkzLWc0IymFlUnxK08cms2ArKiEOTA3tpjnv8jA1QArMQx9laf/PwfHq5Cfrww9XPaPqlqqbUTHwCU14sFnOn6lCVjgcfv"
    "CyoPAAoLxwrIPqlALh61yeC3ROAF5DtpmHPXc0pC0q1D/RFAaDFJYdnbiMITgNKCsoTyOjp5WxFfV4rjCFo6d4vx9COA59aX4Riq"
    "jHQBadI54T2CXiSl8LchuUcA1RVnhRaZx9+WPPEI4JmVZzOCdAFn1X9a953ib++ubv++vfr2nYxP69fH8fMhwqcJ/3l3+/jt6q3M"
    "0+JXy2ZQD9ePF7d33/84d9cPf/4rhvy4Knhex3J0ZkfcPLfiK/vxnYMX/7OY/Mp+orivDJvXsZz+ytK5pV+ZMSwziWWmsMw4lpnI"
    "Mm5uPy+HIJlJJDOFZMaRzESScXN7vpyF4dgicWxROLZwHFtEji08xxaGY4vEsUXh2MJxbBE5tvAcc4ZjLnHMFY45xzEXOeY8x5zh"
    "mEscc86QXq6FIpmLJHPBLVeGZavEslVh2cqxbBVZtgprspWh2SrRbFV+ylaOZavIslVg2cawbJNYtiks2ziWbSLLNv63bGNItkkk"
    "2xSSbRzJNpFk1dyeMP/7b//7/wFXAEFN"
)

import io, sqlite3, itertools, math, platform
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score
from contextlib import closing
import warnings

ARCH = {1: [32], 2: [128, 64], 3: [256, 128, 64], 4: [512, 256, 128, 64]}
LARGE = [1, 2, 3, 17, 21, 23, 22, 28, 29, 32, 33]
SIX = [1, 2, 3, 17, 21, 32]
KS = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64]
NS = [1, 2, 4, 8, 16, 24, 32, 64]


def log(*x):
    print(*x, flush=True)


def engine_id():
    # Ignore CRLF and the single trailing newline added by some notebook frontends.
    return sha(Path(__file__).read_text(encoding="utf8").rstrip().encode())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def js(o):
    return json.dumps(
        o, sort_keys=True, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)
    )


def pack(**kw):
    b = io.BytesIO()
    np.savez(b, **kw)
    return b.getvalue()


def unpack(b):
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        return dict(z)


def find(path, name, h, locked=False, root="/kaggle/input"):
    if path:
        return Path(path)
    files = [f for f in Path(root).rglob(name) if f.is_file() and digest(f) == h]
    def full(f):
        folders = ["test"] if locked else ["train", "development", "transfer"]
        if name == "phase_04_report.json" and not (f.parent / "feature_registry.json").is_file():
            return False
        return all((f.parent / sp / "seed_0" / "shard_000" / "metadata.parquet").is_file()
                   for sp in folders)
    candidates = [f for f in files if full(f)]
    ck(len(candidates)==1, f"Expected one production {name} with intact shards. "
       f"Set the explicit report path. Production candidates: {candidates}. Matching reports: {files}")
    log("Selected production report", candidates[0])
    return candidates[0]


def load_data(c, tmp):
    p, r, reg, by, ext = inputs(find(c.phase4, "phase_04_report.json", P4_SHA, c.locked), c.locked)
    raw = zlib.decompress(base64.b64decode(FROZEN_DATA))
    ck(sha(raw) == FROZEN_SHA, "Frozen direction digest")
    signs = json.loads(raw)["signs"]
    cols = reg["feature_columns"]
    ck(list(signs) == cols and set(signs.values()) == {-1, 1}, "Direction mismatch")
    if c.phase1:
        src = find(None if c.phase1 == "AUTO" else c.phase1, "production_report.json", P1_SHA, c.locked)
        ck(digest(src) == P1_SHA, "Wrong Phase 1")
        paths = {e["path"]: e for e in load(src)["shards"]}
    data = {}
    seen = set()
    for split in (["test"] if c.locked else ["train", "development", "transfer"]):
        log("Loading", split)
        mm, d, path = read_split(by[split], split, reg, ext, tmp, c.pilot)
        n = 32 if split == "train" else 64
        ck(len(d) % n == 0 and (d.attempt.values.reshape(-1, n) == np.arange(n)).all(), "Attempt order")
        for col in ["question_id", "seed", "family_id"]:
            z = d[col].fillna("").astype(str).values.reshape(-1, n)
            ck((z == z[:, :1]).all(), "Split pool " + col)
        q = d.question_id.astype(str).values[::n]
        seed = d.seed.values[::n]
        ck(not seen.intersection(q), "Question overlap")
        seen.update(q)
        count = 1 if split == "train" else 3
        ck(
            set(seed) == set(range(count)) and len(set(zip(q, seed))) == len(q) == len(set(q)) * count,
            "Seed coverage",
        )
        family = [
            str(f) if pd.notna(f) and str(f) else "Q" + v for f, v in zip(d.family_id.values[::n], q)
        ]
        if c.phase1:
            tok = []
            for e, _, m in by[split]:
                name = e["path"]
                if c.pilot and not name.endswith("shard_000"):
                    continue
                f = src.parent / name / "manifest.json"
                ck(
                    digest(f) == paths[name]["manifest_sha"] == m["source_manifest_sha256"],
                    "Source manifest",
                )
                a = f.parent / "metadata.parquet"
                ck(digest(a) == load(f)["hash"][a.name], "Source metadata")
                t = pq.ParquetFile(a).read(columns=["key", "generated_logp", "length"]).to_pandas()
                tok.append(t.iloc[: (64 if n == 32 else 12) * n] if c.pilot else t)
            t = pd.concat(tok, ignore_index=True)
            ck(t.key.tolist() == d.key.tolist(), "Phase 1 key alignment")
            length = t.length.to_numpy(int)
            ck(all(0 <= k <= len(z) for k, z in zip(length, t.generated_logp)), "Bad generation lengths")
            lp = np.array([sum(z[:k]) if k else -1e6 for k, z in zip(length, t.generated_logp)])
            extra = dict(
                length=length.reshape(-1, n),
                logsum=lp.reshape(-1, n),
                logmean=(lp / np.maximum(length, 1)).reshape(-1, n),
            )
        else:
            extra = {}
        ans = d.canonical.fillna("").astype(str).to_numpy()
        ans[d.invalid.to_numpy(bool)] = ""
        codes, labels = pd.factorize(ans, sort=True)
        y = d.correct.to_numpy(bool).reshape(-1, n)
        s = d.score.to_numpy(float).reshape(-1, n)
        cf = d.confidence.to_numpy(float).reshape(-1, n)
        ck(
            np.isfinite(cf).all() and ((s >= 0) & (s <= 1)).all() and np.array_equal(s == 1, y),
            "Invalid score",
        )
        data[split] = SimpleNamespace(
            x=mm,
            n=n,
            q=q,
            seed=seed,
            family=np.array(family),
            y=y,
            s=s,
            cf=cf,
            ans=codes.reshape(-1, n),
            labels=np.array(labels),
            valid=(ans != "").reshape(-1, n),
            **extra,
        )
    log("Loaded pools", {s: len(d.y) for s, d in data.items()})
    return data, reg, np.array(list(signs.values()), "f")


def features(r, train):
    cols = r["feature_columns"]
    prim = r["primary_columns"]

    def group(*names):
        return [i for i, k in enumerate(cols) if k.split("__")[0] in names]

    f = {j + 1: group("S" + str(j)) for j in range(7)}
    for j, name in enumerate(
        [
            "complement_k63",
            "random0_k63",
            "random1_k63",
            "random2_k63",
            "pca_k63",
            "complement_rankmatched_k63",
        ],
        8,
    ):
        f[j] = group(name)
    ck(all(len(g) == 17 for g in f.values()), "Core feature sets")
    for j, parts in enumerate(
        [[2, 3], [1, 2], [1, 3], [1, 2, 3], [2, 8], [2, 3, 4], [5, 6, 7], range(1, 8), range(2, 8)], 14
    ):
        f[j] = sum([f[k] for k in parts], [])
    f[23] = [i for k in range(1, 8) for i in f[k][:11]]
    f[24] = [i for k in range(1, 8) for i in f[k][:8]]
    f[25] = [i for k in range(1, 8) for i in f[k][8:]]
    f[26] = [i for i, c in enumerate(cols) if c.startswith("individual_")]
    f[27] = [i for i, c in enumerate(cols) if c.startswith(("position_", "lens"))]
    # Training-only reduction on a deterministic sample of complete pools.
    ids = np.random.default_rng(919).permutation(len(train.y))[:256]
    v = train.x[:, (ids[:, None] * 32 + np.arange(32)).ravel()].reshape(len(cols), -1, 32).copy()
    v -= v.mean(2, keepdims=True)
    v = v.reshape(len(cols), -1)
    norms = np.linalg.norm(v, axis=1)
    v /= np.maximum(norms[:, None], 1e-15)
    corr = v @ v.T
    keep = []
    for i in dict.fromkeys(f[21] + list(range(len(cols)))):
        if norms[i] > 0 and (not keep or np.abs(corr[i, keep]).max() < 0.95):
            keep.append(i)
    f[28] = keep
    f[29] = list(range(len(cols)))
    f[30] = [-1]
    f[31] = f[2] + [-1]
    f[32] = f[21] + [-1]
    f[33] = f[29] + [-1]
    ck(
        all(f.values()) and [len(f[i]) for i in [21, 23, 24, 25, 26, 33]] == [119, 77, 56, 63, 72, 3358],
        "Feature count",
    )
    return f


def spec(f, l, a=0, seed=0, norm="raw", lam=50):
    return f"F{f:02d}_L{l}_A{a}_{norm}_{lam:02d}_s{seed}"


def parse(k):
    f, l, a, n, w, s = k.split("_")
    return int(f[1:]), int(l[1:]), int(a[1:]), n, int(w) / 100, int(s[1:])


def grid(mode, worker):
    w = "AB".index(worker)
    if mode == "PILOT":
        return [
            spec(
                [1, 2, 21, 29, 32, 33, 23][(i + w) % 7],
                i + 1,
                [1, 2, 2, 3, 4, 2, 1][i],
                w,
                "z" if i == 6 else "raw",
            )
            for i in range(7)
        ] + [spec(1 + w, l) for l in [8, 9, 10]]
    groups = []
    for f in range(1, 34):
        for a in range(1, 5 if mode in ("EXHAUSTIVE", "COMBINED") or f in LARGE else 3):
            for l in range(1, 8):
                groups.append((f, l, a, "raw", 50))
    if mode in ("NORMAL", "COMBINED"):
        groups.extend((f, 3, 2, "raw", v) for f in SIX for v in [10, 25, 75, 90])
        groups.extend((f, l, 2, n, 50) for f in SIX for l in [1, 2, 3] for n in ["z", "rank", "combo"])
    jobs = [spec(f, l, a, s, n, v) for f, l, a, n, v in groups[w::2] for s in range(3)]
    jobs.extend([spec(f, l) for f in range(1, 34) for l in [8, 9, 10]][w::2])
    return sorted(jobs, key=lambda k: (parse(k)[0], parse(k)[3], k))


def finalists(metrics):
    d = {}
    for k, m in metrics.items():
        f, l, a, n, w, s = parse(k)
        if a and s < 3:
            d.setdefault(k[:-1], []).append(m["dev_top1"])
    return [b + str(i) for b in sorted(d, key=lambda b: (-np.mean(d[b]), b))[:6] for i in [3, 4]]


# SQLite stores only JSON and numeric NumPy archives. No pickle or executable checkpoints.
class Store:
    def __init__(self, c):
        self.path = c.root / (c.tag + "_v2.sqlite")
        if c.resume and self.path.exists():
            log(
                "Resuming existing working database. The attached source is only used when no local copy exists."
            )
        meta = js(dict(code=engine_id(), worker=c.worker, mode=c.mode, p1=bool(c.phase1), p4=P4_SHA))
        if not self.path.exists() and c.resume:
            src = Path(c.resume)
            if str(src) == "AUTO":
                candidates = list(Path("/kaggle/input").rglob(self.path.name))
                ck(len(candidates) == 1, "Set RESUME to one previous database path")
                src = candidates[0]
            with closing(sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                ck(
                    db.execute("SELECT value FROM config").fetchone() == (meta,),
                    "Resume source configuration differs",
                )
            part = self.path.with_suffix(".copy")
            shutil.copyfile(src, part)
            os.replace(part, self.path)
        self.db = sqlite3.connect(self.path)
        self.db.execute("pragma synchronous=FULL")
        self.db.execute("create table if not exists config(value text)")
        self.db.execute(
            "create table if not exists records(id text primary key,info text,blob blob,h text)"
        )
        if not self.db.execute("select count(*) from config").fetchone()[0]:
            self.db.execute("insert into config values(?)", (meta,))
            self.db.commit()
        ck(
            self.db.execute("select value from config").fetchone() == (meta,),
            "Checkpoint configuration mismatch",
        )
        ck(self.db.execute("pragma quick_check").fetchone() == ("ok",), "Checkpoint damaged")
        self.done = {k: json.loads(v) for k, v in self.db.execute("select id,info from records")}
        log("Checkpoint", self.path, len(self.done), "completed units")

    def put(self, k, meta, b=b""):
        with self.db:
            self.db.execute("insert or replace into records values(?,?,?,?)", (k, js(meta), b, sha(b)))
        self.done[k] = meta

    def get(self, k):
        b, h = self.db.execute("select blob,h from records where id=?", (k,)).fetchone()
        ck(sha(b) == h, "Corrupt record " + k)
        return b

    def close(self):
        self.db.close()


def design(d, ids, norm, n=None, order=None, stats=None):
    n = n or d.n
    ix = (np.arange(len(d.y))[:, None] * d.n + (np.arange(n) if order is None else order)).ravel()
    x = np.empty((len(ix), len(ids)), np.float32)
    for j in range(0, len(ids), 128):
        sub = ids[j : j + 128]
        x[:, j : j + len(sub)] = d.x[np.ix_(sub, ix)].T
    if -1 in ids:
        x[:, ids.index(-1)] = d.cf.ravel()[ix]
    if norm != "raw":
        v = x.reshape(-1, n, len(ids))
        if norm in ("z", "combo"):
            z = ((v - v.mean(1, keepdims=True)) / np.maximum(v.std(1, keepdims=True), 1e-7)).reshape(
                x.shape
            )
        if norm in ("rank", "combo"):
            r = (
                ((rankdata(v, axis=1) - 1) / max(1, n - 1) - 0.5).astype("f").reshape(x.shape)
                if n > 1
                else np.zeros_like(x)
            )
        x = z if norm == "z" else r if norm == "rank" else np.hstack([x, z, r])
    if stats is None:
        mu = x.mean(0, dtype="d").astype("f")
        # Accumulate columnwise to avoid a second allocation of the full matrix.
        sd = np.concatenate(
            [x[:, i : i + 128].std(0, dtype="d") for i in range(0, x.shape[1], 128)]
        ).astype("f")
        sd[sd < 1e-8] = 1
        stats = (mu, sd)
    x -= stats[0]
    x /= stats[1]
    ck(np.isfinite(x).all(), "Nonfinite design")
    return x, stats


def network(dim, a, l):
    layers = []
    for h in ARCH[a]:
        layers.extend([nn.Linear(dim, h), nn.ReLU(), nn.Dropout(0.1)])
        dim = h
    return nn.Sequential(*layers, nn.Linear(dim, 2 if l == 3 else 1))


def objective(out, y, s, l, lam):
    z = out[:, 0].reshape_as(y)
    loss = 0.0
    if l in [1, 3, 6]:
        loss = F.binary_cross_entropy_with_logits(z, y) * (lam if l == 3 else 1.0)
    if l in [2, 3, 7]:
        v = out[:, -1].reshape_as(y)
        loss = loss + F.mse_loss(v.sigmoid(), s) * (1 - lam if l == 3 else 1.0)
    if l in [4, 5, 6, 7]:
        target = y if l in [4, 6] else s
        weight = (target[:, :, None] - target[:, None, :]).clamp_min(0)
        den = weight.sum((1, 2))
        good = den > 0
        # Every comparable pair, normalized separately within each pool.
        per = (F.softplus(z[:, None, :] - z[:, :, None]) * weight).sum((1, 2)) / den.clamp_min(1e-12)
        loss = loss + (per * good).sum() / good.sum().clamp_min(1)
    return loss


def top(q, y):
    return float(y[np.arange(len(y)), np.argmax(q, axis=1)].mean())


@torch.no_grad()
def infer(net, x):
    net.eval()
    return torch.cat([net(z) for z in x.split(8192)]).sigmoid().cpu().numpy()


def scores(out, l):
    return out.mean(1) if l == 3 else out[:, 0]


def fit(c, k, tr, dv, xt, xd):
    f, l, a, n, lam, seed = parse(k)
    start = time.monotonic()
    info = {"key": k, "feature": f, "loss": l, "arch": a, "norm": n, "lambda": lam, "seed": seed}
    if a == 0 and xt.shape[1] >= 512 and l in [9, 10]:
        # Accumulate normal equations in float64 in row blocks to bound RAM on wide designs.
        # Solve in the identifiable subspace (minimum norm for OLS).
        target = tr.s.ravel()
        mu = xt.mean(0, dtype="d")
        ym = target.mean()
        gram = np.zeros((len(mu), len(mu)))
        rhs = np.zeros(len(mu))
        for row in range(0, len(xt), 4096):
            x = xt[row : row + 4096] - mu
            gram += x.T @ x
            rhs += x.T @ (target[row : row + 4096] - ym)
        if l == 10:
            gram.flat[:: len(mu) + 1] += 1.0
            coef = np.linalg.solve(gram, rhs)
        else:
            coef = np.linalg.lstsq(gram, rhs, rcond=1e-10)[0]
        state = dict(coef=coef.astype("f"), bias=np.array([ym - mu @ coef], dtype="f"))
        info.update(epochs=1, history=[], warnings=[], params=xt.shape[1] + 1)
    elif a == 0:
        model = {
            8: LogisticRegression(max_iter=500, random_state=123),
            9: LinearRegression(),
            10: Ridge(alpha=1.0),
        }[l]
        target = tr.y if l == 8 else tr.s
        with warnings.catch_warnings(record=True) as warn:
            model.fit(xt, target.ravel())
        state = dict(
            coef=model.coef_.reshape(-1).astype("f"),
            bias=np.array(model.intercept_, dtype="f").reshape(1),
        )
        info.update(epochs=1, history=[], warnings=[str(v.message) for v in warn], params=xt.shape[1] + 1)
    else:
        torch.manual_seed(3101 + seed)
        net = network(xt.shape[1], a, l).to(c.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
        y = torch.tensor(tr.y, dtype=torch.float32, device=c.device)
        s = torch.tensor(tr.s, dtype=torch.float32, device=c.device)
        best = -1
        last = 0
        history = []
        for epoch in range(1, 3 if c.pilot else 51):
            net.train()
            total = torch.zeros((), device=c.device)
            for batches in torch.randperm(len(y), device=c.device).split(64):
                ix = (batches[:, None] * 32 + torch.arange(32, device=c.device)).flatten()
                opt.zero_grad(set_to_none=True)
                loss = objective(net(xt[ix]), y[batches], s[batches], l, lam)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
                opt.step()
                total += loss.detach() * len(batches)
            val = scores(infer(net, xd), l).reshape(-1, 32)
            acc = top(val, dv.y[:, :32])
            history.append([epoch, float(total) / len(y), acc])
            ck(np.isfinite(history[-1]).all() and np.isfinite(val).all(), "Nonfinite training " + k)
            if acc > best:
                state = {name: t.detach().cpu().numpy().copy() for name, t in net.state_dict().items()}
                last = epoch
                best = acc
            if epoch - last >= 6:
                break
        info.update(
            epochs=epoch,
            best_epoch=last,
            history=history,
            params=sum(p.numel() for p in net.parameters()),
        )
    info["fit_seconds"] = time.monotonic() - start
    return state, info


def predict(k, state, x, device):
    f, l, a, n, lam, seed = parse(k)
    if not a:
        raw = x @ state["coef"] + state["bias"]
        return (expit(raw) if l == 8 else raw)[:, None]
    net = network(x.shape[1], a, l)
    net.load_state_dict({name: torch.from_numpy(t) for name, t in state.items() if name[0].isdigit()})
    net.to(device)
    return infer(net, x if torch.is_tensor(x) else torch.from_numpy(x).to(device))


def rcorr(x, y, mask=None):
    if mask is None:
        mask = np.ones_like(x, bool)

    def center(z):
        r = rankdata(np.where(mask, z, np.inf), axis=1)
        return np.where(mask, r - (mask.sum(1, keepdims=True) + 1) / 2, 0)

    u, v = center(x), center(y)
    den = np.sqrt((u * u).sum(1) * (v * v).sum(1))
    return np.divide((u * v).sum(1), den, out=np.full(len(x), np.nan), where=den > 0)


def avg(d, z):
    _, ix = np.unique(d.q, return_inverse=True)
    ok = np.isfinite(z)
    a = np.bincount(ix[ok], weights=z[ok])
    b = np.bincount(ix[ok])
    return float((a[b > 0] / b[b > 0]).mean()) if ok.any() else None


def diagnostic(d, q, prefix, kind):
    n = q.shape[1]
    y = d.y[:, :n]
    s = d.s[:, :n]
    ck(np.isfinite(q).all(), "Nonfinite predictions")
    ranks = rankdata(q, axis=1)
    pos = y.sum(1)
    den = pos * (n - pos)
    auc = np.divide(
        (ranks * y).sum(1) - pos * (pos + 1) / 2, den, out=np.full(len(q), np.nan), where=den > 0
    )
    rho = rcorr(q, s)
    wr = rcorr(q, s, ~y)
    order = np.argsort(-q, kind="stable", axis=1)
    yp = np.take_along_axis(y, order, axis=1)
    disc = 1 / np.log2(np.arange(4) + 2)
    ideal = np.sort(s, axis=1)[:, ::-1][:, :4] @ disc
    ndcg = np.take_along_axis(s, order[:, :4], axis=1) @ disc
    out = dict(
        top1=yp[:, 0].mean(),
        within_auc=avg(d, auc),
        rho=avg(d, rho),
        wrong_rho=avg(d, wr),
        mixed_rho=avg(d, np.where(den > 0, rho, np.nan)),
        all_wrong_rho=avg(d, np.where(pos == 0, rho, np.nan)),
        precision4=yp[:, :4].mean(),
        survival4=yp[:, :4].any(1).mean(),
        first_correct=avg(d, np.where(pos > 0, 1 + yp.argmax(1), np.nan)),
        ndcg4=avg(d, np.divide(ndcg, ideal, out=np.full(len(q), np.nan), where=ideal > 0)),
        quartile_gap=yp[:, : n // 4].mean() - yp[:, -n // 4 :].mean(),
    )
    if kind in [1, 6, 8]:
        out["brier"] = np.mean((q - y) ** 2)
        bins = np.clip((q * 10).astype(int), 0, 9)
        out["ece"] = sum(abs((q - y)[bins == i].sum()) for i in range(10)) / q.size
    if kind in [2, 7, 9, 10]:
        out["score_mse"] = np.mean((q - s) ** 2)
    return {prefix + "_" + key: v for key, v in out.items()}


# Voting is answer-level. Scores, candidate order and generated strings are the only decision inputs.
def take(v, i):
    return np.take_along_axis(v, i, axis=1)


def pool(d, n, order=None):
    if order is None:
        order = np.broadcast_to(np.arange(n), (len(d.q), n))
    a = take(d.ans, order)
    valid = take(d.valid, order)
    # Dense within-pool answer IDs assigned by first occurrence, for deterministic ties.
    ix = np.argsort(a, axis=1, kind="stable")
    b = take(a, ix)
    start = np.column_stack([np.ones(len(a), bool), b[:, 1:] != b[:, :-1]])
    first = np.maximum.accumulate(np.where(start, np.arange(n), 0), axis=1)
    local = take(take(ix, first), np.argsort(ix, axis=1))
    ids = local + np.arange(len(a))[:, None] * n
    y = take(d.y, order)
    ck(np.array_equal(take(y, local), y), "Inconsistent answer labels")
    return SimpleNamespace(
        n=n,
        order=order,
        y=y,
        ans=a,
        valid=valid,
        cf=take(d.cf, order),
        ids=ids,
        rows=np.arange(len(a)),
        positions=np.arange(n)[None, :],
        cost=take(d.length, order).sum(1) if hasattr(d, "length") else None,
    )


def bins(p, w):
    return np.bincount(
        p.ids.ravel(), weights=np.broadcast_to(w, p.ids.shape).ravel(), minlength=p.ids.size
    ).reshape(p.ids.shape)


def winner(p, weights, keep=None):
    if keep is None:
        return bins(p, weights).argmax(1)
    v = bins(p, weights * keep)
    eligible = keep & (take(v, p.ids % p.n) == v.max(1, keepdims=True))
    return eligible.argmax(1)


def rw(q):
    return (rankdata(q, axis=1) - 1) / (q.shape[1] - 1) if q.shape[1] > 1 else np.ones_like(q)


def standard(q):
    return (q - q.mean(1, keepdims=True)) / np.maximum(q.std(1, keepdims=True), 1e-8)


def unit(q):
    return (q - q.min(1, keepdims=True)) / np.maximum(np.ptp(q, axis=1, keepdims=True), 1e-12)


def hit(p, ix):
    return p.y[p.rows, ix]


def choices(p, q, deep=False, geom=False):
    n = p.n
    rank = rw(q)
    best = q.argmax(1)
    yield "best", best, None
    yield "rwc", winner(p, rank), None
    wt = unit(q) if geom else np.clip(q, 0, 1)
    wt = np.where(wt.sum(1, keepdims=True) > 0, wt, 1)
    yield "direct", winner(p, wt), None
    z = standard(q)
    soft = np.exp(z - z.max(1, keepdims=True))
    yield "soft1", winner(p, soft), None
    order = np.argsort(-q, axis=1, kind="stable")
    pos = np.argsort(order, axis=1)
    grid = sorted(
        set(
            [k for k in KS + [n] if k <= n]
            + [max(1, round(n * f)) for f in [0.1, 0.25, 0.5, 0.75, 0.9]]
            + [n - i for i in [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 31] if n > i]
        )
    )
    for k in grid:
        mask = pos < k
        yield f"vote{k}", winner(p, 1.0, mask), mask
        if k > 1 and k < n:
            # Average tied ranks in the retained subset, including boundary ties.
            w = np.zeros_like(q, dtype=float)
            np.put_along_axis(w, order[:, :k], rw(take(q, order[:, :k])), axis=1)
            yield f"rwc{k}", winner(p, w, mask), mask
            yield f"direct{k}", winner(p, wt, mask), mask
            if deep:
                yield f"oldrank{k}", winner(p, rank, mask), mask
                yield f"soft{k}", winner(p, soft, mask), mask
    if not deep:
        return
    for a in [0.5, 2, 3, 5, 10]:
        yield f"power{a}", winner(p, wt**a), None
        yield f"rankpower{a}", winner(p, rank**a), None
    r = n - rank * (n - 1)
    for a in [0.5, 1, 2]:
        yield f"inverse{a}", winner(p, r ** (-a)), None
    yield "logrank", winner(p, 1 / np.log2(1 + r)), None
    for a in [0.1, 0.25, 0.5]:
        yield f"exp{a}", winner(p, np.exp(-a * (r - 1))), None
    for t in [0.05, 0.1, 0.25, 0.5, 2, 5]:
        yield f"temp{t}", winner(p, np.exp((z - z.max(1, keepdims=True)) / t)), None
    gates = {"mean": q >= q.mean(1, keepdims=True), "median": q >= np.median(q, axis=1, keepdims=True)}
    scaled = unit(q) if geom else np.clip(q, 0, 1)
    for j in range(1, 10):
        gates["abs" + str(j)] = scaled >= j / 10
        gates["gap" + str(j)] = scaled >= scaled.max(1, keepdims=True) - j / 10
    for name, mask in gates.items():
        mask[~mask.any(1), :] = False
        mask[p.rows, best] = True
        yield name, winner(p, 1.0, mask), mask
        yield name + "W", winner(p, wt, mask), mask
    count = bins(p, 1.0)
    total = bins(p, wt)
    for beta in [0, 0.25, 0.5, 0.75, 1.5, 2]:
        yield f"freq{beta}", (total * np.maximum(count, 1) ** (beta - 1)).argmax(1), None
    sorted_ids = take(p.ids, order)
    occ = np.zeros_like(count)
    for j in range(n):
        cur = sorted_ids[:, j] % n
        occ[p.rows, cur] += 1
        if j == 0:
            within = np.empty_like(order)
        within[:, j] = occ[p.rows, cur]
    for k in [2, 3]:
        mask = take(within, pos) <= k
        yield f"answerbest{k}", (bins(p, wt * mask) / np.maximum(1, bins(p, mask))).argmax(1), None
    sz = take(count, sorted_ids % n)
    mm = take(np.abs(within - (sz + 1) / 2) <= 0.5, pos)
    yield "median_answer", (bins(p, wt * mm) / np.maximum(1, bins(p, mm))).argmax(1), None
    cf = unit(p.cf)
    cr = rw(p.cf)
    u = unit(q)
    for j in range(1, 10):
        a = j / 10
        for tag, mix in [("rank", a * rank + (1 - a) * cr), ("value", a * u + (1 - a) * cf)]:
            yield f"{tag}mix{j}", mix.argmax(1), None
            yield f"{tag}mixvote{j}", winner(p, mix), None
    yield "product", winner(p, u * cf), None
    for k in [4, 8, 16]:
        if k >= n:
            continue
        for name, keep, other in [
            ("gc", pos < k, p.cf),
            ("cg", np.argsort(np.argsort(-p.cf, kind="stable", axis=1), axis=1) < k, q),
        ]:
            masked = np.where(keep, other, -np.inf)
            yield name + str(k), masked.argmax(1), keep
            yield name + "rwc" + str(k), winner(
                p, (rankdata(masked, axis=1) - (n - k + 1)) / (k - 1), keep
            ), keep
    maj = count.argmax(1)
    win = winner(p, rank)
    for tau in [0.5, 0.625, 0.75, 0.875, 1]:
        trust = count.max(1) / n >= tau
        yield "override" + str(tau), np.where(trust, maj, best), None
        yield "overrideR" + str(tau), np.where(trust, maj, win), None


def screen(p, q, geom, deep):
    maj = hit(p, winner(p, 1.0))
    oracle = p.y.any(1)
    result = {}
    for name, ix, mask in choices(p, q, deep, geom):
        correct = hit(p, ix)
        survive = oracle if mask is None else (p.y & mask).any(1)
        rescue = (correct & ~maj).sum()
        damage = (maj & ~correct).sum()
        ck(correct.sum() - maj.sum() == rescue - damage, "Rescue identity")
        result[name] = [
            int(correct.sum()),
            int(rescue),
            int(damage),
            int((oracle & ~survive).sum()),
            int((survive & ~correct).sum()),
        ]
    ck(
        result["best"][0] == result["vote1"][0] and result["vote" + str(p.n)][0] == maj.sum(),
        "Voting invariants",
    )
    return result


def task_scores(data, ps, arrays, geom, deep):
    out = {}
    for n in [32, 64]:
        for sp in ["development", "transfer"]:
            p = ps[sp, n]
            q = arrays[sp][:, :n]
            out[f"{sp}_{n}"] = screen(p, q, geom, deep and n == 32)
    return out


def add_policy(db, k, tables):
    keys = {}
    arr = {}
    for name, t in tables.items():
        keys[name] = list(t)
        arr[name] = np.asarray(list(t.values()), dtype=np.int32)
    db.put("votes:" + k, {}, zlib.compress(pack(keys=np.array(js(keys)), **arr)))


def policies(db, k):
    z = unpack(zlib.decompress(db.get("votes:" + k)))
    keys = json.loads(z.pop("keys").item())
    return {t: dict(zip(keys[t], a)) for t, a in z.items()}


def phase9(d, cols, sign, idx, root, sp, db):
    # The small primary matrix is kept in the worker review bundle. Full matrices stay with checkpoints.
    if "pairs" in db.done:
        return
    log("Phase 9", sp, len(idx), "signals")
    n = 32
    x = d.x[idx].reshape(len(idx), -1, d.n)[:, :, :n].copy()
    arrays = {"indices": np.array(idx)}

    def gram(v):
        v = v.reshape(len(idx), -1)
        v -= v.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(v, axis=1)
        v /= np.maximum(1e-15, norms[:, None])
        m = v @ v.T
        m[norms == 0] = np.nan
        m[:, norms == 0] = np.nan
        return np.clip(m, -1, 1)

    arrays["pooled_pearson"] = gram(x.copy())
    for pooled in [False, True]:
        v = np.empty_like(x)
        for i in range(0, len(x), 48):
            sub = x[i : i + 48]
            if pooled:
                v[i : i + 48] = rankdata(sub.reshape(len(sub), -1), axis=1).reshape(sub.shape)
            else:
                u = rankdata(sub, axis=2) - 16.5
                v[i : i + 48] = u / np.maximum(np.linalg.norm(u, axis=2, keepdims=True), 1e-12)
        if pooled:
            arrays["pooled_spearman"] = gram(v)
        else:
            a = v.reshape(len(idx), -1)
            ok = np.any(v != 0, axis=2).astype("f")
            den = ok @ ok.T
            arrays["within_spearman"] = np.divide(
                a @ a.T, den, out=np.full_like(den, np.nan), where=den > 0
            )
    del v, a
    x -= x.mean(2, keepdims=True)
    arrays["centered_pearson"] = gram(x.copy())
    # Use original values for ties and exact selection.
    win = np.vstack([(d.x[i].reshape(-1, d.n)[:, :n] * sign[i]).argmax(1) for i in idx])
    rows = np.arange(len(d.q))
    y = d.y[rows, win].astype("f")
    answers = d.ans[rows, win]
    for label, v in [("trajectory", win), ("answer", answers)]:
        # Sparse one-hot indicators for (pool, selected ID).
        ids = pd.factorize((v.astype(np.int64) + rows[None, :] * (int(v.max()) + 1)).ravel())[0]
        m = csr_matrix(
            (np.ones(len(ids), "f"), ids, np.arange(len(idx) + 1) * len(rows)),
            shape=(len(idx), int(ids.max() + 1)),
        )
        arrays[label + "_disagree"] = 1 - (m @ m.T).toarray() / len(rows)
    both = y @ y.T / len(rows)
    rate = y.mean(1)
    arrays["only_row_correct"] = rate[:, None] - both
    arrays["pair_oracle"] = rate[:, None] + rate[None, :] - both
    arrays["both_correct"] = both
    db.put("pairs", dict(split=sp, count=len(idx)), pack(**arrays))
    log("Phase 9 matrices saved")


def plan(c, reg):
    cols = reg["feature_columns"]
    subset = list(range(len(cols)))
    if c.pilot:
        subset = sorted(
            set([cols.index(k) for k in reg["primary_columns"]] + list(range(119, len(cols), 200)))
        )
    return subset, subset["AB".index(c.worker) :: 2]


def fit_jobs(c, data, ps, fs, db, jobs):
    tr = data["train"]
    dev = data["development"]
    last = None
    current = [k for k in jobs if k not in db.done or "votes:" + k not in db.done]
    log("Remaining fits or vote tables", len(current))
    for i, k in enumerate(current):
        pause(c)
        f, l, a, n, w, seed = parse(k)
        key = (f, n, bool(a))
        if key != last:
            if last is not None:
                del xt, xd, xv, xx
                gc.collect()
            xx, stats = design(tr, fs[f], n)
            xv, _ = design(dev, fs[f], n, 32, stats=stats)
            xt = torch.from_numpy(xx).to(c.device) if a else xx
            xd = torch.from_numpy(xv).to(c.device) if a else xv
            last = key
        if k not in db.done:
            state, info = fit(c, k, tr, dev, xt, xd)
            state.update(mu=stats[0], sd=stats[1], indices=np.array(fs[f]))
            for sp, ds in data.items():
                x = (
                    xt
                    if sp == "train"
                    else xd if sp == "development" else design(ds, fs[f], n, 32, stats=stats)[0]
                )
                pred = predict(k, state, x, c.device)
                info.update(
                    diagnostic(ds, scores(pred, l).reshape(-1, 32), {"development": "dev"}.get(sp, sp), l)
                )
                if sp != "train":
                    state[sp + "32"] = pred
                    full = design(ds, fs[f], n, 64, stats=stats)[0]
                    state[sp + "64"] = predict(k, state, full, c.device)
                    del full
                del x
            db.put(k, info, pack(**state))
        else:
            state = unpack(db.get(k))
        tables = {}
        for (sp, b), p in ps.items():
            pred = state[sp + str(b)]
            q = scores(pred, l).reshape(-1, b)
            v = screen(p, q, False, b == 32)
            if l == 3:
                u = pred[:, 0].reshape(-1, b)
                s = pred[:, 1].reshape(-1, b)
                for tag, val in [
                    ("binary", u),
                    ("score", s),
                    ("rankmix", (rw(u) + rw(s)) / 2),
                    ("mix25", 0.25 * u + 0.75 * s),
                    ("mix75", 0.75 * u + 0.25 * s),
                ]:
                    v.update(
                        {tag + "/" + name: value for name, value in screen(p, val, False, False).items()}
                    )
            tables[f"{sp}_{b}"] = v
        add_policy(db, k, tables)
        if c.pilot or i % 5 == 0:
            log(
                f"{i+1}/{len(current)}",
                k,
                "dev",
                round(db.done[k]["dev_top1"], 4),
                "elapsed min",
                round((time.monotonic() - c.start) / 60, 1),
            )
        if c.stop_after and i + 1 >= c.stop_after:
            raise Pause


def training(c, data, r, sign, db, fs):
    allidx, part = plan(c, r)
    ps = {(sp, n): pool(data[sp], n) for sp in ["development", "transfer"] for n in (32, 64)}
    for j, i in enumerate(part):
        if "votes:G" + str(i) in db.done:
            continue
        pause(c)
        q = {sp: d.x[i].reshape(-1, d.n) * sign[i] for sp, d in data.items() if sp != "train"}
        add_policy(db, "G" + str(i), task_scores(data, ps, q, True, True))
        if j % 50 == 0:
            log("Phase 8", j + 1, "/", len(part))
    sp = "development" if c.worker == "A" else "transfer"
    pause(c)
    phase9(data[sp], r["feature_columns"], sign, allidx, c.root, sp, db)
    jobs = grid(c.mode, c.worker)
    fit_jobs(c, data, ps, fs, db, jobs)
    if c.mode in ("NORMAL", "COMBINED"):
        extra = finalists({k: db.done[k] for k in jobs})
        fit_jobs(c, data, ps, fs, db, extra)
        jobs += extra
    ck(all(k in db.done and "votes:" + k in db.done for k in jobs), "Fit coverage")
    return jobs, part


def export_worker(c, db, fs, reg, data, jobs, part, tmp):
    folder = tmp / "review"
    folder.mkdir()
    models = pd.DataFrame([db.done[k] for k in jobs])
    models["history"] = models.history.map(js)
    models.to_csv(folder / "models.csv", index=False)
    cols = reg["feature_columns"]
    save(
        folder / "feature_sets.json",
        {str(i): [cols[j] if j >= 0 else "confidence" for j in g] for i, g in fs.items()},
    )
    z = unpack(db.get("pairs"))
    ix = z.pop("indices")
    prim = np.where(np.isin(ix, [cols.index(k) for k in reg["primary_columns"]]))[0]
    np.savez_compressed(
        folder / "primary_pairs.npz",
        features=np.array(cols)[ix[prim]],
        **{k: v[np.ix_(prim, prim)] for k, v in z.items()},
    )
    del z
    import pyarrow as pa

    writer = None
    summary = []
    batch = []
    try:
        for i, k in enumerate(jobs + ["G" + str(v) for v in part]):
            t = policies(db, k)
            for n in [32, 64]:
                dv = t[f"development_{n}"]
                te = t[f"transfer_{n}"]
                pick = min(dv, key=lambda name: (-int(dv[name][0]), name))
                summary.append(
                    [
                        k,
                        n,
                        pick,
                        dv[pick][0] / len(data["development"].q),
                        te[pick][0] / len(data["transfer"].q),
                    ]
                )
                batch.extend([[k, n, name, *dv[name], *te[name]] for name in dv])
            if len(batch) > 30000 or i == len(jobs) + len(part) - 1:
                out = pd.DataFrame(
                    batch,
                    columns=["key", "n", "policy"]
                    + [
                        sp + "_" + metric
                        for sp in ["dev", "transfer"]
                        for metric in ["hits", "rescues", "damage", "eliminated", "survived_lost"]
                    ],
                )
                tab = pa.Table.from_pandas(out, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(folder / "votes.parquet", tab.schema, compression="zstd")
                writer.write_table(tab)
                batch = []
    finally:
        if writer:
            writer.close()
    df = pd.DataFrame(summary, columns=["key", "n", "policy", "development", "transfer"])
    df.to_csv(folder / "policies.csv", index=False)
    extra = dict(
        completed=len(jobs),
        mlps=int((models.arch > 0).sum()),
        classical=int((models.arch == 0).sum()),
        geometry=len(part),
        dev_pools=len(data["development"].q),
        transfer_pools=len(data["transfer"].q),
        matrix_split=db.done["pairs"]["split"],
        training_seconds=float(models.fit_seconds.sum()),
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if c.device == "cuda" else 0,
    )
    return bundle(c, folder, extra)


def bundle(c, folder, extra):
    name = c.tag + "_review.zip"
    report = dict(
        status="PILOT_ONLY" if c.pilot else "COMPLETE",
        mode=c.mode,
        action=c.action,
        worker=c.worker,
        script=engine_id(),
        phase4=P4_SHA,
        directions=FROZEN_SHA,
        phase1=bool(c.phase1),
        test_opened=c.locked,
        device=c.device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        hardware=torch.cuda.get_device_name(0) if c.device == "cuda" else platform.machine(),
        elapsed=time.monotonic() - c.start,
        **extra,
    )
    (folder / "README.txt").write_text(README, encoding="utf8")
    report["files"] = {f.name: digest(f) for f in folder.iterdir()}
    save(folder / "report.json", report)
    out = c.root / name
    tmp = out.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for p in sorted(folder.iterdir()):
            z.write(p, p.name)
    with zipfile.ZipFile(tmp) as z:
        ck(z.testzip() is None, "ZIP verification")
    os.replace(tmp, out)
    log(report["status"], out)
    return report


def unique_source(value, name):
    if value and value != "AUTO":
        return Path(value)
    found = list(Path("/kaggle/input").rglob(name))
    ck(len(found) == 1, f"Supply an explicit path for {name}. Found {found}")
    return found[0]


def gather(c, r, fs, folder):
    selections = {}
    rows = []
    policy_rows = []
    sources = {}
    for worker, path in zip("AB", [c.input_a, c.input_b]):
        src = unique_source(path, f"ATML_{worker}_{c.mode}_v2.sqlite")
        db = sqlite3.connect(src.resolve().as_uri() + "?mode=ro", uri=True)
        meta = json.loads(db.execute("select value from config").fetchone()[0])
        ck(
            meta == dict(code=engine_id(), worker=worker, mode=c.mode, p1=bool(c.phase1), p4=P4_SHA),
            "Wrong worker configuration",
        )
        reader = Store.__new__(Store)
        reader.db = db
        jobs = grid(c.mode, worker)
        meta = {
            k: json.loads(v) for k, v in db.execute("select id,info from records where id glob 'F[0-9]*'")
        }
        ck(set(jobs) <= set(meta), "Incomplete worker " + worker)
        if c.mode in ("NORMAL", "COMBINED"):
            jobs += finalists({k: meta[k] for k in jobs})
        ck(set(jobs) == set(meta) and not set(sources).intersection(meta), "Missing or duplicate fits")
        ck(
            db.execute("select count(*) from records where id='finished'").fetchone()[0] == 1,
            "Finish worker before merge",
        )
        _, part = plan(SimpleNamespace(worker=worker, pilot=c.pilot), r)
        for k in jobs + ["G" + str(i) for i in part]:
            sources[k] = reader
            tab = policies(reader, k)["development_32"]
            if k.startswith("G"):
                cat = "geometry"
                grp = k
            else:
                cfg = parse(k)
                cat = "L" + str(cfg[1])
                grp = k[:-1]
                rows.append(meta[k])
            selections.setdefault((cat, grp), []).append((k, tab))
        log("Merged worker", worker, len(jobs), "fits")
    models = pd.DataFrame(rows)
    models["history"] = models.history.map(js)
    models.to_csv(folder / "all_models.csv", index=False)
    sets = {}
    for (cat, grp), runs in selections.items():
        scores = {name: np.mean([v[name][0] for k, v in runs]) for name in runs[0][1]}
        winner_name = min(scores, key=lambda j: (-scores[j], j))
        score = scores[winner_name]
        policy_rows.append([cat, grp, winner_name, score, scores["best"], len(runs)])
        if cat not in sets or (-score, grp) < (-sets[cat]["dev_hits"], sets[cat]["group"]):
            sets[cat] = dict(keys=[k for k, t in runs], policy=winner_name, group=grp, dev_hits=score)
    pd.DataFrame(
        policy_rows,
        columns=["family", "configuration", "policy", "mean_dev_hits", "mean_top1_hits", "seeds"],
    ).to_csv(folder / "selection.csv", index=False)
    # Retain fixed full-space, gradient, coordinate, control and all-feature comparisons as well.
    for f in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 21, 22, 23, 29, 32, 33]:
        key = spec(f, 1, 2, 0)
        if key in sources:
            sets[f"control_F{f:02d}"] = dict(keys=[key[:-1] + str(j) for j in range(3)], policy="best")
    for cat in [
        "S0",
        "S1",
        "S2",
        "S3",
        "S4",
        "S5",
        "S6",
        "pca_k63",
        "random0_k63",
        "random1_k63",
        "random2_k63",
        "complement_k63",
    ]:
        ix = [
            i
            for i, col in enumerate(r["feature_columns"])
            if col.startswith(cat + "__") and "G" + str(i) in sources
        ]
        if ix:
            key = min(
                ["G" + str(i) for i in ix], key=lambda k: (-selections["geometry", k][0][1]["best"][0], k)
            )
            sets["geo_" + cat] = dict(keys=[key], policy="best")
    sets["confidence"] = dict(keys=["cf"], policy="best")
    if c.phase1:
        for x in ["logmean", "logsum", "shortest", "longest"]:
            sets[x] = dict(keys=[x], policy="best")
    sets["ensemble"] = dict(keys=[k for l in ["L1", "L2", "L3"] for k in sets[l]["keys"]], policy="rwc")
    weights = {}
    for spec_ in sets.values():
        for k in spec_["keys"]:
            if k.startswith("F") and k not in weights:
                z = unpack(sources[k].get(k))
                ck(z["indices"].tolist() == fs[parse(k)[0]], "Feature set mismatch")
                weights[k] = {j: v for j, v in z.items() if not j.startswith(("development", "transfer"))}
    for reader in set(sources.values()):
        reader.close()
    return sets, weights


def score_set(c, d, n, order, entry, weights, sign, cache):
    # A raw model is candidate-local. Cache its independent predictions once.
    # Relative models must be recomputed at every prefix and permutation.
    preds = []
    policy = entry["policy"]
    for k in entry["keys"]:
        if k.startswith("G"):
            idx = int(k[1:])
            q = take(d.x[idx].reshape(-1, d.n), order) * sign[idx]
        elif k == "cf":
            q = take(d.cf, order)
        elif k in ("logmean", "logsum"):
            q = take(getattr(d, k), order)
        elif k in ("shortest", "longest"):
            q = take(d.length, order).astype("f") * (-1 if k == "shortest" else 1)
        else:
            f, l, a, norm, w, s = parse(k)
            state = weights[k]
            if norm == "raw":
                if k not in cache:
                    pieces = []
                    ids = state["indices"].tolist()
                    for start in range(0, len(d.q), 128):
                        part = SimpleNamespace(
                            n=d.n,
                            y=d.y[start : start + 128],
                            cf=d.cf[start : start + 128],
                            x=d.x[:, start * d.n : (start + 128) * d.n],
                        )
                        x, _ = design(part, ids, norm, d.n, None, (state["mu"], state["sd"]))
                        pieces.append(predict(k, state, x, c.device))
                    cache[k] = np.concatenate(pieces).reshape(len(d.q), d.n, -1)
                z = cache[k][np.arange(len(d.q))[:, None], order].reshape(order.size, -1)
            else:
                x, _ = design(d, state["indices"].tolist(), norm, n, order, (state["mu"], state["sd"]))
                z = predict(k, state, x, c.device)
            if l == 3 and "/" in policy:
                tag = policy.split("/")[0]
                a1 = z[:, 0].reshape(-1, n)
                a2 = z[:, 1].reshape(-1, n)
                q = {
                    "binary": a1,
                    "score": a2,
                    "rankmix": (rw(a1) + rw(a2)) / 2,
                    "mix25": 0.25 * a1 + 0.75 * a2,
                    "mix75": 0.75 * a1 + 0.25 * a2,
                }[tag]
            else:
                q = scores(z, l).reshape(-1, n)
        preds.append(q)
    return np.mean(preds, axis=0)


def adaptive(p, q):
    freq = bins(p, 1.0)
    maj = freq.argmax(1)
    v = bins(p, rw(q))

    def gap(a):
        t = np.partition(a, -2, axis=1)[:, -2:]
        return (t[:, 1] - t[:, 0]) / a.sum(1)

    return dict(
        agreement=np.where((gap(freq) > 0) & p.valid[p.rows, maj], freq.max(1) / p.n, 0.0),
        margin=gap(v),
        same=maj == v.argmax(1),
        answer=p.ans[p.rows, maj],
        hit=hit(p, maj),
        quality=hit(p, q.argmax(1)),
        prob=q.max(1),
        bestanswer=p.ans[p.rows, q.argmax(1)],
        diff=np.sort(q, axis=1)[:, -1] - np.sort(q, axis=1)[:, -2],
        cost=p.cost if p.cost is not None else np.full(len(q), p.n),
    )


def controller(events, rule):
    kind, tau, gamma = rule
    last = events[32]
    stop = np.full(len(last["hit"]), 32)
    acc = last["hit"].copy()
    cost = last["cost"].copy()
    if kind == "model":
        acc = last["quality"].copy()
    for n in [16, 8, 4]:
        z = events[n]
        ok = z["agreement"] >= tau
        if kind == "quality":
            ok &= z["same"] & (z["margin"] >= gamma)
        elif kind == "stable":
            ok &= (z["answer"] == events[n // 2]["answer"]) if n > 4 else False
        elif kind == "hybrid":
            ok &= (
                z["same"]
                & (z["margin"] >= gamma)
                & ((z["answer"] == events[n // 2]["answer"]) if n > 4 else False)
            )
        elif kind == "model":
            ok = (z["prob"] >= tau) & (z["diff"] >= gamma)
        elif kind == "fixed":
            ok[:] = False
        stop[ok] = n
        acc[ok] = z["quality" if kind == "model" else "hit"][ok]
        cost[ok] = z["cost"][ok]
    return acc, stop, cost


def controllers(events, name, rules=None):
    rows = []
    picked = {}
    target = events[32]["hit"].mean() - 0.01
    types = ["agreement", "quality", "stable", "hybrid"]
    if name in ["L1", "L2", "L3", "L6", "L7", "confidence"]:
        types += ["model"]
    for kind in types:
        if rules is None:
            candidates = [("fixed", 0.0, 0.0)] + [
                (kind, t, g)
                for t in [0.5, 0.625, 0.75, 0.875, 1.0]
                for g in ([0] if kind in ["agreement", "stable"] else [0, 0.1, 0.25, 0.5])
            ]
        else:
            candidates = [rules[kind]]
        eligible = []
        for rule in candidates:
            a, s, cost = controller(events, rule)
            base = events[32]["hit"]
            row = dict(
                scorer=name,
                controller=kind,
                rule=rule[0],
                tau=rule[1],
                gamma=rule[2],
                accuracy=a.mean(),
                fixed32=base.mean(),
                mean_cost=cost.mean(),
                mean_n=s.mean(),
                early_damage=((s < 32) & ~a & base).mean(),
                early_rescue=((s < 32) & a & ~base).mean(),
                **{f"stop_{j}": (s == j).mean() for j in [4, 8, 16, 32]},
            )
            rows.append(row)
            if rules is not None or a.mean() >= target:
                eligible.append((cost.mean(), -a.mean(), rule[1], rule[2], rule))
        picked[kind] = min(eligible)[-1]
        for row in rows:
            if row["controller"] == kind:
                row["selected"] = tuple(picked[kind]) == (row["rule"], row["tau"], row["gamma"])
    return rows, picked


def evaluate(c, d, sets, weights, sign, sp, folder, rules=None):
    # Fixed seed and independent random streams per question/seed row. All methods see identical prefixes.
    rng = np.random.default_rng(6304)
    orders = [np.broadcast_to(np.arange(64), d.y.shape)] + [
        np.argsort(rng.random((len(d.q), 32)), axis=1) for _ in range(2 if c.pilot else 10)
    ]
    cache = {}
    timeline = {}
    metrics = []
    stops = []
    policies = {}
    cases = []
    comparisons = {}
    random = np.random.default_rng(601)

    def record(tag, ix, p, j, extra=None):
        y = hit(p, ix)
        base = hit(p, winner(p, 1.0))
        oracle = p.y.any(1)
        delta = y.astype(float) - base
        row = dict(
            method=tag,
            n=p.n,
            order=j,
            accuracy=y.mean(),
            majority=base.mean(),
            oracle=oracle.mean(),
            coverage_gap=(oracle & ~y).mean(),
            no_correct=(~oracle).mean(),
            rescue=(delta > 0).mean(),
            damage=(delta < 0).mean(),
            distinct=(bins(p, 1) > 0).sum(1).mean(),
            cost=(p.cost.mean() if p.cost is not None else p.n),
        )
        if tag == "first":
            row["cost"] = take(d.length, p.order)[:, 0].mean() if c.phase1 else 1
        if extra:
            row.update(extra)
        metrics.append(row)
        if p.n == 32 and j == 0:
            comparisons[tag] = y.astype(float)
            picked = p.order[p.rows, ix]
            cases.append(
                pd.DataFrame(
                    dict(
                        method=tag,
                        question=d.q,
                        seed=d.seed,
                        attempt=picked,
                        answer=d.labels[p.ans[p.rows, ix]],
                        correct=y,
                        majority=base,
                        oracle=oracle,
                        failure=np.select(
                            [y, ~oracle, ~p.valid[p.rows, ix], base],
                            ["success", "generation", "invalid", "override"],
                            default="selection",
                        ),
                    )
                )
            )

    for j, order in enumerate(orders):
        for n in NS:
            if n > order.shape[1]:
                continue
            o = order[:, :n]
            p = pool(d, n, o)
            record("first", np.zeros(len(d.q), int), p, j)
            record("majority", winner(p, 1.0), p, j)
            record("random", random.integers(0, n, len(d.q)), p, j)
            validvote = bins(p, p.valid.astype(float))
            record("legacy_majority", validvote.argmax(1), p, j)
            if n == 32:
                for k in [2, 4, 8, 16, 24]:
                    mask = np.argsort(random.random(p.y.shape), axis=1) < k
                    record("random_keep_" + str(k), winner(p, 1.0, mask), p, j)
            for name, entry in sets.items():
                control = name.startswith(("control_", "geo_"))
                if control and (j or n != 32):
                    continue
                t0 = time.monotonic()
                q = score_set(c, d, n, o, entry, weights, sign, cache)
                sec = time.monotonic() - t0
                record(name + "/best", q.argmax(1), p, j, dict(score_seconds=sec))
                if control:
                    continue
                record(name + "/rwc", winner(p, rw(q)), p, j)
                bounded = (
                    unit(q)
                    if name in ["geometry", "shortest", "longest", "logsum", "logmean"]
                    else np.clip(q, 0, 1)
                )
                record(name + "/direct", winner(p, bounded), p, j)
                for k in sorted(set([min(n, k) for k in [4, 8, 16, 24]])):
                    mask = np.argsort(np.argsort(-q, axis=1, kind="stable"), axis=1) < k
                    record(name + "/keep" + str(k), winner(p, 1.0, mask), p, j)
                if n == 32:
                    target = entry["policy"].split("/")[-1]
                    if target == "best":
                        ix = q.argmax(1)
                    else:
                        ix = next(
                            ix for key, ix, _ in choices(p, q, True, name == "geometry") if key == target
                        )
                    record(name + "/frozen", ix, p, j)
                if j and n in [4, 8, 16, 32]:
                    timeline.setdefault(name, {}).setdefault(n, []).append(adaptive(p, q))
        log(sp, "order", j, "of", len(orders) - 1)
    for name, ns in timeline.items():
        e = {n: {k: np.concatenate([row[k] for row in seq]) for k in seq[0]} for n, seq in ns.items()}
        a, b = controllers(e, name, None if rules is None else rules[name])
        stops += a
        policies[name] = b
    out = pd.DataFrame(metrics)
    out.to_csv(folder / f"{sp}_orders.csv", index=False)
    out[out.order > 0].groupby(["method", "n"]).mean(numeric_only=True).reset_index().to_csv(
        folder / f"{sp}_shuffled.csv", index=False
    )
    pd.DataFrame(stops).to_csv(folder / f"{sp}_adaptive.csv", index=False)
    pd.concat(cases, ignore_index=True).to_parquet(
        folder / f"{sp}_cases.parquet", index=False, compression="zstd"
    )
    stat = statistics(d, comparisons, 100 if c.pilot else 2000)
    stat.to_csv(folder / f"{sp}_paired.csv", index=False)
    return policies


def statistics(d, candidates, num):
    # Each family participates as a whole, including all seeds and related questions.
    _, ix = np.unique(d.family, return_inverse=True)
    m = int(ix.max() + 1)
    cnt = np.bincount(ix)
    rng = np.random.default_rng(604)
    weights = rng.multinomial(m, np.full(m, 1 / m), size=num).astype("f")
    denom = weights @ cnt.astype("f")
    out = []
    a = np.array(list(candidates.values())).T
    for ref in ["majority", "confidence/best"]:
        delta = a - candidates[ref][:, None]
        sums = np.zeros((m, a.shape[1]), "f")
        np.add.at(sums, ix, delta)
        lo, hi = np.quantile((weights @ sums) / denom[:, None], [0.025, 0.975], axis=0)
        mu = delta.mean(0)
        se = np.sqrt((m / max(1, m - 1)) * np.sum((sums - cnt[:, None] * mu) ** 2, axis=0)) / len(a)
        p = 2 * student_t.sf(np.divide(np.abs(mu), se, out=np.full(len(mu), np.nan), where=se > 0), m - 1)
        p[(se == 0) & (mu == 0)] = 1
        head = d.y[:, :32].any(1).mean() - candidates[ref].mean()
        out.append(
            pd.DataFrame(
                dict(
                    reference=ref,
                    method=list(candidates),
                    accuracy=a.mean(0),
                    delta=mu,
                    lo=lo,
                    hi=hi,
                    p=p,
                    holm=adjust(p, "holm"),
                    by=adjust(p, "by"),
                    recovery=mu / head if head > 0 else np.nan,
                )
            )
        )
    return pd.concat(out, ignore_index=True)


def deployment(c, folder, sets, weights, rules):
    dst = c.root / f"ATML_FROZEN_{c.mode}.zip"
    tmp = dst.with_suffix(".part")
    cfg = dict(sets=sets, rules=rules, mode=c.mode, code=engine_id(), p1=bool(c.phase1), registry=REG_SHA)
    save(folder / "frozen_rules.json", cfg)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as arch:
        arch.write(folder / "frozen_rules.json", "config.json")
        for k, state in weights.items():
            arch.writestr(k + ".npz", pack(**state))
    os.replace(tmp, dst)
    log("Frozen deployment", dst, digest(dst))
    return digest(dst)


def read_deployment(c):
    path = unique_source(c.frozen, "ATML_FROZEN_" + c.mode + ".zip")
    ck(c.confirm == digest(path), "Paste the exact deployment SHA-256 printed by MERGE to unlock test")
    with zipfile.ZipFile(path) as arch:
        cfg = json.loads(arch.read("config.json"))
        ck(
            cfg["mode"] == c.mode
            and cfg["registry"] == REG_SHA
            and cfg["code"] == engine_id()
            and cfg["p1"] == bool(c.phase1),
            "Frozen settings mismatch",
        )
        weights = {k[:-4]: unpack(arch.read(k)) for k in arch.namelist() if k.endswith(".npz")}
    return cfg["sets"], weights, cfg["rules"]


def figures(folder, sp):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    pair = pd.read_csv(folder / f"{sp}_paired.csv")
    curve = pd.read_csv(folder / f"{sp}_shuffled.csv")
    stop = pd.read_csv(folder / f"{sp}_adaptive.csv")
    with PdfPages(folder / f"{sp}_results.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        for label in [
            "majority",
            "confidence/best",
            "geometry/rwc",
            "L1/best",
            "L2/best",
            "L3/rwc",
            "ensemble/rwc",
        ]:
            d = curve[curve.method == label]
            ax.plot(d.n, 100 * d.accuracy, marker="o", label=label)
        z = curve[curve.method == "majority"]
        ax.plot(z.n, 100 * z.oracle, "k--", label="Oracle")
        ax.set(xlabel="Trajectories", ylabel="Accuracy (%)", title=f"{sp} • order-averaged performance")
        ax.legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        d = pair[(pair.reference == "majority") & pair.method.str.endswith("/frozen")].sort_values(
            "method"
        )
        fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
        ax.hlines(d.method, 100 * d.lo, 100 * d.hi, color="#31618b")
        ax.scatter(100 * d.delta, d.method)
        ax.axvline(0, color="k", ls="--")
        ax.set_title(f"{sp} • original order, 32 candidates, 95% family intervals")
        ax.set_xlabel("Change from majority (percentage points)")
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
        for name, d in stop[stop.selected].groupby("controller"):
            ax.scatter(d.mean_n, 100 * d.accuracy, label=name)
        ax.set(title=sp + " • adaptive policies", xlabel="Mean trajectories", ylabel="Accuracy (%)")
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)


README = """ATML 8–12
PILOT_ONLY is a pipeline check. Never pool pilot and research estimates.
The worker review contains models.csv, feature_sets.json, votes.parquet, primary_pairs.npz and policies.csv.
G0 is column zero of the pinned feature registry. F01–F33 identify feature sets.
L1 BCE, L2 score MSE, L3 two heads, L4 binary ranking, L5 continuous weighted ranking,
L6 BCE + binary ranking, L7 MSE + weighted ranking, L8 logistic, L9 least squares, L10 ridge.
A1 32, A2 128/64, A3 256/128/64, A4 512/256/128/64. Linear models use A0.
Raw features are scaled with training statistics. z and rank use only the current pool.
History stores epoch, loss and development accuracy. Early stopping selects first best dev top one.
The primary joint prediction averages the heads. Vote tables include other joint readouts.
Ranking scores are monotone sigmoid transforms. They are not assumed to be calibrated probabilities.
All screening counts use the original order and one row per question/seed. Divide by dev_pools
or transfer_pools in report.json. Screening uses the PA3 NO_ANSWER convention. Missing outputs
remain in an always-incorrect group. Exact ties use average RWC ranks and earliest retained support.
The separate legacy_majority comparator ignores invalid ballots. Filtering costs all N candidates.
In votes.parquet, hits plus survived_lost plus eliminated equals the number of pools with a correct
candidate. Rescue and damage are relative to full majority. For unfiltered rules eliminated is zero.
voteK retains K by quality. rwcK reranks those retained. directK uses clipped or normalized weights.
All signals and fits get the broad N=32 sweep. N=64 includes main methods and the K grid.
agg decisions are fit on development. Transfer has already been explored and is descriptive.
The checkpoint database contains model arrays, preprocessing and per-candidate scores for both
non-training splits and phase 9 full matrices (A development, B transfer). The review omits the large
blobs. Reopen via sqlite3 in read-only mode and np.load(io.BytesIO(blob),allow_pickle=False).
F28 is a training-only greedy |correlation|<.95 reduction on pool-centered features.
The merge picks the highest mean development hit count across training seeds per loss family
and a separate geometry winner. It evaluates seed-averaged predictions with that policy. Controls
include F01–F13 and selected larger sets using L1/A2 and the first three seeds in full runs.
Order 0 is the original order. Shuffled budgets use nested prefixes of the first 32, seed 6304.
PILOT uses two orders and 100 resamples. Full runs use ten orders and 2,000 resamples.
The paired table uses original-order N=32 and whole-family bootstrap, cluster t approximation,
Holm and BY per baseline. Repeated orders and seeds are not treated as independent questions.
Adaptive policies stop at 4/8/16 or fall back to 32. Agreement and quality rules return majority.
The model rule returns the best predicted trajectory. Thresholds minimize development cost within
one percentage point of majority at 32. Cost is generated tokens excluding EOS with Phase 1,
otherwise candidate count. Latency is offline scoring time, not generation latency.
The frozen package is separate from the review. Only LOCKED_FINAL reads test data.
No new backbone calls, KL/vision features, external reward models or additional samplers.
"""


class Pause(Exception):
    pass


def pause(c):
    if c.hours and time.monotonic() - c.start >= 3600 * c.hours:
        raise Pause


def checks():
    for mode, total in [("PILOT", 14), ("NORMAL", 2082), ("EXHAUSTIVE", 2772), ("COMBINED", 3006)]:
        a, b = [grid(mode, w) for w in "AB"]
        ck(len(set(a + b)) == len(a + b), "Repeated jobs")
        ck(sum(parse(k)[2] > 0 for k in a + b) == total, "Grid count")
        ck(sum(parse(k)[2] == 0 for k in a + b) == (6 if mode == "PILOT" else 99), "Baseline count")
    combined = []
    for worker in "AB":
        jobs = grid("COMBINED", worker)
        extra = finalists({k: {"dev_top1": 0.5} for k in jobs})
        ck(len(extra) == 12 and sum(parse(k)[2] > 0 for k in jobs + extra) == 1515, "Combined count")
        combined.extend(jobs + extra)
    ck(len(set(combined)) == len(combined) == 3129, "Combined assignment mismatch")
    q = np.array([[8, 7, 6, 5, 4, 3, 2, 1], [1, 1, 1, 1, 1, 1, 1, 1]], float)
    d = SimpleNamespace(
        ans=np.array([[12, 12, 15, 12, 15, 15, 15, 15]] * 2),
        valid=q > 0,
        y=np.zeros_like(q, bool),
        cf=q,
        q=np.array(["u", "v"]),
    )
    p = pool(d, 8)
    ck(list(winner(p, 1)) == [2, 2] and list(winner(p, rw(q))) == [0, 2], "RWC sanity")
    ck(np.allclose(rw(q)[1], 0.5), "Tied ranks")
    for l in range(1, 8):
        a = torch.zeros((64, 2 if l == 3 else 1), requires_grad=True)
        y = torch.zeros(2, 32)
        y[1, 0] = 1
        z = objective(a, y, y, l, 0.5)
        z.backward()
        ck(torch.isfinite(a.grad).all() and a.grad[32, 0] < 0, "Gradient test")
    for mode in ["NORMAL", "EXHAUSTIVE", "COMBINED"]:
        jobs = grid(mode, "A") + grid(mode, "B")
        for f in range(1, 34):
            for l in range(1, 8):
                for a in range(1, 5 if f in LARGE or mode in ("EXHAUSTIVE", "COMBINED") else 3):
                    ck(all(spec(f, l, a, j) in jobs for j in range(3)), "Incomplete training grid")
    log("Passed schedule, RWC, tie and loss-gradient checks.")


def run(
    worker="A",
    mode="PILOT",
    action="WORK",
    phase4=None,
    phase1="AUTO",
    resume=None,
    hours=8.0,
    output=None,
    input_a=None,
    input_b=None,
    frozen=None,
    confirm="",
    stop_after=0,
):
    """PILOT and production use different databases. The script content is part of their identity."""
    worker = worker.upper()
    mode = mode.upper()
    action = action.upper()
    ck(worker in ("A", "B") and mode in ("PILOT", "NORMAL", "EXHAUSTIVE", "COMBINED"), "Invalid worker or mode")
    ck(
        action in ("WORK", "MERGE", "LOCKED_FINAL") and (worker == "A" or action == "WORK"),
        "Use A for merge and final",
    )
    ck(action != "LOCKED_FINAL" or mode != "PILOT", "Pilot cannot unlock final test")
    start = time.monotonic()
    root = Path(output or ("/kaggle/working" if Path("/kaggle/working").is_dir() else ".")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    pilot = mode == "PILOT"
    locked = action == "LOCKED_FINAL"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = "ATML_" + (worker if action == "WORK" else action) + "_" + mode
    c = SimpleNamespace(**locals())
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log(tag, action, device, "Extra token analysis:", bool(phase1), "Test access:", locked)
    checks()
    if action == "WORK":
        schedule = grid(mode, worker)
        log(
            "Planned fits",
            len(schedule) + (12 if mode in ("NORMAL", "COMBINED") else 0),
            "including classical baselines. Time cap in hours",
            hours,
        )
    if locked:
        sets, weights, rules = read_deployment(c)
    with tempfile.TemporaryDirectory(dir=root, prefix="temporary_") as tmp, threadpool_limits(limits=2):
        tmp = Path(tmp)
        data, reg, sign = load_data(c, tmp)
        if not locked:
            fs = features(reg, data["train"])
        if action == "WORK":
            db = Store(c)
            try:
                jobs, part = training(c, data, reg, sign, db, fs)
                report = export_worker(c, db, fs, reg, data, jobs, part, tmp)
                db.put("finished", report)
                return report
            except Pause:
                done = dict(
                    status="PAUSED",
                    completed_fits=sum(k.startswith("F") for k in db.done),
                    completed_tables=sum(k.startswith("votes:") for k in db.done),
                    checkpoint=db.path.name,
                )
                log(done, "Save this output, attach it next session and set RESUME to AUTO.")
                save(root / (tag + "_progress.json"), done)
                return done
            finally:
                db.close()
        folder = tmp / "review"
        folder.mkdir()
        if action == "MERGE":
            sets, weights = gather(c, reg, fs, folder)
            rules = evaluate(c, data["development"], sets, weights, sign, "development", folder)
            h = deployment(c, folder, sets, weights, rules)
            evaluate(c, data["transfer"], sets, weights, sign, "transfer", folder, rules)
            figures(folder, "transfer")
        else:
            h = confirm
            evaluate(c, data["test"], sets, weights, sign, "test", folder, rules)
            figures(folder, "test")
        return bundle(c, folder, dict(frozen_sha256=h, scorers=list(sets)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg, default in [
        ("worker", "A"),
        ("mode", "PILOT"),
        ("action", "WORK"),
        ("phase4", None),
        ("phase1", "AUTO"),
        ("output", None),
        ("resume", None),
        ("input_a", None),
        ("input_b", None),
        ("frozen", None),
        ("confirm", ""),
    ]:
        cli.add_argument("--" + arg.replace("_", "-"), default=default)
    cli.add_argument("--hours", type=float, default=8.0)
    cli.add_argument("--self-test", action="store_true")
    args = vars(cli.parse_args())
    if args.pop("self_test"):
        checks()
    else:
        run(**args)
