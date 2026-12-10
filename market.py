"""Pinned BTCUSDT futures snapshots and exact-minute gap repair."""
from __future__ import annotations

import io
import os
import time
import zipfile
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
ONEIND = Path(os.environ.get("ONEIND_BTC_CACHE", ROOT.parents[1] / "34.OneInd/code/backtest/data/BTCUSDT"))
START = int(pd.Timestamp("2020-12-21", tz="UTC").timestamp())
TRADE_START = int(pd.Timestamp("2021-07-01", tz="UTC").timestamp())
END = int(pd.Timestamp("2026-12-09", tz="UTC").timestamp())  # exclusive
FILES = {
    "mark": "BTCUSDT_mark_1m_20191231_20260929.pkl.gz",
    "last": "BTCUSDT_1m_20191231_20260916.pkl.gz",
    "funding": "BTCUSDT_funding_20200101_20260929.pkl.gz",
}
OHLC = ["open", "high", "low", "close"]
COLS = ["open_time", *OHLC]
BASE = "https://fapi.binance.com/fapi/v1"
SESSION = requests.Session()
proxy = os.environ.get("PROXY_URL", "http://127.0.0.1:10809")
SESSION.proxies.update(http=proxy, https=proxy)


def request(url, params=None, optional=False):
    for attempt in range(3):
        try:
            res = SESSION.get(url, params=params, timeout=(10, 40))
            if optional and res.status_code == 404:
                return None
            res.raise_for_status()
            return res
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def rows_frame(raw):
    if raw.shape[1] < 7:
        raise ValueError("Binance kline requires at least seven columns")
    # Binance archives may have a header. A minute must end at open + 59999.
    numeric = raw.iloc[:, [0, 1, 2, 3, 4, 6]].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(how="all")
    numeric.columns = [*COLS, "close_time"]
    if numeric.isna().any().any() or not (numeric.close_time == numeric.open_time + 59999).all():
        raise ValueError("invalid minute row")
    return numeric[COLS]


def archives(source, start, stop):
    category = "markPriceKlines" if source == "mark" else "klines"
    cursor = pd.Timestamp(start, unit="s", tz="UTC").normalize().replace(day=1)
    parts = []
    while cursor.timestamp() < stop:
        tag = cursor.strftime("%Y-%m")
        url = f"https://data.binance.vision/data/futures/um/monthly/{category}/BTCUSDT/1m/BTCUSDT-1m-{tag}.zip"
        res = request(url, optional=True)
        if res is not None:
            with zipfile.ZipFile(io.BytesIO(res.content)) as z:
                [csv] = [n for n in z.namelist() if n.endswith(".csv")]
                with z.open(csv) as f:
                    parts.append(rows_frame(pd.read_csv(f, header=None, low_memory=False)))
        cursor += pd.offsets.MonthBegin()
    if not parts:
        return pd.DataFrame(columns=COLS)
    data = pd.concat(parts)
    return data[(data.open_time >= start * 1000) & (data.open_time < stop * 1000)]


def missing_spans(values):
    changes = np.flatnonzero(np.diff(np.r_[False, np.isnan(values), False]))
    return zip(changes[::2], changes[1::2])


def store_rows(matrix, frame, origin):
    t = frame.open_time.to_numpy(dtype=np.int64)
    i = (t // 1000 - origin) // 60
    keep = (i >= 0) & (i < len(matrix))
    t, i = t[keep], i[keep]
    if np.any(t % 60000) or (len(t) > 1 and np.any(np.diff(t) <= 0)):
        raise ValueError("Unsorted, duplicate or off-clock minute")
    price = frame.loc[keep, OHLC].to_numpy(dtype=float)
    if (not np.isfinite(price).all() or (price <= 0).any()
            or (price[:, 1] < np.maximum(price[:, 0], price[:, 3])).any()
            or (price[:, 2] > np.minimum(price[:, 0], price[:, 3])).any()):
        raise ValueError("invalid OHLC")
    matrix[i] = price


def repair_span(source, start, stop):
    path = CACHE / f"{source}-{start}-{stop}.pkl.gz"
    if path.exists():
        return pd.read_pickle(path)
    values = np.full(((stop-start)//60, 4), np.nan)
    # Monthly archives are efficient for tails. Narrow gaps use REST.
    if stop-start > 10*86400:
        store_rows(values, archives(source, start, stop), start)
    endpoint = "markPriceKlines" if source == "mark" else "klines"
    for i, j in list(missing_spans(values[:, 0])):
        cursor, finish = start + int(i)*60, start + int(j)*60
        while cursor < finish:
            params = dict(symbol="BTCUSDT", interval="1m", startTime=cursor*1000,
                          endTime=min(finish, cursor+1000*60)*1000-1, limit=1000)
            rows = request(f"{BASE}/{endpoint}", params).json()
            if not rows:
                raise ValueError(f"No official {source} minutes at {pd.Timestamp(cursor, unit='s', tz='UTC')}")
            data = rows_frame(pd.DataFrame(rows))
            if int(data.open_time.iloc[0]) != cursor*1000:
                raise ValueError(f"Missing exchange minutes at {cursor}")
            store_rows(values, data, start)
            cursor = int(data.open_time.iloc[-1])//1000 + 60
    if np.isnan(values).any():
        raise ValueError("incomplete repair")
    frame = pd.DataFrame(values, columns=OHLC)
    frame.insert(0, "open_time", np.arange(start, stop, 60, dtype=np.int64)*1000)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    frame.to_pickle(tmp, compression="gzip")
    tmp.replace(path)
    return frame


def weekly_mark_warmup(frame):
    """Completed weekly closes needed before START for the first tradable entry edge."""
    week = 7*86400
    prior_day = (TRADE_START-3600)//86400*86400
    last_week = START + (prior_day-1-START)//week*week
    ends = np.arange(last_week-58*week, START+1, week, dtype=np.int64)
    if not {"open_time", "close_time", "close"}.issubset(frame):
        raise ValueError("Unexpected weekly mark cache schema")
    opens = (ends-60)*1000
    rows = frame.loc[frame.open_time.isin(opens), ["open_time", "close_time", "close"]].set_index("open_time").reindex(opens)
    prices = rows.close.to_numpy(dtype=float)
    if not (rows.close_time == ends*1000-1).all() or not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Incomplete weekly mark closes for SMA60 warmup")
    return pd.Series(prices, index=ends, name="close")


def minutes(source, *, frame=None):
    if frame is None:
        frame = pd.read_pickle(ONEIND / FILES[source])
    if not set([*COLS, "close_time"]).issubset(frame):
        raise ValueError(f"Unexpected {source} cache schema")
    if not (frame.close_time == frame.open_time + 59999).all():
        raise ValueError(f"Incomplete {source} minutes")
    values = np.full(((END-START)//60, 4), np.nan)
    store_rows(values, frame, START)
    del frame
    repairs = []
    for left, right in list(missing_spans(values[:, 0])):
        start, stop = START+int(left)*60, START+int(right)*60
        print(f"{source} supplement {pd.Timestamp(start, unit='s', tz='UTC')} ({right-left:,} minutes)", flush=True)
        store_rows(values, repair_span(source, start, stop), START)
        repairs.append(dict(start=start, end=stop, minutes=int(right-left)))
    if not np.isfinite(values).all():
        raise ValueError("Incomplete snapshot")
    return values, repairs


def mark_minutes_and_weekly_warmup():
    frame = pd.read_pickle(ONEIND / FILES["mark"])
    history = weekly_mark_warmup(frame)
    mark, patches = minutes("mark", frame=frame)
    return mark, patches, history


def funding():
    fields = ["fundingTime", "fundingRate", "markPrice"]
    data = pd.read_pickle(ONEIND / FILES["funding"])
    if not set(fields).issubset(data) or not data.symbol.eq("BTCUSDT").all():
        raise ValueError("Unexpected funding data")
    data = data[fields].copy()
    cursor = int(data.fundingTime.max()) + 1
    path = CACHE / f"funding-{cursor}-{END}.json"
    if path.exists():
        extra = pd.read_json(path)
    else:
        rows = []
        while cursor < END * 1000:
            batch = request(f"{BASE}/fundingRate", dict(symbol="BTCUSDT", startTime=cursor,
                            endTime=END*1000-1, limit=1000)).json()
            if not batch:
                break
            if not all(set(fields).issubset(r) and r.get("symbol") == "BTCUSDT" for r in batch):
                raise ValueError("Unexpected funding API schema")
            rows.extend(batch)
            cursor = int(batch[-1]["fundingTime"])+1
        extra = pd.DataFrame(rows, columns=fields)
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        extra.to_json(tmp, orient="records", double_precision=15)
        tmp.replace(path)
    data = pd.concat([data, extra[fields]], ignore_index=True).apply(pd.to_numeric, errors="raise")
    data = data[(data.fundingTime >= TRADE_START*1000) & (data.fundingTime < END*1000)]
    # Binance BTCUSDT settles every eight hours, sometimes a few milliseconds late.
    schedule = np.arange(TRADE_START, END, 8*3600, dtype=np.int64)*1000
    actual = data.fundingTime.to_numpy()
    if len(actual) != len(schedule) or np.max(np.abs(actual-schedule)) > 60000 or not np.isfinite(data.fundingRate).all():
        raise ValueError("Incomplete or misaligned funding history")
    return data.reset_index(drop=True)

