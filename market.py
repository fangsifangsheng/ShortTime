"""Binance perpetual snapshots and exact-minute gap repair."""
from __future__ import annotations

import io
import json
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
ONEIND = ROOT.parents[1] / "34.OneInd/code/backtest/data"
START = int(pd.Timestamp("2020-12-21", tz="UTC").timestamp())
TRADE_START = int(pd.Timestamp("2021-07-01", tz="UTC").timestamp())
FILES = {
    "BTCUSDT": {
        "mark": "BTCUSDT_mark_1m_20191231_20260929.pkl.gz",
        "last": "BTCUSDT_1m_20191231_20260916.pkl.gz",
        "funding": "BTCUSDT_funding_20200101_20260929.pkl.gz",
    },
    "ETHUSDT": {
        "mark": "ETHUSDT_mark_1m_20191231_20260909.pkl.gz",
        "last": "ETHUSDT_1m_20191127_20260823.pkl.gz",
        "funding": "ETHUSDT_funding_20191127_20260823.pkl.gz",
    },
}
OHLC = ["open", "high", "low", "close"]
COLS = ["open_time", *OHLC]
# Missing from both Binance's ETH monthly archive and its mark-price 1m API, July 2022.
ETH_MARK_GAPS = {(1657630620, 1), (1657631220, 1), (1657631700, 7), (1657633920, 1), (1657695540, 1)}
# The 13:15 UTC bar is also absent from the 5m archive and mark-price API.
ETH_MISSING_5M_OPEN = 1657631700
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


def latest_end():
    server = request(f"{BASE}/time").json()
    if not isinstance(server, dict) or not isinstance(server.get("serverTime"), int):
        raise ValueError("Missing Binance server time")
    return server["serverTime"] // 60000 * 60


def source_path(symbol, source):
    directory = ONEIND / symbol
    if symbol == "ETHUSDT" and source == "mark":
        directory = ONEIND / "v40-1d-dif-rising-cadence-six-20260910-data" / symbol
    override = os.environ.get(f"ONEIND_{symbol.removesuffix('USDT')}_CACHE")
    return Path(override or directory) / FILES[symbol][source]


def cache_dir(symbol):
    # Existing BTC supplements live directly in cache.
    path = CACHE if symbol == "BTCUSDT" else CACHE / symbol
    path.mkdir(parents=True, exist_ok=True)
    return path


def rows_frame(raw, seconds=60):
    if raw.shape[1] < 7:
        raise ValueError("Binance kline requires at least seven columns")
    # Binance archives may have a header. Close times are inclusive milliseconds.
    numeric = raw.iloc[:, [0, 1, 2, 3, 4, 6]].apply(pd.to_numeric, errors="coerce")
    numeric = numeric.dropna(how="all")
    numeric.columns = [*COLS, "close_time"]
    if numeric.isna().any().any() or not (numeric.close_time == numeric.open_time + seconds*1000-1).all():
        raise ValueError("invalid kline row")
    return numeric[COLS]


def archives(symbol, source, start, stop):
    category = "markPriceKlines" if source == "mark" else "klines"
    cursor = pd.Timestamp(start, unit="s", tz="UTC").normalize().replace(day=1)
    parts = []
    while cursor.timestamp() < stop:
        tag = cursor.strftime("%Y-%m")
        url = f"https://data.binance.vision/data/futures/um/monthly/{category}/{symbol}/1m/{symbol}-1m-{tag}.zip"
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
    matrix[i] = checked_prices(frame.loc[keep])


def checked_prices(frame):
    price = frame[OHLC].to_numpy(dtype=float)
    if (not np.isfinite(price).all() or (price <= 0).any()
            or (price[:, 1] < np.maximum(price[:, 0], price[:, 3])).any()
            or (price[:, 2] > np.minimum(price[:, 0], price[:, 3])).any()):
        raise ValueError("invalid OHLC")
    return price


def mark_bar_repairs(symbol, mark, periods):
    """Use exchange OHLC at each signal period where the minute series is incomplete."""
    missing = np.flatnonzero(np.isnan(mark[:, 0])) * 60
    if not len(missing):
        return {}
    result = {}
    for label, seconds in periods.items():
        opens = START + np.unique(missing // seconds) * seconds
        path = cache_dir(symbol) / f"bars-{label}-{opens[0]}-{opens[-1]}.json"
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))
        else:
            params = dict(symbol=symbol, interval=label.lower(), startTime=int(opens[0])*1000,
                          endTime=int(opens[-1]+seconds)*1000-1, limit=1000)
            rows = request(f"{BASE}/markPriceKlines", params).json()
        raw = rows_frame(pd.DataFrame(rows), seconds).set_index("open_time")
        bars = raw.reindex(opens*1000)
        if symbol == "ETHUSDT" and label == "5M" and ETH_MISSING_5M_OPEN*1000 not in raw.index:
            checked_prices(bars.drop(index=ETH_MISSING_5M_OPEN*1000, errors="ignore"))
        else:
            checked_prices(bars)
        bars.index = opens + seconds
        result[label] = bars[OHLC]
        if not path.exists():
            tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
            tmp.write_text(json.dumps(rows), encoding="utf-8")
            tmp.replace(path)
    return result


def repair_span(symbol, source, start, stop):
    path = cache_dir(symbol) / f"{source}-{start}-{stop}.pkl.gz"
    if path.exists():
        return pd.read_pickle(path)
    values = np.full(((stop-start)//60, 4), np.nan)
    # Monthly archives are efficient for tails. Narrow gaps use REST.
    if stop-start > 10*86400:
        store_rows(values, archives(symbol, source, start, stop), start)
    endpoint = "markPriceKlines" if source == "mark" else "klines"
    for i, j in list(missing_spans(values[:, 0])):
        cursor, finish = start + int(i)*60, start + int(j)*60
        while cursor < finish:
            params = dict(symbol=symbol, interval="1m", startTime=cursor*1000,
                          endTime=min(finish, cursor+1000*60)*1000-1, limit=1000)
            rows = request(f"{BASE}/{endpoint}", params).json()
            if not isinstance(rows, list) or not rows:
                raise ValueError(f"No official {symbol} {source} minutes at {pd.Timestamp(cursor, unit='s', tz='UTC')}")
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


def minutes(symbol, source, end, *, frame=None):
    if frame is None:
        frame = pd.read_pickle(source_path(symbol, source))
    if not set([*COLS, "close_time"]).issubset(frame):
        raise ValueError(f"Unexpected {source} cache schema")
    if not (frame.close_time == frame.open_time + 59999).all():
        raise ValueError(f"Incomplete {source} minutes")
    values = np.full(((end-START)//60, 4), np.nan)
    store_rows(values, frame, START)
    del frame
    repairs = [dict(start=START+int(i)*60, end=START+int(j)*60, minutes=int(j-i))
               for i, j in missing_spans(values[:, 0])]
    for path in cache_dir(symbol).glob(f"{source}-*-*.pkl.gz"):
        cached = pd.read_pickle(path)
        if not set(COLS).issubset(cached):
            raise ValueError(f"Unexpected supplement schema: {path}")
        store_rows(values, cached, START)
    allowed_gaps = set()
    for left, right in list(missing_spans(values[:, 0])):
        start, stop = START+int(left)*60, START+int(right)*60
        if symbol == "ETHUSDT" and source == "mark" and (start, right-left) in ETH_MARK_GAPS:
            allowed_gaps.update(range(left, right))
            continue
        print(f"{symbol} {source} supplement {pd.Timestamp(start, unit='s', tz='UTC')} ({right-left:,} minutes)", flush=True)
        while start < stop:
            boundary = pd.Timestamp(start, unit="s", tz="UTC").normalize() + pd.offsets.MonthBegin()
            finish = min(stop, int(boundary.timestamp()))
            store_rows(values, repair_span(symbol, source, start, finish), START)
            start = finish
    if set(np.flatnonzero(~np.isfinite(values).all(axis=1))) != allowed_gaps:
        raise ValueError("Incomplete snapshot")
    return values, repairs


def mark_minutes_and_weekly_warmup(symbol, end):
    frame = pd.read_pickle(source_path(symbol, "mark"))
    history = weekly_mark_warmup(frame)
    mark, patches = minutes(symbol, "mark", end, frame=frame)
    return mark, patches, history


def funding(symbol, end):
    fields = ["fundingTime", "fundingRate", "markPrice"]
    data = pd.read_pickle(source_path(symbol, "funding"))
    if not set(["symbol", *fields]).issubset(data) or not data.symbol.eq(symbol).all():
        raise ValueError("Unexpected funding data")
    data = data[fields].copy()
    cursor = int(data.fundingTime.max()) + 1
    schedule = np.arange(TRADE_START, end, 8*3600, dtype=np.int64)*1000
    path = cache_dir(symbol) / f"funding-{cursor}-{schedule[-1]}.json"
    if path.exists():
        extra = pd.read_json(path)
    else:
        rows = []
        while cursor < end * 1000:
            batch = request(f"{BASE}/fundingRate", dict(symbol=symbol, startTime=cursor,
                            endTime=end*1000-1, limit=1000)).json()
            if not batch:
                break
            if not all(set(fields).issubset(r) and r.get("symbol") == symbol for r in batch):
                raise ValueError("Unexpected funding API schema")
            rows.extend(batch)
            cursor = int(batch[-1]["fundingTime"])+1
            if len(batch) < 1000:
                break
        extra = pd.DataFrame(rows, columns=fields)
    data = pd.concat([data, extra[fields]], ignore_index=True).apply(pd.to_numeric, errors="raise")
    data = data[(data.fundingTime >= TRADE_START*1000) & (data.fundingTime < end*1000)]
    actual = data.fundingTime.to_numpy()
    if len(actual) != len(schedule) or np.max(np.abs(actual-schedule)) > 60000 or not np.isfinite(data.fundingRate).all():
        raise ValueError(f"Incomplete or misaligned {symbol} funding history")
    if not path.exists():
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        extra.to_json(tmp, orient="records", double_precision=15)
        tmp.replace(path)
    return data.reset_index(drop=True)

