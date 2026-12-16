"""Run the ShortTime strategies and atomically publish a self-contained report."""
import hashlib
import json
import os
import re
import statistics
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from market import (FILES, ROOT, START, TRADE_START, funding, latest_end, mark_bar_repairs,
                    mark_minutes_and_weekly_warmup, minutes)
from strategy import PERIODS, hour_decisions, intervals, make_frames

INITIAL, FEE = 10000.0, 0.0004
UTC = timezone.utc
CORE_VARIANT = "without_hour_yellow_white"


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


def price_trades(trades, mark, last, rates, end=None):
    if end is None:
        end = START + len(mark)*60
    cash = peak = INITIAL
    dd = 0.0
    stamps = rates.fundingTime.to_numpy(dtype=np.int64)
    fund_prices = rates.markPrice.to_numpy(float).copy()
    missing = ~np.isfinite(fund_prices) | (fund_prices <= 0)
    fund_prices[missing] = mark[(stamps[missing]//1000-START)//60, 0]
    per_unit = rates.fundingRate.to_numpy(float) * fund_prices
    for tr in trades:
        start, stop = tr["entryTime"], tr["exitTime"] or end
        left, right = (start-START)//60, (stop-START)//60
        if not np.isfinite(mark[left:right, 3]).all():
            raise ValueError(f"Missing mark during position opened at {start}")
        closed = tr["exitTime"] is not None
        entry = float(last[left, 0])
        exit_px = float(last[right, 0]) if closed else float(mark[right-1, 3])
        qty = cash/entry
        # Prior holder receives a settlement stamped exactly at its exit fill.
        a, b = np.searchsorted(stamps, [start*1000, stop*1000], side="right")
        payments = qty * per_unit[a:b]
        credits = np.zeros(right-left)
        # A funding at 08:00:00 is included in the 08:00 minute close.
        k = (stamps[a:b]-start*1000)//60000
        mask = k < len(credits)
        np.add.at(credits, k[mask], payments[mask])
        gross = qty*(entry-exit_px)
        fees = qty*(entry + (exit_px if closed else 0))*FEE
        net = gross-fees+payments.sum()
        balance = cash+net
        mtm = cash-qty*entry*FEE + qty*(entry-mark[left:right, 3]) + np.cumsum(credits)
        values = np.r_[cash-qty*entry*FEE, mtm, balance]
        peaks = np.maximum.accumulate(np.r_[peak, values])[1:]
        dd = max(dd, float((1-values/peaks).max()*100))
        peak = float(peaks[-1])
        # Intratrade excursions use actual contract high/low, excluding the exit candle.
        low = min(float(last[left:right, 2].min()), entry, exit_px)
        high = max(float(last[left:right, 1].max()), entry, exit_px)
        tr.update(entryPrice=entry, exitPrice=exit_px if closed else None, valuationPrice=exit_px,
                  markedUntil=stop, holdMin=(stop-start)//60, marketPct=(exit_px/entry-1)*100,
                  mfe=(1-low/entry)*100, mae=(high/entry-1)*100, gross=gross, fees=fees,
                  funding=float(payments.sum()), net=net, netPct=net/cash*100, equity=balance)
        cash = balance
    return cash, dd, int(missing.sum())


def summarize(trades):
    n = len(trades)
    return dict(count=n, net=sum(t["net"] for t in trades),
                winPct=100*sum(t["net"] > 0 for t in trades)/n if n else None,
                downPct=100*sum(t["marketPct"] < 0 for t in trades)/n if n else None,
                medianMove=statistics.median(t["marketPct"] for t in trades) if n else None)


def group_stats(trades, key):
    values = sorted({key(t) for t in trades})
    return [dict(label=label, **summarize([t for t in trades if key(t) == label])) for label in values]


def publish_candles(dest, frames):
    out = {}
    for name in ("5M", "15M", "1H", "4H", "1D"):
        sec = PERIODS[name]
        f = frames[name]
        f = f.loc[f.index-sec >= TRADE_START, ["open", "high", "low", "close", "ema21", "sma60", "sma200"]]
        chunks = []
        for i in range(0, len(f), 1536):
            block = f.iloc[i:i+1536]
            rounded = block.round(6).astype(object).where(block.notna(), None)
            rows = [[int(t-sec), *row] for t, row in zip(block.index, rounded.to_numpy().tolist())]
            file = f"{name}-{len(chunks)}.json"
            write_json(dest/file, rows)
            chunks.append(dict(start=rows[0][0], end=rows[-1][0]+sec, file=file))
        out[name] = chunks
    return out


def variant_clocks(frames, weekly_history, versions=None):
    if versions is None:
        versions = registered_versions()
    if versions.keys() != {CORE_VARIANT}:
        raise ValueError("Registered strategies do not match the available decision clocks")
    return {CORE_VARIANT: hour_decisions(frames, weekly_history)}


def registered_versions():
    path = ROOT / "web/strategy-versions.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    by_id = {}
    used_codes = set()
    for row in rows:
        variant, code, name = row["id"], row["versionCode"], row["name"]
        if not variant or variant in by_id or not name.strip():
            raise ValueError(f"Invalid strategy registration: {row!r}")
        if not re.fullmatch(r"[A-Z]+[0-9]{3,}", code) or code in used_codes:
            raise ValueError(f"Invalid or duplicate strategy version code: {code!r}")
        if row.get("weeklyFilters") != ["ema21", "sma60"] or row.get("fourFalling") is not False:
            raise ValueError(f"Invalid weekly or 4H entry filters: {code}")
        declines = row.get("ma200Declines")
        if row.get("ma200Falling") != "1H" or type(declines) is not int or declines != 1:
            raise ValueError(f"Expected one closed 1H MA200 decline: {code}")
        if row.get("skipYellowWhite") != "1H" or row.get("macdEntry") is not None:
            raise ValueError(f"Invalid entry filters for the hourly core: {code}")
        by_id[variant] = row
        used_codes.add(code)
    core = by_id.get(CORE_VARIANT)
    if not core or core["versionCode"] != "A001" or core["name"] != "核心":
        raise ValueError(f"Missing A001 core strategy in {path.name}")
    return by_id


def prefix_check(mark, frames, clocks, weekly_history, repairs, versions):
    # Truncate inside a day AND a week. Future final bars must have no influence.
    cut = TRADE_START + 387*86400 + 13*3600 + 2*PERIODS["15M"]
    prefix = make_frames(mark[:(cut-START)//60], repairs)
    for variant, first in variant_clocks(prefix, weekly_history, versions).items():
        full = clocks[variant]
        if not first.equals(full.loc[:cut]):
            raise ValueError(f"{variant}: decision prefix changed")
        if intervals(prefix, first, cut) != intervals(frames, full, cut):
            raise ValueError(f"{variant}: interval prefix changed")


def publish_market(dest, symbol, end, versions):
    dest.mkdir()
    mark, mark_patches, weekly_history = mark_minutes_and_weekly_warmup(symbol, end)
    last, last_patches = minutes(symbol, "last", end)
    rates = funding(symbol, end)
    repairs = mark_bar_repairs(symbol, mark, PERIODS)
    frames = make_frames(mark, repairs)
    clocks = variant_clocks(frames, weekly_history, versions)
    if clocks[CORE_VARIANT].loc[TRADE_START-3600:, "weekSma60"].isna().any():
        raise ValueError("Weekly SMA60 is missing in the trading sample")
    prefix_check(mark, frames, clocks, weekly_history, repairs, versions)
    chunks = publish_candles(dest, frames)
    manifest = dict(schema=7, symbol=symbol, start=TRADE_START, end=end, warmup=START,
                    initial=INITIAL, fee=FEE, candles=chunks, variants=[], sources=FILES[symbol],
                    repairs={"mark": mark_patches, "last": last_patches},
                    missingMarkMinutes=int(np.isnan(mark[:, 0]).sum()),
                    exchangeBarCloses={label: bars.dropna().index.tolist() for label, bars in repairs.items()},
                    missingFiveOpens=(frames["5M"].index[frames["5M"].close.isna()] - PERIODS["5M"]).tolist(),
                    fundingEvents=len(rates), prefixValidated=True, weeklySmaHistoryStart=int(weekly_history.index[0]))
    for variant, h in clocks.items():
        trades = intervals(frames, h, end)
        cash, dd, fallback = price_trades(trades, mark, last, rates, end)
        closed = [t for t in trades if t["exitTime"] is not None]
        sample = (h.index >= TRADE_START) & (h.index < end)
        edges = h.entry & ~h.entry.shift(fill_value=False)
        version = versions[variant]
        metrics = dict(**summarize(closed), qualifiedHours=int(h.entry[sample].sum()),
                       entryEdges=int(edges[sample].sum()), totalPct=(cash/INITIAL-1)*100, maxDD=dd,
                       equity=cash, openCount=len(trades)-len(closed),
                       exposure=100*sum(t["holdMin"]*60 for t in trades)/(end-TRADE_START))
        by_year = group_stats(closed, lambda t: str(datetime.fromtimestamp(t["entryTime"], UTC).year))
        report = dict(**version, symbol=symbol, summary=metrics, trades=trades, years=by_year,
                      reasons=group_stats(closed, lambda t: t["reason"]))
        file = f"trades-{variant}.json"
        write_json(dest/file, report)
        manifest["variants"].append(dict(**version, file=file, summary=metrics))
        manifest["fundingPriceFallbacks"] = fallback
        print(f"{symbol} {version['versionCode']}: {json.dumps(metrics, ensure_ascii=False)}", flush=True)
    write_json(dest/"manifest.json", manifest)


def main():
    versions = registered_versions()
    end = latest_end()
    print(f"Exclusive end: {datetime.fromtimestamp(end, UTC)}", flush=True)
    root = ROOT / "web/data"
    root.mkdir(parents=True, exist_ok=True)
    # Immutable generation + atomic pointer prevents readers mixing two runs.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        dest = Path(temp)
        for symbol in FILES:
            publish_market(dest/symbol, symbol, end, versions)
        digest = hashlib.sha256()
        for file in sorted(dest.rglob("*.json")):
            digest.update(file.relative_to(dest).as_posix().encode())
            digest.update(file.read_bytes())
        name = "run-"+digest.hexdigest()[:16]
        target = root/name
        if not target.exists():
            try:
                os.replace(dest, target)
            except OSError:
                if not target.is_dir():
                    raise
        # A separate temp file also permits independent readers during a rebuild.
        with tempfile.NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="utf-8") as f:
            markets = {s: f"{name}/{s}/manifest.json" for s in FILES}
            json.dump({"manifest": markets["BTCUSDT"], "markets": markets}, f)
        os.replace(f.name, root/"current.json")
        print(f"Published {target}")


if __name__ == "__main__":
    main()

