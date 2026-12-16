"""Indicators at UTC bar closes. All integer index times denote the right boundary."""
import numpy as np
import pandas as pd

from market import START, TRADE_START

PERIODS = {"5M": 300, "15M": 900, "1H": 3600, "4H": 14400, "1D": 86400, "1W": 604800}


def make_frames(mark, repairs=None):
    frames = {}
    for label, seconds in PERIODS.items():
        # START is Monday 00 UTC, so weeks, days and intraday bars all align.
        n = seconds // 60
        count = len(mark) // n
        blocks = mark[:count*n].reshape(count, n, 4)
        boundary = START + np.arange(1, count+1)*seconds
        f = pd.DataFrame(dict(open=blocks[:, 0, 0], high=blocks[:, :, 1].max(axis=1),
                              low=blocks[:, :, 2].min(axis=1), close=blocks[:, -1, 3]), index=boundary)
        if repairs and label in repairs:
            bars = repairs[label]
            completed = bars.loc[bars.index.isin(f.index)]
            f.loc[completed.index, completed.columns] = completed
            # Count actual bars for moving averages, then restore the empty time slot.
            f = f.drop(index=completed.index[completed.isna().all(axis=1)])
        if f.isna().any().any():
            raise ValueError(f"Missing {label} mark-price bars")
        c = f.close
        for period in (8, 16, 21):
            f[f"ema{period}"] = c.ewm(span=period, adjust=False).mean()
        f["sma60"] = c.rolling(60).mean()
        f["sma200"] = c.rolling(200).mean()
        f["dif"] = f.ema8 - f.ema16
        f["prevDif"] = f.dif.shift()
        f["signal"] = f.dif.rolling(11).mean()
        frames[label] = f.reindex(boundary) if len(f) != count else f
    return frames


def provisional_sma(completed_closes, sample_closes, period):
    # At a shared close the current sample is the last value in the window.
    totals = completed_closes.rolling(period-1).sum()
    prior = totals.reindex(sample_closes.index-1, method="ffill")
    return (prior.to_numpy() + sample_closes) / period


def provisional(frames, label, samples):
    seconds = PERIODS[label]
    completed = frames[label]
    prior_time = START + (samples.index.to_numpy()-1-START)//seconds*seconds
    prior = completed.reindex(prior_time)
    price = samples.close.to_numpy()
    fast = prior.ema8.to_numpy() + (2/9)*(price-prior.ema8.to_numpy())
    slow = prior.ema16.to_numpy() + (2/17)*(price-prior.ema16.to_numpy())
    out = pd.DataFrame(dict(dif=fast-slow, prevDif=prior.dif.to_numpy()), index=samples.index)
    out["close"] = price
    out["ema21"] = prior.ema21.to_numpy() + (2/22)*(price-prior.ema21.to_numpy())
    if label in ("1D", "4H"):
        out["sma60"] = provisional_sma(completed.close, samples.close, 60)
    if label == "4H":
        out["sma200"] = provisional_sma(completed.close, samples.close, 200)
        prior_difs = completed.dif.rolling(10).sum().reindex(prior_time).to_numpy()
        out["signal"] = (prior_difs + out.dif)/11
    return out


def core_entry(h):
    return ((h.weekClose < h.weekEma21) & (h.weekClose < h.weekSma60) & (h.w_dif < h.w_prevDif) &
            (h.d_close < h.d_ema21) & (h.d_ema21 < h.d_sma60) & (h.d_dif < h.d_prevDif) &
            (h.closedFourSma60 < h.previousFourSma60) & (h.previousFourSma60 < h.twoBackFourSma60) &
            (h.f_close < h.f_ema21) & (h.f_ema21 < h.f_sma60) & (h.f_sma60 < h.f_sma200) &
            (h.f_dif < h.f_signal) & (h.h_ema21 < h.h_sma200) & (h.h_ema21 < h.h_sma60) &
            (h.h_sma60 < h.h_sma200) & (h.h_sma200 < h.ma200Previous) &
            (h.ma200Previous < h.ma200TwoBack) & (h.m_ema21 < h.m_sma60))


def hour_decisions(frames, weekly_history):
    h = frames["1H"]
    day = frames["1D"]
    closed_four = frames["4H"]
    week = provisional(frames, "1W", day)
    weekly = pd.DataFrame(dict(weekSampleTime=day.index, weekClose=week.close, weekEma21=week.ema21,
                               w_dif=week.dif, w_prevDif=week.prevDif, w_difTime=day.index), index=day.index)
    # The current day's close is the 60th value, also at the Monday week boundary.
    weekly_closes = pd.concat([weekly_history, frames["1W"].close])
    weekly["weekSma60"] = provisional_sma(weekly_closes, day.close, 60)
    daily = provisional(frames, "1D", closed_four).add_prefix("d_")
    daily["d_difTime"] = daily.index
    daily["dayPriceSampleTime"] = daily.index
    # Shift before expanding the completed 4H samples to hourly decisions.
    daily["closedFourTime"] = closed_four.index
    daily["closedFourSma60"] = closed_four.sma60
    daily["previousFourSma60"] = closed_four.sma60.shift()
    daily["twoBackFourSma60"] = closed_four.sma60.shift(2)
    out = weekly.reindex(h.index, method="ffill").join(daily.reindex(h.index, method="ffill"))
    out["sampleTime"] = h.index
    out["ma200Previous"] = h.sma200.shift()
    out["ma200TwoBack"] = h.sma200.shift(2)
    four = provisional(frames, "4H", h)
    for prefix, frame, cols in (
        ("f", four, ["close", "ema21", "sma60", "sma200", "dif", "signal", "prevDif"]),
        ("h", h, ["close", "ema21", "sma200", "sma60"]),
        ("m", frames["15M"].loc[h.index], ["ema21", "sma60"]),
    ):
        for col in cols:
            out[prefix+"_"+col] = frame[col]
    out["entry"] = core_entry(out)
    # Index alignment makes both exits eligible only at completed 4H closes.
    out["exitFourClose"] = closed_four.close
    out["exitFourEma21"] = closed_four.ema21
    out["exitA"] = out.exitFourClose > out.exitFourEma21
    out["exitFourSma60"] = closed_four.sma60
    out["exitFourSma200"] = closed_four.sma200
    out["exitD"] = out.exitFourSma60 > out.exitFourSma200
    return out


def entry_facts(row, small):
    def fields(*cols):
        return [round(float(row[col]), 7) for col in cols]
    facts = dict(week=fields("w_dif", "w_prevDif"), day=fields("d_close", "d_ema21", "d_sma60",
                "d_dif", "d_prevDif"), sampleTime=int(row.sampleTime),
                four=fields("f_close", "f_ema21", "f_sma60", "f_dif", "f_signal"),
                hour=fields("h_ema21", "h_sma60", "h_sma200"),
                small=[float(small.ema21), float(small.sma200)], golden15=bool(small.ema21 > small.sma200))
    facts["weeklyBelow"] = dict(sampleTime=int(row.weekSampleTime), close=float(row.weekClose),
                                ema21=float(row.weekEma21), sma60=float(row.weekSma60))
    facts["difSampleTime"] = dict(week=int(row.w_difTime), day=int(row.d_difTime))
    facts["dayPriceSampleTime"] = int(row.dayPriceSampleTime)
    facts["smallFilter"] = dict(sampleTime=int(small.name), sma=float(row.m_sma60))
    facts["fourWhiteGreen"] = dict(sma60=float(row.f_sma60), sma200=float(row.f_sma200))
    facts["fourFalling"] = dict(sampleTime=int(row.closedFourTime), sma60=float(row.closedFourSma60),
                                previous=float(row.previousFourSma60), twoBack=float(row.twoBackFourSma60))
    facts["ma200Falling"] = dict(sampleTime=int(row.sampleTime), sma200=float(row.h_sma200),
                                 previous=float(row.ma200Previous), twoBack=float(row.ma200TwoBack))
    return facts


def intervals(frames, hours, end, start=TRADE_START):
    small = frames["15M"]
    edge = hours.entry & ~hours.entry.shift(1, fill_value=False)
    entries = hours.index[edge & (hours.index >= start) & (hours.index < end)]
    exits = hours.index[(hours.exitA | hours.exitD) & (hours.index < end)]
    trades = []
    last_exit = start - 1
    for entry in entries:
        if entry <= last_exit:
            continue
        entry = int(entry)
        trade = dict(id=len(trades)+1, entryTime=entry, entrySignalMs=entry*1000-1,
                     exitTime=None, exitSignalMs=None, reason="OPEN", exitFacts=None,
                     facts=entry_facts(hours.loc[entry], small.loc[entry]))
        trades.append(trade)
        # Only a later close can exit. No new position at the same exit instant.
        pos = exits.searchsorted(entry, side="right")
        if pos == len(exits):
            break
        last_exit = int(exits[pos])
        hr = hours.loc[last_exit]
        facts = dict(fourClose=float(hr.exitFourClose), fourEma21=float(hr.exitFourEma21),
                     fourSma60=float(hr.exitFourSma60), fourSma200=float(hr.exitFourSma200))
        reasons = []
        if hr.exitA:
            reasons.append("A")
        if hr.exitD:
            reasons.append("D")
        trade.update(exitTime=last_exit, exitSignalMs=last_exit*1000-1,
                     reason="+".join(reasons), exitFacts=facts)
    return trades

