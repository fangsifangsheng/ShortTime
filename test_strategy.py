import json
import unittest

import numpy as np
import pandas as pd

from market import ROOT, START
from run import CORE_VARIANT, FEE, INITIAL, price_trades, variant_clocks
from strategy import core_entry, hour_decisions, intervals, make_frames


class SignalClockTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        count = 220*1440
        minute = np.arange(count)
        close = 45000 + 5500*np.sin(minute/19000) + 1500*np.cos(minute/3900)
        cls.frames = make_frames(np.repeat(close[:, None], 4, axis=1))
        week = 7*86400
        cls.history = pd.Series(np.linspace(40000., 50000., 59), index=START+np.arange(-58, 1)*week)
        cls.hourly = variant_clocks(cls.frames, cls.history)[CORE_VARIANT]

    def test_weekly_white_daily_snapshot(self):
        weekly = pd.concat([self.history, self.frames["1W"].close])
        monday = START + 28*7*86400
        for at in (START+86400, monday-86400, monday, monday+86400):
            last59 = weekly[weekly.index < at].tail(59)
            close = self.frames["1D"].close.loc[at]
            expected_sma = (last59.sum() + close)/60
            sample = self.hourly.loc[at:at+23*3600]
            self.assertEqual(len(sample), 24)
            self.assertTrue(sample.weekSampleTime.eq(at).all())
            self.assertTrue(sample.weekClose.eq(close).all())
            np.testing.assert_allclose(sample.weekSma60, expected_sma, atol=1e-8, rtol=0)

    def test_weekly_white_requires_60_closes_and_strict_inequality(self):
        equal = 42000.
        days = self.frames["1D"].assign(close=equal)
        history = self.history*0 + equal
        for seed, ready in ((history.iloc[1:], False), (history, True)):
            tested = hour_decisions({**self.frames, "1D": days}, seed)
            hours = tested.loc[START+86400:START+86400+23*3600]
            self.assertTrue((hours.weekSma60.eq(equal) if ready else hours.weekSma60.isna()).all())
            self.assertFalse(hours.entry.any())

    def test_hourly_indicators_and_four_hour_exits_at_boundaries(self):
        monday = START+28*7*86400
        for offset in (-3, -1, 0, 1, 2, 3, 4, 23, 24):
            t = monday + offset*3600
            row = self.hourly.loc[t]
            self.assertEqual(row.sampleTime, t)
            four = self.frames["4H"]
            closes = pd.Series([*four.close.loc[four.index < t], self.frames["1H"].close.loc[t]])
            self.assertEqual(row.f_close, closes.iloc[-1])
            self.assertAlmostEqual(row.f_ema21, closes.ewm(span=21, adjust=False).mean().iloc[-1])
            self.assertAlmostEqual(row.f_sma60, closes.tail(60).mean())
            dif = closes.ewm(span=8, adjust=False).mean() - closes.ewm(span=16, adjust=False).mean()
            self.assertAlmostEqual(row.f_dif, dif.iloc[-1])
            self.assertAlmostEqual(row.f_prevDif, dif.iloc[-2])
            self.assertAlmostEqual(row.f_signal, dif.tail(11).mean())
            self.assertEqual(row.exitA, t in four.index and four.close.loc[t] > four.ema21.loc[t])
            self.assertEqual(row.exitD, t in four.index and four.sma60.loc[t] > four.sma200.loc[t])

    def test_four_hour_daily_entry_uses_last_closed_mark(self):
        self.assertTrue(self.hourly.loc[:START+3*3600, "dayPriceSampleTime"].isna().all())
        midnight = START+28*7*86400
        for t in range(midnight-3*3600, midnight+25*3600, 3600):
            at = t//14400*14400
            close = self.frames["4H"].close.loc[at]
            days = self.frames["1D"].close
            prices = pd.Series([*days.loc[days.index < at], close])
            row = self.hourly.loc[t]
            self.assertEqual(row.dayPriceSampleTime, at)
            self.assertEqual(row.d_close, close)
            self.assertAlmostEqual(row.d_ema21, prices.ewm(span=21, adjust=False).mean().iloc[-1])
            self.assertAlmostEqual(row.d_sma60, prices.tail(60).mean())
            self.assertEqual(row.d_difTime, at)

    def test_core_entry(self):
        h = self.hourly
        hour_change = self.frames["1H"].sma200.diff()
        expected = ((h.weekClose < h.weekEma21) & (h.weekClose < h.weekSma60) & (h.w_dif < h.w_prevDif) &
                    (hour_change < 0) &
                    (h.d_close < h.d_ema21) & (h.d_ema21 < h.d_sma60) &
                    (h.d_dif < h.d_prevDif) & (h.f_close < h.f_ema21) & (h.f_ema21 < h.f_sma60) &
                    (h.f_dif < h.f_signal) & (h.h_ema21 < h.h_sma200) &
                    (h.f_sma60 < h.f_sma200) & (h.h_sma60 < h.h_sma200) & (h.m_ema21 < h.m_sma60))
        np.testing.assert_array_equal(expected, h.entry)
        self.assertTrue(expected.any())
        passing = h.loc[expected]
        for left, right in (("weekClose", "weekEma21"), ("weekClose", "weekSma60"),
                            ("f_sma60", "f_sma200"), ("h_sma60", "h_sma200")):
            equal = passing.copy()
            equal[right] = equal[left]
            self.assertFalse(core_entry(equal).any())

    def test_core_requires_four_hour_yellow_white_and_allows_either_hourly_order(self):
        rows = self.hourly.loc[self.hourly.entry].head(6).copy()
        rows["f_close"] = 8.
        rows["f_ema21"] = [9., 10., 11., 9., 9., 11.]
        rows["f_sma60"] = 10.
        rows["f_sma200"] = 12.
        rows["h_ema21"] = [9., 9., 9., 10., 11., 11.]
        rows["h_sma60"] = 10.
        rows["h_sma200"] = 12.
        rows["ma200Previous"] = 13.
        self.assertEqual(np.flatnonzero(core_entry(rows)).tolist(), [0, 3, 4])
        for left, right in (("f_close", "f_ema21"), ("f_sma60", "f_sma200"),
                            ("h_ema21", "h_sma200"), ("h_sma60", "h_sma200"),
                            ("d_ema21", "d_sma60"), ("m_ema21", "m_sma60")):
            equal = rows.copy()
            equal[left] = equal[right]
            self.assertFalse(core_entry(equal).any())

    def test_core_requires_both_weekly_averages_and_falling_dif(self):
        rows = self.hourly.loc[self.hourly.entry].head(4).copy()
        rows["weekClose"] = 100.
        rows["weekEma21"] = [101., 101., 100., 101.]
        rows["weekSma60"] = [101., 100., 101., 101.]
        rows["w_prevDif"] = 2.
        rows["w_dif"] = [1., 1., 1., 2.]
        self.assertEqual(core_entry(rows).tolist(), [True, False, False, False])

    def test_15m_yellow_white_at_hour_close(self):
        small = self.frames["15M"].copy()
        times = self.hourly.index[self.hourly.entry][:4]
        self.assertEqual(len(times), 4)
        columns = ["ema21", "sma60", "sma200"]
        small.loc[times, columns] = [[10, 11, 9], [10, 9, 11], [10, 10, 10], [10, 11, 12]]
        small.loc[times-900, columns] = [15, 16, 17]
        small.loc[times, "dif"] = small.loc[times, "signal"] + 1
        small.loc[times+900, columns] = [5, 4, 3]
        hours = variant_clocks({**self.frames, "15M": small}, self.history)[CORE_VARIANT]
        self.assertTrue(hours.index.equals(self.frames["1H"].index))
        self.assertEqual(hours.entry.loc[times].tolist(), [True, False, False, True])
        pd.testing.assert_series_equal(hours.m_ema21, small.ema21.loc[hours.index], check_names=False)
        pd.testing.assert_series_equal(hours.m_sma60, small.sma60.loc[hours.index], check_names=False)

    def test_four_hour_average_slope_does_not_gate_entry(self):
        eligible = self.hourly.entry.rolling(8).sum().eq(8)
        ends = eligible.index[eligible & (eligible.index % 14400 == 3*3600)]
        at = int(ends[0]) - 7*3600
        times = at + np.arange(8)*3600
        four = self.frames["4H"].copy()
        frames = {**self.frames, "4H": four}
        four.loc[[at-14400, at, at+14400], "sma60"] = [40000., 40000., 40001.]
        hours = variant_clocks(frames, self.history)[CORE_VARIANT].loc[times]
        self.assertTrue(hours.entry.all())
        [trade] = intervals(frames, hours, at+8*3600, start=at)
        self.assertEqual(trade["entryTime"], at)
        self.assertNotIn("fourFalling", trade["facts"])

    def test_ma200_declines_use_closed_hourly_bars(self):
        eligible = self.hourly.entry.rolling(8).sum().eq(8)
        ends = eligible.index[eligible & (eligible.index % 14400 == 3*3600)]
        at = int(ends[0]) - 7*3600
        times = at + np.arange(8)*3600
        frames = {**self.frames, "1H": self.frames["1H"].copy()}
        frames["1H"].loc[at + np.arange(-1, 8)*3600, "sma200"] = [
            80005, 80004, 80004, 80003, 80002, 80001, 80002, 80001, 80000]
        hours = variant_clocks(frames, self.history)[CORE_VARIANT].loc[times]
        self.assertEqual(hours.entry.tolist(), [True, False, True, True, True, False, True, True])
        np.testing.assert_array_equal(hours.sampleTime, times)
        np.testing.assert_array_equal(hours.ma200Previous, frames["1H"].sma200.loc[times-3600])
        # A decline immediately following a flat hour is sufficient to open.
        [trade] = intervals(frames, hours, at+8*3600, start=at+3600)
        self.assertEqual(trade["entryTime"], at+7200)
        self.assertEqual(trade["facts"]["ma200Falling"], dict(sampleTime=at+7200, sma200=80003, previous=80004))

    def test_missing_five_bar_preserves_time_and_counts_only_real_closes(self):
        mark = np.repeat(np.arange(1., 1441.)[:, None], 4, axis=1)
        missing = START + 201*300
        gap = pd.DataFrame(np.nan, index=[missing], columns=["open", "high", "low", "close"])
        five = make_frames(mark, {"5M": gap})["5M"]
        self.assertTrue(five.loc[missing].isna().all())
        next_close = five.loc[missing+300]
        self.assertAlmostEqual(next_close.sma200, (sum(range(10, 1001, 5)) + 1010)/200)
        self.assertAlmostEqual(next_close.ema21, (10*five.loc[missing-300, "ema21"]+1010)/11)

    def test_combined_four_hour_exit_prevents_same_close_reentry(self):
        at = START+28*7*86400
        stop = at+14400
        hours = self.hourly.loc[at:stop+3600].copy()
        hours["entry"] = hours.index.isin([at, stop])
        hours["exitA"] = hours["exitD"] = hours.index == stop
        [pending] = intervals(self.frames, hours, stop, start=at)
        self.assertIsNone(pending["exitTime"])
        [trade] = intervals(self.frames, hours, stop+3600, start=at)
        self.assertEqual((trade["exitTime"], trade["reason"]), (stop, "A+D"))

    def test_slower_dif_uses_last_sample_and_its_previous_complete_period(self):
        sampled = self.hourly
        monday = START+28*7*86400
        for offset in (-1, 0, 1, 3, 4, 5, 23, 24, 25):
            t = monday+offset*3600
            for p, target, source, step in (("w", "1W", "1D", 86400), ("d", "1D", "4H", 14400)):
                at = t//step*step
                price = self.frames[source].close.loc[at]
                closed = self.frames[target].close
                prices = pd.Series([*closed[closed.index < at], price])
                dif = prices.ewm(span=8, adjust=False).mean() - prices.ewm(span=16, adjust=False).mean()
                self.assertEqual(sampled.loc[t,p+"_difTime"], at)
                self.assertAlmostEqual(sampled.loc[t,p+"_dif"], dif.iloc[-1])
                self.assertAlmostEqual(sampled.loc[t,p+"_prevDif"], dif.iloc[-2])

    def test_daily_weekly_yellow_at_midnight_and_between_closes(self):
        daily_gate = self.hourly
        day = 86400
        monday = START + 28*7*day
        weekly_closes = self.frames["1W"].close
        for at in (monday - day, monday, monday + day):
            price = self.frames["1D"].close.loc[at]
            closes = pd.Series([*weekly_closes.loc[weekly_closes.index < at], price])
            expected_ema = closes.ewm(span=21, adjust=False).mean().iloc[-1]
            hours = daily_gate.loc[at:at + 23*3600]
            self.assertEqual(len(hours), 24)
            self.assertTrue(hours.weekSampleTime.eq(at).all())
            self.assertTrue(hours.weekClose.eq(price).all())
            np.testing.assert_allclose(hours.weekEma21, expected_ema, rtol=0, atol=1e-8)

    def test_position_waits_for_complete_four_hour_exit_despite_hourly_and_daily_signals(self):
        hour, day = 3600, 86400
        start = START + 28*7*day
        stop = start + 3*day + 4*hour
        four = self.frames["4H"].copy()
        four.loc[start:stop, ["close", "ema21", "sma60", "sma200"]] = 100.
        four.loc[stop, "close"] = 101.
        hourly = self.frames["1H"].copy()
        hourly.loc[start+hour:stop, ["ema21", "sma60", "sma200"]] = [103., 102., 100.]
        daily = self.frames["1D"].copy()
        daily.loc[start:start+3*day, "dif"] = [10., 9., 10., 11.]
        daily["prevDif"] = daily.dif.shift()
        frames = {**self.frames, "1H": hourly, "1D": daily, "4H": four}
        clock = hour_decisions(frames, self.history).loc[start:stop].copy()
        clock["entry"] = clock.index == start
        [pending] = intervals(frames, clock, stop, start=start)
        self.assertEqual((pending["exitTime"], pending["reason"]), (None, "OPEN"))
        [closed] = intervals(frames, clock, stop+hour, start=start)
        self.assertEqual((closed["exitTime"], closed["reason"]), (stop, "A"))

    def test_white_green_entry_filters_at_hour_and_four_hour_boundaries(self):
        core = self.hourly
        hourly = self.frames["1H"]
        complete = self.frames["4H"].close
        t = START + 28*7*86400
        for stamp in range(t-3600, t+9*3600, 3600):
            close = hourly.close.loc[stamp]
            history = complete[complete.index < stamp]
            expected_white = (history.tail(59).sum() + close)/60
            expected_green = (history.tail(199).sum() + close)/200
            self.assertAlmostEqual(core.loc[stamp, "f_sma60"], expected_white)
            self.assertAlmostEqual(core.loc[stamp, "f_sma200"], expected_green)
        self.assertTrue(core.f_sma200.loc[:START+198*14400].isna().all())

    def test_four_hour_white_green_checks_only_new_complete_bars(self):
        t = START + 28*7*86400
        h = 3600
        four = self.frames["4H"].copy()
        four.loc[[t, t+4*h, t+8*h], "sma60"] = [11., 10., 11.]
        four.loc[[t, t+4*h, t+8*h], "sma200"] = 10.
        frames = {**self.frames, "4H": four}
        core = hour_decisions(frames, self.history)
        hours = core.loc[t:t+8*h].copy()
        self.assertEqual(hours.index[hours.exitD].tolist(), [t, t+8*h])
        hours["entry"] = hours.index == t+h
        for simultaneous, reason in ((False, "D"), (True, "A+D")):
            hours["exitA"] = simultaneous & (hours.index == t+8*h)
            [trade] = intervals(frames, hours, t+9*h, start=t)
            self.assertEqual((trade["exitTime"], trade["reason"]), (t+8*h, reason))
            self.assertEqual((trade["exitFacts"]["fourSma60"], trade["exitFacts"]["fourSma200"]), (11., 10.))


class ExecutionTest(unittest.TestCase):
    def test_fill_fee_funding_open_tail_and_excursion(self):
        candles = np.array([[100,106,98,103],[103,105,90,94],[96,200,1,98]],dtype=float)
        rates = pd.DataFrame(dict(fundingTime=[START*1000, (START+60)*1000, (START+120)*1000],
                                  fundingRate=[.01,.01,.01],markPrice=[100.,np.nan,96.]))
        trade = dict(entryTime=START,exitTime=START+120)
        cash, dd, missing = price_trades([trade],candles,candles,rates,end=START+180)
        self.assertEqual(missing,1)
        self.assertAlmostEqual(trade["funding"],199)
        self.assertAlmostEqual(cash,INITIAL+400+199-100*(100+96)*FEE)
        self.assertAlmostEqual(dd,3.04)
        self.assertAlmostEqual(trade["mfe"],10)
        self.assertAlmostEqual(trade["mae"],6)
        opened = dict(entryTime=START,exitTime=None)
        price_trades([opened],candles,candles,rates,end=START+180)
        self.assertIsNone(opened["exitPrice"])
        self.assertEqual(opened["valuationPrice"],98)
        self.assertAlmostEqual(opened["fees"],4)

    def test_published_fills_and_gates(self):
        index = ROOT/"web/data"
        current = json.loads((index/"current.json").read_text(encoding="utf8"))
        self.assertEqual(set(current["markets"]), {"BTCUSDT", "ETHUSDT"})
        self.assertEqual(current["manifest"], current["markets"]["BTCUSDT"])
        windows = set()
        for symbol, path in current["markets"].items():
            with self.subTest(symbol=symbol):
                windows.add(self.check_market(index/path, symbol))
        self.assertEqual(len(windows), 1)

    def check_market(self, manifest_path, symbol):
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        self.assertEqual(manifest["symbol"], symbol)
        self.assertTrue(manifest["prefixValidated"])
        self.assertEqual(manifest["end"] % 60, 0)
        for period, seconds in (("5M", 300), ("15M", 900), ("1H", 3600), ("4H", 14400), ("1D", 86400)):
            chunks = manifest["candles"][period]
            self.assertEqual(chunks[0]["start"], manifest["start"])
            self.assertEqual(chunks[-1]["end"], manifest["end"] // seconds * seconds)
            self.assertTrue(all(a["end"] == b["start"] for a,b in zip(chunks, chunks[1:])))
        versions = [(v["id"], v["versionCode"], v["name"]) for v in manifest["variants"]]
        self.assertEqual(versions, [(CORE_VARIANT, "A001", "核心")])
        for v in manifest["variants"]:
            data = json.loads((manifest_path.parent/v["file"]).read_text(encoding="utf8"))
            for source in (v, data):
                self.assertNotIn("macdEntry", source)
                self.assertEqual(source["skipYellowWhite"], "1H")
                self.assertEqual(source["weeklyFilters"], ["ema21", "sma60"])
                self.assertIs(source["fourFalling"], False)
                self.assertEqual(source["ma200Falling"], "1H")
                self.assertEqual(source["ma200Declines"], 1)
            self.assertEqual(data["symbol"], symbol)
            self.assertEqual(data["summary"], v["summary"])
            self.assertEqual(len(data["trades"]), v["summary"]["count"]+v["summary"]["openCount"])
            self.assertEqual((data["id"], data["versionCode"], data["name"]),
                             (v["id"], v["versionCode"], v["name"]))
            self.assertEqual(data["sma15Period"], 60)
            self.assertEqual(v["sma15Period"], 60)
            self.assertEqual(data["whiteGreenEntry"], ["4H", "1H"])
            self.assertEqual(v["whiteGreenEntry"], data["whiteGreenEntry"])
            equity = INITIAL
            prev_end = manifest["start"]
            for t in data["trades"]:
                self.assertNotIn("macdEntry", t["facts"])
                small = t["facts"]["smallFilter"]
                self.assertEqual(small["sampleTime"], t["entryTime"])
                self.assertLess(t["facts"]["small"][0], small["sma"])
                w,d,f,h = [t["facts"][k] for k in ("week","day","four","hour")]
                self.assertTrue(w[0]<w[1] and d[0]<d[1]<d[2] and d[3]<d[4])
                self.assertTrue(f[0]<f[1] and f[3]<f[4] and h[0]<h[2])
                self.assertLess(f[1], f[2])
                wg = t["facts"]["fourWhiteGreen"]
                self.assertAlmostEqual(wg["sma60"], f[2], places=6)
                self.assertLess(wg["sma60"], wg["sma200"])
                self.assertLess(h[1], h[2])
                gate = t["facts"]["weeklyBelow"]
                self.assertLess(gate["close"], gate["ema21"])
                self.assertLess(gate["close"], gate["sma60"])
                self.assertEqual(gate["sampleTime"], t["entryTime"]//86400*86400)
                self.assertEqual(t["facts"]["difSampleTime"], {
                    "week": t["entryTime"]//86400*86400, "day": t["entryTime"]//14400*14400})
                self.assertEqual(t["facts"]["sampleTime"], t["entryTime"])
                self.assertEqual(t["facts"]["dayPriceSampleTime"], t["entryTime"]//14400*14400)
                self.assertNotIn("fourFalling", t["facts"])
                trend = t["facts"]["ma200Falling"]
                self.assertEqual(set(trend), {"sampleTime", "sma200", "previous"})
                self.assertEqual(trend["sampleTime"], t["entryTime"])
                self.assertAlmostEqual(trend["sma200"], h[2], places=6)
                self.assertLess(trend["sma200"], trend["previous"])
                self.assertGreaterEqual(t["entryTime"],prev_end)
                self.assertEqual(t["entryTime"] % 3600, 0)
                self.assertEqual(t["entrySignalMs"],t["entryTime"]*1000-1)
                quantity=equity/t["entryPrice"]
                gross=quantity*(t["entryPrice"]-t["valuationPrice"])
                fees=quantity*(t["entryPrice"]+(t["exitPrice"] or 0))*FEE
                self.assertAlmostEqual(gross-fees+t["funding"],t["net"],places=7)
                equity+=t["net"]
                self.assertAlmostEqual(equity,t["equity"],places=7)
                prev_end=t["markedUntil"]
                if t["exitTime"]:
                    self.assertEqual(t["exitSignalMs"],t["exitTime"]*1000-1)
                    x=t["exitFacts"]
                    self.assertEqual(t["exitTime"] % 14400, 0)
                    self.assertGreater(t["exitTime"], t["entryTime"])
                    self.assertLess(t["exitTime"], manifest["end"])
                    self.assertEqual(set(x), {"fourClose", "fourEma21", "fourSma60", "fourSma200"})
                    triggers = []
                    if x["fourClose"] > x["fourEma21"]:
                        triggers.append("A")
                    if x["fourSma60"] > x["fourSma200"]:
                        triggers.append("D")
                    self.assertTrue(triggers)
                    self.assertEqual("+".join(triggers), t["reason"])
                else:
                    self.assertEqual(t["reason"], "OPEN")
                    self.assertEqual(t["markedUntil"], manifest["end"])
                    self.assertIsNone(t["exitPrice"])
            self.assertAlmostEqual(equity,data["summary"]["equity"],places=7)
        return manifest["start"], manifest["end"]


if __name__ == "__main__":
    unittest.main()

