# swing-bot
Daily-bar trend following on 11 liquid ETFs: Donchian20 breakout + EMA200 filter + step-trail 2R, no time exit.
Built from the live intraday bots findings: the step-trail needs DAYS to work, not hours.
Backtest 15y / 1176 trades: 11/12 symbols positive, mean +0.35R per trade.
Paper only.

## Fix log


**2026-12-04: a stop never fills better than the bar's open.** Daily bars gap overnight, so this matters here: 7 of the first 25 stop exits opened beyond the stop, booked $266 better than possible in total. Replaying two years on the 11 ETFs, 47 of 144 exits change (33%) and each ETF ends 0.3 to 5.5 points lower.

Trading rules are unchanged. Accounts were not reset and history was not rewritten: results recorded **before** 2026-12-04 carry this assumption, so judge the strategy on what follows.
