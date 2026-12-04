# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mgigin/makefun-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/mgigin/makefun-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Ranks Roblox games under 25,000 visits by their chance of breaking out past
100,000 visits, from an offline snapshot.

Method: an ensemble of two models — a mechanistic projection (robust
log-linear trend fit with growth decay, launch/spike/late-riser mixtures, and
a staying-power proxy from favorites share and session length) and a logistic
regression over 23 trajectory features. A market-wide drift estimate from
established games classifies the week (none/quiet/normal/viral), gates empty
output on dead weeks, and sets the breakout-count range used to pick the
expected-points-optimal list length. Validated leave-one-snapshot-out at
84/100 expected points across the 12 practice snapshots.

Pure Python 3 standard library, deterministic. Reads `*.in` snapshots from
`MAKEFUN_INPUT_DIR` and writes ranked ids to `MAKEFUN_OUTPUT_DIR`.
