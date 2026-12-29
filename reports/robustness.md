# Robustness: grouped 5-fold cross-validation (v1 vs StatsBomb xG)

All 99,713 shots (no penalties, no direct corners) get an out-of-fold prediction. Gain = StatsBomb log loss minus v1 log loss (positive = v1 better), 95% match-bootstrap CI.

## Per fold

| fold | shots | v1 | StatsBomb | baseline | gain | 95% CI |
|---|---|---|---|---|---|---|
| 0 | 20,292 | 0.2630 | 0.2659 | 0.2956 | +0.0030 | +0.0010 to +0.0052 |
| 1 | 20,299 | 0.2603 | 0.2631 | 0.2930 | +0.0028 | +0.0008 to +0.0046 |
| 2 | 19,848 | 0.2650 | 0.2683 | 0.2998 | +0.0033 | +0.0013 to +0.0054 |
| 3 | 19,577 | 0.2588 | 0.2621 | 0.2915 | +0.0033 | +0.0009 to +0.0056 |
| 4 | 19,697 | 0.2583 | 0.2632 | 0.2923 | +0.0049 | +0.0028 to +0.0071 |
| **all** | 99,713 | 0.2611 | 0.2645 | 0.2944 | +0.0035 | +0.0025 to +0.0044 |

Per-fold gain: mean +0.0035, sd 0.0008, range +0.0028 to +0.0049.

## Calibration vs ranking

StatsBomb's public xG predicts slightly too few goals. To separate that from ranking quality, StatsBomb xG is recalibrated out-of-fold (a·logit + b, fitted on the training folds) and compared again.

| | log loss | AUC |
|---|---|---|
| v1 | 0.2611 | 0.8135 |
| StatsBomb xG | 0.2645 | 0.8062 |
| StatsBomb xG, recalibrated | 0.2643 | 0.8062 |

v1 gain over recalibrated StatsBomb: +0.0032 (+0.0023 to +0.0041).

## Subgroups

Gain vs StatsBomb as published, and vs StatsBomb recalibrated.

| group | value | shots | goal rate | mean v1 | mean SB | gain | 95% CI | verdict | gain vs recal. | 95% CI | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gender | female | 33,910 | 0.105 | 0.104 | 0.100 | +0.0038 | +0.0020 to +0.0055 | v1 better | +0.0037 | +0.0019 to +0.0054 | v1 better |
| gender | male | 65,803 | 0.101 | 0.101 | 0.095 | +0.0033 | +0.0021 to +0.0044 | v1 better | +0.0030 | +0.0019 to +0.0041 | v1 better |
| era | 2000-2015 | 47,118 | 0.101 | 0.101 | 0.094 | +0.0034 | +0.0019 to +0.0047 | v1 better | +0.0030 | +0.0016 to +0.0043 | v1 better |
| era | 2016 onwards | 51,397 | 0.104 | 0.104 | 0.099 | +0.0036 | +0.0023 to +0.0050 | v1 better | +0.0035 | +0.0022 to +0.0049 | v1 better |
| era | before 2000 | 1,198 | 0.087 | 0.089 | 0.084 | +0.0000 | -0.0075 to +0.0072 | no clear difference | -0.0002 | -0.0071 to +0.0067 | no clear difference |
| shot type | Free Kick | 4,449 | 0.067 | 0.063 | 0.040 | +0.0165 | +0.0089 to +0.0241 | v1 better | +0.0152 | +0.0078 to +0.0225 | v1 better |
| shot type | Open Play | 95,261 | 0.104 | 0.104 | 0.099 | +0.0028 | +0.0020 to +0.0037 | v1 better | +0.0027 | +0.0018 to +0.0036 | v1 better |
| body part | foot/other | 83,677 | 0.101 | 0.100 | 0.093 | +0.0042 | +0.0032 to +0.0052 | v1 better | +0.0038 | +0.0028 to +0.0049 | v1 better |
| body part | header | 16,036 | 0.112 | 0.114 | 0.114 | -0.0005 | -0.0026 to +0.0016 | no clear difference | -0.0001 | -0.0022 to +0.0020 | no clear difference |
| situation | From Corner | 16,393 | 0.088 | 0.090 | 0.093 | +0.0004 | -0.0016 to +0.0024 | no clear difference | +0.0010 | -0.0011 to +0.0030 | no clear difference |
| situation | From Counter | 4,711 | 0.155 | 0.155 | 0.146 | +0.0085 | +0.0036 to +0.0136 | v1 better | +0.0082 | +0.0036 to +0.0131 | v1 better |
| situation | From Free Kick | 19,623 | 0.095 | 0.094 | 0.084 | +0.0057 | +0.0032 to +0.0080 | v1 better | +0.0051 | +0.0027 to +0.0074 | v1 better |
| situation | From Throw In | 18,266 | 0.095 | 0.094 | 0.091 | +0.0029 | +0.0009 to +0.0050 | v1 better | +0.0028 | +0.0008 to +0.0049 | v1 better |
| situation | Other | 7,024 | 0.110 | 0.108 | 0.101 | +0.0030 | -0.0009 to +0.0068 | no clear difference | +0.0025 | -0.0013 to +0.0062 | no clear difference |
| situation | Regular Play | 33,696 | 0.109 | 0.109 | 0.100 | +0.0033 | +0.0019 to +0.0048 | v1 better | +0.0029 | +0.0015 to +0.0043 | v1 better |
| competition | 1. Bundesliga | 1,736 | 0.106 | 0.108 | 0.102 | -0.0032 | -0.0089 to +0.0025 | no clear difference | -0.0032 | -0.0087 to +0.0026 | no clear difference |
| competition | African Cup of Nations | 1,162 | 0.084 | 0.094 | 0.087 | +0.0079 | -0.0008 to +0.0176 | no clear difference | +0.0085 | -0.0000 to +0.0180 | no clear difference |
| competition | Champions League | 561 | 0.091 | 0.089 | 0.085 | -0.0003 | -0.0116 to +0.0121 | no clear difference | -0.0009 | -0.0117 to +0.0109 | no clear difference |
| competition | Copa America | 741 | 0.085 | 0.092 | 0.089 | +0.0037 | -0.0038 to +0.0108 | no clear difference | +0.0042 | -0.0029 to +0.0112 | no clear difference |
| competition | FA Women's Super League | 11,707 | 0.111 | 0.110 | 0.105 | +0.0042 | +0.0007 to +0.0075 | v1 better | +0.0041 | +0.0007 to +0.0074 | v1 better |
| competition | FIFA World Cup | 3,768 | 0.093 | 0.096 | 0.093 | +0.0041 | +0.0001 to +0.0084 | v1 better | +0.0043 | +0.0001 to +0.0085 | v1 better |
| competition | Frauen Bundesliga | 3,262 | 0.115 | 0.107 | 0.106 | +0.0063 | +0.0000 to +0.0132 | v1 better | +0.0058 | -0.0006 to +0.0128 | no clear difference |
| competition | Indian Super league | 3,050 | 0.103 | 0.092 | 0.089 | +0.0045 | -0.0006 to +0.0102 | no clear difference | +0.0040 | -0.0010 to +0.0098 | no clear difference |
| competition | La Liga | 20,934 | 0.118 | 0.113 | 0.103 | +0.0046 | +0.0025 to +0.0066 | v1 better | +0.0037 | +0.0017 to +0.0054 | v1 better |
| competition | Liga F | 6,112 | 0.114 | 0.104 | 0.100 | +0.0078 | +0.0037 to +0.0120 | v1 better | +0.0069 | +0.0030 to +0.0110 | v1 better |
| competition | Ligue 1 | 10,232 | 0.100 | 0.102 | 0.095 | +0.0051 | +0.0023 to +0.0080 | v1 better | +0.0049 | +0.0022 to +0.0076 | v1 better |
| competition | NWSL | 4,522 | 0.087 | 0.104 | 0.099 | -0.0022 | -0.0065 to +0.0023 | no clear difference | -0.0010 | -0.0052 to +0.0035 | no clear difference |
| competition | Premier League | 10,734 | 0.093 | 0.097 | 0.092 | +0.0006 | -0.0021 to +0.0033 | no clear difference | +0.0007 | -0.0020 to +0.0034 | no clear difference |
| competition | Serie A | 9,910 | 0.087 | 0.089 | 0.084 | +0.0024 | +0.0001 to +0.0050 | v1 better | +0.0023 | -0.0001 to +0.0049 | no clear difference |
| competition | Serie A Women | 3,687 | 0.096 | 0.092 | 0.090 | -0.0002 | -0.0046 to +0.0043 | no clear difference | -0.0005 | -0.0050 to +0.0040 | no clear difference |
| competition | UEFA Euro | 2,534 | 0.087 | 0.095 | 0.091 | -0.0007 | -0.0050 to +0.0035 | no clear difference | -0.0001 | -0.0046 to +0.0041 | no clear difference |
| competition | UEFA Women's Euro | 1,733 | 0.103 | 0.100 | 0.098 | +0.0019 | -0.0035 to +0.0077 | no clear difference | +0.0016 | -0.0040 to +0.0073 | no clear difference |
| competition | Women's World Cup | 2,887 | 0.088 | 0.095 | 0.091 | +0.0064 | +0.0016 to +0.0116 | v1 better | +0.0067 | +0.0019 to +0.0116 | v1 better |
| competition | other (small) | 441 | 0.084 | 0.085 | 0.085 | +0.0052 | -0.0074 to +0.0203 | no clear difference | +0.0053 | -0.0070 to +0.0194 | no clear difference |
