# Robustness: grouped 5-fold cross-validation (v1 vs StatsBomb xG)

All 99,746 non-penalty shots get an out-of-fold prediction. Gain = StatsBomb log loss minus v1 log loss (positive = v1 better), 95% match-bootstrap CI.

## Per fold

| fold | shots | v1 | StatsBomb | baseline | gain | 95% CI |
|---|---|---|---|---|---|---|
| 0 | 20,296 | 0.2630 | 0.2667 | 0.2960 | +0.0038 | +0.0014 to +0.0063 |
| 1 | 20,304 | 0.2602 | 0.2638 | 0.2934 | +0.0037 | +0.0013 to +0.0060 |
| 2 | 19,852 | 0.2654 | 0.2692 | 0.3001 | +0.0037 | +0.0016 to +0.0060 |
| 3 | 19,586 | 0.2590 | 0.2646 | 0.2927 | +0.0056 | +0.0024 to +0.0089 |
| 4 | 19,708 | 0.2593 | 0.2656 | 0.2935 | +0.0063 | +0.0035 to +0.0093 |
| **all** | 99,746 | 0.2614 | 0.2660 | 0.2952 | +0.0046 | +0.0035 to +0.0058 |

Per-fold gain: mean +0.0046, sd 0.0013, range +0.0037 to +0.0063.

## Calibration vs ranking

StatsBomb's public xG predicts slightly too few goals. To separate that from ranking quality, StatsBomb xG is recalibrated out-of-fold (a·logit + b, fitted on the training folds) and compared again.

| | log loss | AUC |
|---|---|---|
| v1 | 0.2614 | 0.8138 |
| StatsBomb xG | 0.2660 | 0.8048 |
| StatsBomb xG, recalibrated | 0.2658 | 0.8048 |

v1 gain over recalibrated StatsBomb: +0.0044 (+0.0033 to +0.0056).

## Subgroups

Gain vs StatsBomb as published, and vs StatsBomb recalibrated.

| group | value | shots | goal rate | mean v1 | mean SB | gain | 95% CI | verdict | gain vs recal. | 95% CI | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gender | female | 33,924 | 0.105 | 0.104 | 0.100 | +0.0069 | +0.0045 to +0.0095 | v1 better | +0.0068 | +0.0044 to +0.0093 | v1 better |
| gender | male | 65,822 | 0.101 | 0.101 | 0.095 | +0.0034 | +0.0021 to +0.0047 | v1 better | +0.0031 | +0.0019 to +0.0044 | v1 better |
| era | 2000-2015 | 47,128 | 0.101 | 0.101 | 0.094 | +0.0035 | +0.0020 to +0.0050 | v1 better | +0.0032 | +0.0017 to +0.0046 | v1 better |
| era | 2016 onwards | 51,420 | 0.105 | 0.104 | 0.099 | +0.0057 | +0.0039 to +0.0075 | v1 better | +0.0055 | +0.0038 to +0.0073 | v1 better |
| era | before 2000 | 1,198 | 0.087 | 0.089 | 0.084 | +0.0014 | -0.0062 to +0.0084 | no clear difference | +0.0013 | -0.0058 to +0.0080 | no clear difference |
| shot type | Free Kick | 4,449 | 0.067 | 0.064 | 0.040 | +0.0164 | +0.0087 to +0.0242 | v1 better | +0.0145 | +0.0071 to +0.0219 | v1 better |
| shot type | Open Play | 95,261 | 0.104 | 0.104 | 0.099 | +0.0027 | +0.0018 to +0.0036 | v1 better | +0.0025 | +0.0016 to +0.0034 | v1 better |
| body part | foot/other | 83,710 | 0.101 | 0.100 | 0.093 | +0.0056 | +0.0043 to +0.0070 | v1 better | +0.0052 | +0.0039 to +0.0066 | v1 better |
| body part | header | 16,036 | 0.112 | 0.114 | 0.114 | -0.0007 | -0.0028 to +0.0013 | no clear difference | -0.0001 | -0.0023 to +0.0019 | no clear difference |
| situation | From Corner | 16,426 | 0.089 | 0.090 | 0.093 | +0.0085 | +0.0039 to +0.0130 | v1 better | +0.0091 | +0.0046 to +0.0135 | v1 better |
| situation | From Counter | 4,711 | 0.155 | 0.156 | 0.146 | +0.0080 | +0.0033 to +0.0132 | v1 better | +0.0076 | +0.0031 to +0.0126 | v1 better |
| situation | From Free Kick | 19,623 | 0.095 | 0.095 | 0.084 | +0.0055 | +0.0029 to +0.0077 | v1 better | +0.0048 | +0.0023 to +0.0070 | v1 better |
| situation | From Throw In | 18,266 | 0.095 | 0.094 | 0.091 | +0.0026 | +0.0007 to +0.0047 | v1 better | +0.0025 | +0.0006 to +0.0046 | v1 better |
| situation | Other | 7,024 | 0.110 | 0.108 | 0.101 | +0.0037 | -0.0003 to +0.0073 | no clear difference | +0.0032 | -0.0006 to +0.0068 | no clear difference |
| situation | Regular Play | 33,696 | 0.109 | 0.109 | 0.100 | +0.0030 | +0.0016 to +0.0046 | v1 better | +0.0026 | +0.0012 to +0.0040 | v1 better |
| competition | 1. Bundesliga | 1,738 | 0.106 | 0.108 | 0.102 | -0.0030 | -0.0090 to +0.0025 | no clear difference | -0.0031 | -0.0090 to +0.0027 | no clear difference |
| competition | African Cup of Nations | 1,162 | 0.084 | 0.093 | 0.087 | +0.0093 | -0.0003 to +0.0193 | no clear difference | +0.0098 | +0.0005 to +0.0192 | v1 better |
| competition | Champions League | 561 | 0.091 | 0.089 | 0.085 | +0.0002 | -0.0109 to +0.0124 | no clear difference | -0.0002 | -0.0112 to +0.0115 | no clear difference |
| competition | Copa America | 741 | 0.085 | 0.092 | 0.089 | +0.0012 | -0.0067 to +0.0086 | no clear difference | +0.0017 | -0.0059 to +0.0090 | no clear difference |
| competition | FA Women's Super League | 11,711 | 0.111 | 0.110 | 0.105 | +0.0073 | +0.0030 to +0.0115 | v1 better | +0.0071 | +0.0030 to +0.0113 | v1 better |
| competition | FIFA World Cup | 3,770 | 0.093 | 0.096 | 0.093 | +0.0036 | -0.0005 to +0.0080 | no clear difference | +0.0038 | -0.0003 to +0.0083 | no clear difference |
| competition | Frauen Bundesliga | 3,266 | 0.116 | 0.107 | 0.105 | +0.0151 | +0.0048 to +0.0278 | v1 better | +0.0145 | +0.0042 to +0.0273 | v1 better |
| competition | Indian Super league | 3,053 | 0.103 | 0.093 | 0.089 | +0.0094 | +0.0013 to +0.0188 | v1 better | +0.0086 | +0.0004 to +0.0178 | v1 better |
| competition | La Liga | 20,936 | 0.118 | 0.113 | 0.103 | +0.0043 | +0.0022 to +0.0062 | v1 better | +0.0034 | +0.0013 to +0.0052 | v1 better |
| competition | Liga F | 6,114 | 0.115 | 0.104 | 0.100 | +0.0100 | +0.0041 to +0.0166 | v1 better | +0.0091 | +0.0033 to +0.0158 | v1 better |
| competition | Ligue 1 | 10,235 | 0.100 | 0.102 | 0.095 | +0.0052 | +0.0020 to +0.0085 | v1 better | +0.0050 | +0.0020 to +0.0081 | v1 better |
| competition | NWSL | 4,524 | 0.088 | 0.104 | 0.099 | -0.0002 | -0.0055 to +0.0057 | no clear difference | +0.0010 | -0.0042 to +0.0071 | no clear difference |
| competition | Premier League | 10,735 | 0.093 | 0.097 | 0.092 | +0.0009 | -0.0021 to +0.0043 | no clear difference | +0.0010 | -0.0019 to +0.0043 | no clear difference |
| competition | Serie A | 9,912 | 0.087 | 0.089 | 0.084 | +0.0027 | -0.0001 to +0.0057 | no clear difference | +0.0026 | -0.0001 to +0.0056 | no clear difference |
| competition | Serie A Women | 3,687 | 0.096 | 0.092 | 0.090 | +0.0003 | -0.0038 to +0.0047 | no clear difference | +0.0001 | -0.0039 to +0.0045 | no clear difference |
| competition | UEFA Euro | 2,538 | 0.087 | 0.096 | 0.091 | -0.0022 | -0.0063 to +0.0020 | no clear difference | -0.0015 | -0.0058 to +0.0028 | no clear difference |
| competition | UEFA Women's Euro | 1,733 | 0.103 | 0.100 | 0.098 | +0.0030 | -0.0028 to +0.0089 | no clear difference | +0.0028 | -0.0031 to +0.0088 | no clear difference |
| competition | Women's World Cup | 2,889 | 0.089 | 0.095 | 0.091 | +0.0115 | +0.0040 to +0.0216 | v1 better | +0.0119 | +0.0042 to +0.0216 | v1 better |
| competition | other (small) | 441 | 0.084 | 0.085 | 0.085 | +0.0063 | -0.0058 to +0.0201 | no clear difference | +0.0066 | -0.0052 to +0.0188 | no clear difference |
