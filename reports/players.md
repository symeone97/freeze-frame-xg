# xG per player (StatsBomb open data, non-penalty shots)

xG per shot from v1, out-of-fold. Players with at least 100 shots: 90 (men 54, women 36).

**How to read it**
- **goals − xG**: raw over- or under-performance.
- **luck band**: how far an *average* finisher with the same chances could land by luck alone (95%).
- **skill**: the shrunk estimate of real finishing ability, as extra goals per 100 shots. It is pulled towards 0 unless the record is long and consistent.
- **verdict**: whether the skill estimate's 95% interval excludes 0.

**Does finishing skill repeat?**
- Using each player's first half of shots to predict their second half: xG alone 0.25593, xG + finishing skill 0.25580 (best lambda 100, prior sd 0.10 log-odds).
  Without Lionel Andrés Messi Cuccittini the gain is +0.00002, i.e. essentially nothing.
- Split-half correlation, 90 players with 50+ shots in each half: (goals − xG) per shot 0.09, but xG per shot (quality of chances) 0.69.
- So over- or under-performing xG is mostly luck and rarely repeats. Getting into good positions (xG per shot) is a far more stable trait.

**Caveats**
- Totals cover only the matches in StatsBomb open data, not whole careers. Coverage is very uneven: it includes all of Messi's La Liga seasons with Barcelona but only a few hundred of Ronaldo's shots.
- The out-of-fold xG model was trained on other matches of the same players. Strong finishers are partly absorbed into xG, which makes their goals − xG slightly conservative (see Davis & Robberechts on xG biases).
- No player ids in the extract: players are keyed by full name.

## Men: best finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Lionel Andrés Messi Cuccittini | Barcelona, Paris Saint-Germain, Argentina | 2004–2024 | 2583 | 442 | 348.9 | +93.1 | ±30.7 | +2.6 | above avg |
| Luis Alberto Suárez Díaz | Barcelona, Uruguay, Atlético Madrid | 2014–2024 | 628 | 132 | 114.7 | +17.3 | ±16.7 | +1.2 | unclear |
| Kylian Mbappé Lottin | Paris Saint-Germain, France, AS Monaco | 2016–2024 | 294 | 55 | 44.1 | +10.9 | ±10.5 | +0.8 | unclear |
| Zlatan Ibrahimović | Paris Saint-Germain, Barcelona | 2009–2016 | 224 | 44 | 34.4 | +9.6 | ±9.4 | +0.8 | unclear |
| Samuel Eto''o Fils | Barcelona | 2004–2009 | 299 | 63 | 54.1 | +8.9 | ±11.2 | +0.7 | unclear |
| Gonzalo Gerardo Higuaín | Napoli, Real Madrid, Juventus | 2007–2018 | 196 | 35 | 26.4 | +8.6 | ±8.5 | +0.7 | unclear |
| Sergio Leonel Agüero del Castillo | Manchester City, Atlético Madrid, Argentina | 2007–2018 | 141 | 27 | 18.9 | +8.1 | ±7.3 | +0.7 | unclear |
| Gareth Frank Bale | Real Madrid, Wales | 2013–2022 | 121 | 23 | 14.3 | +8.7 | ±6.2 | +0.7 | unclear |
| Ousmane Dembélé | Barcelona, Rennes, France | 2015–2024 | 176 | 27 | 18.5 | +8.5 | ±7.3 | +0.6 | unclear |
| Alexis Alejandro Sánchez Sánchez | Barcelona, Arsenal, Chile | 2011–2024 | 239 | 42 | 34.9 | +7.1 | ±9.5 | +0.6 | unclear |
| Thierry Henry | Arsenal, Barcelona | 2003–2010 | 352 | 56 | 49.0 | +7.0 | ±11.0 | +0.5 | unclear |
| Ivan Rakitić | Barcelona, Croatia, Sevilla | 2011–2020 | 227 | 27 | 18.7 | +8.3 | ±7.4 | +0.5 | unclear |
| Rubén Castro Martín | Real Betis | 2012–2017 | 118 | 23 | 18.1 | +4.9 | ±6.6 | +0.4 | unclear |
| Karim Benzema | Real Madrid, France | 2009–2021 | 167 | 34 | 29.7 | +4.3 | ±8.5 | +0.4 | unclear |
| Pedro Eliezer Rodríguez Ledesma | Barcelona, Chelsea | 2008–2016 | 317 | 56 | 51.2 | +4.8 | ±11.1 | +0.4 | unclear |

## Men: weakest finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Martin Braithwaite Christensen | Toulouse, Barcelona, Denmark | 2015–2022 | 164 | 14 | 23.9 | -9.9 | ±7.9 | -0.8 | unclear |
| Michy Batshuayi Tunga | Olympique de Marseille, Marseille, Belgium | 2015–2022 | 138 | 17 | 22.6 | -5.6 | ±7.6 | -0.5 | unclear |
| Aleksandar Mitrović | Newcastle United, Serbia | 2015–2024 | 114 | 10 | 15.8 | -5.8 | ±6.5 | -0.5 | unclear |
| Andrés Iniesta Luján | Barcelona, Spain | 2004–2018 | 370 | 24 | 32.2 | -8.2 | ±9.5 | -0.4 | unclear |
| Romelu Lukaku Menama | Everton, Belgium | 2015–2024 | 156 | 24 | 27.3 | -3.3 | ±8.1 | -0.3 | unclear |
| Odion Jude Ighalo | Watford, Nigeria, Granada | 2013–2018 | 117 | 16 | 19.1 | -3.1 | ±7.0 | -0.3 | unclear |
| Álvaro Vázquez García | Kerala Blasters, Getafe, Espanyol | 2012–2022 | 123 | 13 | 16.7 | -3.7 | ±6.2 | -0.3 | unclear |
| Gerard Piqué Bernabéu | Barcelona, Spain | 2008–2021 | 190 | 25 | 28.1 | -3.1 | ±8.7 | -0.3 | unclear |
| Fabio Quagliarella | Sampdoria, Torino | 2015–2016 | 100 | 7 | 10.7 | -3.7 | ±5.4 | -0.3 | unclear |
| Cristiano Ronaldo dos Santos Aveiro | Real Madrid, Portugal, Manchester United | 2003–2024 | 390 | 41 | 44.6 | -3.6 | ±11.1 | -0.2 | unclear |

## Men: best chances per shot (xG per shot)

| player | teams | shots | xG per shot | goals | xG |
|---|---|---|---|---|---|
| Edinson Roberto Cavani Gómez | Paris Saint-Germain, Uruguay | 104 | 0.191 | 22 | 19.9 |
| Luis Alberto Suárez Díaz | Barcelona, Uruguay, Atlético Madrid | 628 | 0.183 | 132 | 114.7 |
| Samuel Eto''o Fils | Barcelona | 299 | 0.181 | 63 | 54.1 |
| Karim Benzema | Real Madrid, France | 167 | 0.178 | 34 | 29.7 |
| Romelu Lukaku Menama | Everton, Belgium | 156 | 0.175 | 24 | 27.3 |
| Neymar da Silva Santos Junior | Barcelona, Paris Saint-Germain, Brazil | 451 | 0.173 | 77 | 78.0 |
| Jamie Vardy | Leicester City, England | 115 | 0.172 | 19 | 19.7 |
| Michy Batshuayi Tunga | Olympique de Marseille, Marseille, Belgium | 138 | 0.164 | 17 | 22.6 |
| Odion Jude Ighalo | Watford, Nigeria, Granada | 117 | 0.163 | 16 | 19.1 |
| Pedro Eliezer Rodríguez Ledesma | Barcelona, Chelsea | 317 | 0.161 | 56 | 51.2 |

## Women: best finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Lauren James | Chelsea FCW, Manchester United, England Women's | 2019–2025 | 134 | 26 | 14.4 | +11.6 | ±6.4 | +0.9 | unclear |
| Vivianne Miedema | Arsenal WFC, Netherlands Women's | 2018–2025 | 325 | 61 | 53.5 | +7.5 | ±11.7 | +0.6 | unclear |
| Bethany Mead | Arsenal WFC, England Women's | 2018–2025 | 170 | 29 | 21.4 | +7.6 | ±7.7 | +0.6 | unclear |
| Francesca Kirby | Chelsea FCW, England Women's | 2018–2024 | 139 | 27 | 21.5 | +5.5 | ±7.7 | +0.5 | unclear |
| Alexandra Popp | VfL Wolfsburg WFC, Germany Women's | 2019–2024 | 106 | 18 | 12.0 | +6.0 | ±5.9 | +0.5 | unclear |
| Caroline Graham Hansen | Barcelona WFC, Norway Women's | 2019–2025 | 134 | 22 | 16.8 | +5.2 | ±6.4 | +0.4 | unclear |
| Jordan Nobbs | Arsenal WFC, Aston Villa W | 2018–2024 | 119 | 20 | 15.9 | +4.1 | ±6.6 | +0.3 | unclear |
| So-Yun Ji | Chelsea FCW, Korea Republic Women's | 2018–2023 | 119 | 14 | 7.9 | +6.1 | ±5.1 | +0.3 | unclear |
| Lauren Hemp | Manchester City WFC, England Women's | 2018–2025 | 173 | 29 | 25.1 | +3.9 | ±8.0 | +0.3 | unclear |
| Ellen White | Manchester City WFC, England Women's, Birmingham City WFC | 2018–2022 | 151 | 30 | 27.3 | +2.7 | ±8.5 | +0.3 | unclear |
| Jill Roord | Arsenal WFC, Netherlands Women's, Manchester City WFC | 2019–2025 | 126 | 21 | 17.9 | +3.1 | ±6.7 | +0.3 | unclear |
| Caroline Weir | Manchester City WFC, Real Madrid CF W, Scotland W | 2018–2023 | 118 | 16 | 12.6 | +3.4 | ±5.9 | +0.2 | unclear |
| Georgia Stanway | Manchester City WFC, England Women's, Bayern München W | 2018–2025 | 235 | 27 | 22.9 | +4.1 | ±7.8 | +0.2 | unclear |
| Katie McCabe | Arsenal WFC, Republic of Ireland Women's | 2018–2024 | 110 | 13 | 8.9 | +4.1 | ±5.1 | +0.2 | unclear |
| Samantha May Kerr | Chelsea FCW, Chicago Red Stars, Australia Women's | 2018–2023 | 198 | 39 | 36.8 | +2.2 | ±9.7 | +0.2 | unclear |

## Women: weakest finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Emma Stina Blackstenius | Sweden Women's, Arsenal WFC | 2019–2025 | 107 | 14 | 20.7 | -6.7 | ±7.4 | -0.8 | unclear |
| Alexandra Morgan Carrasco | San Diego Wave, United States Women's, Orlando Pride | 2018–2023 | 114 | 11 | 14.0 | -3.0 | ±6.5 | -0.3 | unclear |
| Martha Thomas | West Ham United LFC, Tottenham Hotspur Women | 2019–2024 | 122 | 15 | 16.8 | -1.8 | ±6.9 | -0.2 | unclear |
| Valentina Giacinti | AS Roma W, Italy Women's | 2019–2024 | 104 | 12 | 13.4 | -1.4 | ±6.2 | -0.1 | unclear |
| Hayley Emma Raso | Real Madrid CF W, Everton LFC, Portland Thorns | 2018–2024 | 102 | 14 | 14.7 | -0.7 | ±6.2 | -0.1 | unclear |
| Manuela Giugliano | AS Roma W, Italy Women's | 2019–2025 | 101 | 8 | 8.6 | -0.6 | ±5.2 | -0.0 | unclear |
| Ebony Salmon | Bristol City WFC, Houston Dash, Aston Villa W | 2019–2024 | 137 | 14 | 14.0 | -0.0 | ±6.3 | -0.0 | unclear |
| Erin Cuthbert | Chelsea FCW, Scotland W | 2018–2024 | 163 | 15 | 15.0 | +0.0 | ±6.6 | +0.0 | unclear |
| Rachel Daly | Aston Villa W, Houston Dash, England Women's | 2018–2024 | 102 | 12 | 11.9 | +0.1 | ±5.8 | +0.0 | unclear |
| Pernille Mosegaard Harder | Chelsea FCW, Bayern München W, Denmark Women's | 2020–2025 | 128 | 18 | 17.5 | +0.5 | ±6.6 | +0.0 | unclear |

## Women: best chances per shot (xG per shot)

| player | teams | shots | xG per shot | goals | xG |
|---|---|---|---|---|---|
| Emma Stina Blackstenius | Sweden Women's, Arsenal WFC | 107 | 0.194 | 14 | 20.7 |
| Nikita Parris | Manchester City WFC, Manchester United W, England Women's | 114 | 0.19 | 23 | 21.7 |
| Samantha May Kerr | Chelsea FCW, Chicago Red Stars, Australia Women's | 198 | 0.186 | 39 | 36.8 |
| Ellen White | Manchester City WFC, England Women's, Birmingham City WFC | 151 | 0.181 | 30 | 27.3 |
| Bethany England | Chelsea FCW, Tottenham Hotspur Women, England Women's | 198 | 0.169 | 34 | 33.5 |
| Vivianne Miedema | Arsenal WFC, Netherlands Women's | 325 | 0.165 | 61 | 53.5 |
| Alessia Russo | Arsenal WFC, England Women's, Manchester United | 141 | 0.158 | 23 | 22.3 |
| Francesca Kirby | Chelsea FCW, England Women's | 139 | 0.154 | 27 | 21.5 |
| Lauren Hemp | Manchester City WFC, England Women's | 173 | 0.145 | 29 | 25.1 |
| Hayley Emma Raso | Real Madrid CF W, Everton LFC, Portland Thorns | 102 | 0.144 | 14 | 14.7 |
