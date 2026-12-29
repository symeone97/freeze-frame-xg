# xG per player (StatsBomb open data, non-penalty shots)

xG per shot from v1, out-of-fold. Players with at least 100 shots: 90 (men 54, women 36).

**How to read it**
- **goals − xG**: raw over- or under-performance.
- **luck band**: how far an *average* finisher with the same chances could land by luck alone (95%).
- **skill**: the shrunk estimate of real finishing ability, as extra goals per 100 shots. It is pulled towards 0 unless the record is long and consistent.
- **verdict**: whether the skill estimate's 95% interval excludes 0.

**Does finishing skill repeat?**
- Using each player's first half of shots to predict their second half: xG alone 0.25573, xG + finishing skill 0.25560 (best lambda 100, prior sd 0.10 log-odds).
  Without Lionel Andrés Messi Cuccittini the gain is +0.00002, i.e. essentially nothing.
- Split-half correlation, 90 players with 50+ shots in each half: (goals − xG) per shot 0.08, but xG per shot (quality of chances) 0.69.
- So over- or under-performing xG is mostly luck and rarely repeats. Getting into good positions (xG per shot) is a far more stable trait.

**Caveats**
- Totals cover only the matches in StatsBomb open data, not whole careers. Coverage is very uneven: it includes all of Messi's La Liga seasons with Barcelona but only a few hundred of Ronaldo's shots.
- The out-of-fold xG model was trained on other matches of the same players. Strong finishers are partly absorbed into xG, which makes their goals − xG slightly conservative (see Davis & Robberechts on xG biases).
- No player ids in the extract: players are keyed by full name.

## Men: best finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Lionel Andrés Messi Cuccittini | Barcelona, Paris Saint-Germain, Argentina | 2004–2024 | 2583 | 442 | 348.9 | +93.1 | ±30.7 | +2.6 | above avg |
| Luis Alberto Suárez Díaz | Barcelona, Uruguay, Atlético Madrid | 2014–2024 | 628 | 132 | 115.2 | +16.8 | ±16.7 | +1.1 | unclear |
| Kylian Mbappé Lottin | Paris Saint-Germain, France, AS Monaco | 2016–2024 | 294 | 55 | 44.3 | +10.7 | ±10.5 | +0.8 | unclear |
| Zlatan Ibrahimović | Paris Saint-Germain, Barcelona | 2009–2016 | 224 | 44 | 34.5 | +9.5 | ±9.4 | +0.8 | unclear |
| Samuel Eto''o Fils | Barcelona | 2004–2009 | 299 | 63 | 53.8 | +9.2 | ±11.2 | +0.8 | unclear |
| Gonzalo Gerardo Higuaín | Napoli, Real Madrid, Juventus | 2007–2018 | 196 | 35 | 26.1 | +8.9 | ±8.5 | +0.7 | unclear |
| Sergio Leonel Agüero del Castillo | Manchester City, Atlético Madrid, Argentina | 2007–2018 | 141 | 27 | 19.0 | +8.0 | ±7.3 | +0.7 | unclear |
| Gareth Frank Bale | Real Madrid, Wales | 2013–2022 | 121 | 23 | 14.1 | +8.9 | ±6.2 | +0.7 | unclear |
| Ousmane Dembélé | Barcelona, Rennes, France | 2015–2024 | 176 | 27 | 18.5 | +8.5 | ±7.3 | +0.6 | unclear |
| Alexis Alejandro Sánchez Sánchez | Barcelona, Arsenal, Chile | 2011–2024 | 239 | 42 | 35.0 | +7.0 | ±9.5 | +0.6 | unclear |
| Ivan Rakitić | Barcelona, Croatia, Sevilla | 2011–2020 | 227 | 27 | 18.5 | +8.5 | ±7.4 | +0.5 | unclear |
| Thierry Henry | Arsenal, Barcelona | 2003–2010 | 352 | 56 | 49.1 | +6.9 | ±10.9 | +0.5 | unclear |
| Rubén Castro Martín | Real Betis | 2012–2017 | 118 | 23 | 17.8 | +5.2 | ±6.6 | +0.5 | unclear |
| Karim Benzema | Real Madrid, France | 2009–2021 | 167 | 34 | 29.5 | +4.5 | ±8.5 | +0.4 | unclear |
| Bojan Krkíc Pérez | Barcelona, Stoke City | 2007–2016 | 136 | 24 | 19.4 | +4.6 | ±6.9 | +0.4 | unclear |

## Men: weakest finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Martin Braithwaite Christensen | Toulouse, Barcelona, Denmark | 2015–2022 | 164 | 14 | 24.0 | -10.0 | ±7.9 | -0.8 | unclear |
| Michy Batshuayi Tunga | Olympique de Marseille, Marseille, Belgium | 2015–2022 | 138 | 17 | 22.6 | -5.6 | ±7.6 | -0.5 | unclear |
| Aleksandar Mitrović | Newcastle United, Serbia | 2015–2024 | 114 | 10 | 15.8 | -5.8 | ±6.5 | -0.5 | unclear |
| Andrés Iniesta Luján | Barcelona, Spain | 2004–2018 | 370 | 24 | 32.3 | -8.3 | ±9.5 | -0.4 | unclear |
| Odion Jude Ighalo | Watford, Nigeria, Granada | 2013–2018 | 117 | 16 | 19.2 | -3.2 | ±7.0 | -0.3 | unclear |
| Álvaro Vázquez García | Kerala Blasters, Getafe, Espanyol | 2012–2022 | 123 | 13 | 16.8 | -3.8 | ±6.3 | -0.3 | unclear |
| Romelu Lukaku Menama | Everton, Belgium | 2015–2024 | 156 | 24 | 26.9 | -2.9 | ±8.1 | -0.3 | unclear |
| Gerard Piqué Bernabéu | Barcelona, Spain | 2008–2021 | 190 | 25 | 28.0 | -3.0 | ±8.7 | -0.3 | unclear |
| Fabio Quagliarella | Sampdoria, Torino | 2015–2016 | 100 | 7 | 10.6 | -3.6 | ±5.4 | -0.3 | unclear |
| Cristiano Ronaldo dos Santos Aveiro | Real Madrid, Portugal, Manchester United | 2003–2024 | 390 | 41 | 44.5 | -3.5 | ±11.0 | -0.2 | unclear |

## Men: best chances per shot (xG per shot)

| player | teams | shots | xG per shot | goals | xG |
|---|---|---|---|---|---|
| Edinson Roberto Cavani Gómez | Paris Saint-Germain, Uruguay | 104 | 0.191 | 22 | 19.9 |
| Luis Alberto Suárez Díaz | Barcelona, Uruguay, Atlético Madrid | 628 | 0.183 | 132 | 115.2 |
| Samuel Eto''o Fils | Barcelona | 299 | 0.18 | 63 | 53.8 |
| Karim Benzema | Real Madrid, France | 167 | 0.177 | 34 | 29.5 |
| Neymar da Silva Santos Junior | Barcelona, Paris Saint-Germain, Brazil | 450 | 0.173 | 77 | 77.9 |
| Romelu Lukaku Menama | Everton, Belgium | 156 | 0.172 | 24 | 26.9 |
| Jamie Vardy | Leicester City, England | 115 | 0.17 | 19 | 19.6 |
| Michy Batshuayi Tunga | Olympique de Marseille, Marseille, Belgium | 138 | 0.164 | 17 | 22.6 |
| Odion Jude Ighalo | Watford, Nigeria, Granada | 117 | 0.164 | 16 | 19.2 |
| Pedro Eliezer Rodríguez Ledesma | Barcelona, Chelsea | 317 | 0.163 | 56 | 51.8 |

## Women: best finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Lauren James | Chelsea FCW, Manchester United, England Women's | 2019–2025 | 134 | 26 | 14.5 | +11.5 | ±6.4 | +0.9 | unclear |
| Vivianne Miedema | Arsenal WFC, Netherlands Women's | 2018–2025 | 325 | 61 | 53.5 | +7.5 | ±11.7 | +0.6 | unclear |
| Bethany Mead | Arsenal WFC, England Women's | 2018–2025 | 170 | 29 | 21.5 | +7.5 | ±7.7 | +0.6 | unclear |
| Francesca Kirby | Chelsea FCW, England Women's | 2018–2024 | 139 | 27 | 21.7 | +5.3 | ±7.7 | +0.5 | unclear |
| Alexandra Popp | VfL Wolfsburg WFC, Germany Women's | 2019–2024 | 106 | 18 | 12.1 | +5.9 | ±5.9 | +0.5 | unclear |
| Caroline Graham Hansen | Barcelona WFC, Norway Women's | 2019–2025 | 134 | 22 | 16.9 | +5.1 | ±6.4 | +0.4 | unclear |
| Jordan Nobbs | Arsenal WFC, Aston Villa W | 2018–2024 | 119 | 20 | 16.1 | +3.9 | ±6.6 | +0.3 | unclear |
| So-Yun Ji | Chelsea FCW, Korea Republic Women's | 2018–2023 | 119 | 14 | 8.1 | +5.9 | ±5.2 | +0.3 | unclear |
| Lauren Hemp | Manchester City WFC, England Women's | 2018–2025 | 173 | 29 | 25.3 | +3.7 | ±8.1 | +0.3 | unclear |
| Jill Roord | Arsenal WFC, Netherlands Women's, Manchester City WFC | 2019–2025 | 126 | 21 | 17.4 | +3.6 | ±6.6 | +0.3 | unclear |
| Ellen White | Manchester City WFC, England Women's, Birmingham City WFC | 2018–2022 | 151 | 30 | 27.5 | +2.5 | ±8.5 | +0.3 | unclear |
| Georgia Stanway | Manchester City WFC, England Women's, Bayern München W | 2018–2025 | 235 | 27 | 22.8 | +4.2 | ±7.8 | +0.2 | unclear |
| Caroline Weir | Manchester City WFC, Real Madrid CF W, Scotland W | 2018–2023 | 118 | 16 | 12.8 | +3.2 | ±6.0 | +0.2 | unclear |
| Katie McCabe | Arsenal WFC, Republic of Ireland Women's | 2018–2024 | 109 | 12 | 8.3 | +3.7 | ±5.0 | +0.2 | unclear |
| Claudia Pina Medina | Barcelona WFC, Spain Women's | 2022–2025 | 124 | 14 | 11.2 | +2.8 | ±5.9 | +0.2 | unclear |

## Women: weakest finishers (shrunk skill)

| player | teams | years | shots | goals | xG | goals − xG | luck band (avg finisher) | skill: extra goals / 100 shots | verdict |
|---|---|---|---|---|---|---|---|---|---|
| Emma Stina Blackstenius | Sweden Women's, Arsenal WFC | 2019–2025 | 107 | 14 | 20.5 | -6.5 | ±7.4 | -0.7 | unclear |
| Alexandra Morgan Carrasco | San Diego Wave, United States Women's, Orlando Pride | 2018–2023 | 114 | 11 | 14.1 | -3.1 | ±6.5 | -0.3 | unclear |
| Martha Thomas | West Ham United LFC, Tottenham Hotspur Women | 2019–2024 | 122 | 15 | 17.0 | -2.0 | ±7.0 | -0.2 | unclear |
| Valentina Giacinti | AS Roma W, Italy Women's | 2019–2024 | 104 | 12 | 13.7 | -1.7 | ±6.2 | -0.1 | unclear |
| Hayley Emma Raso | Real Madrid CF W, Everton LFC, Portland Thorns | 2018–2024 | 102 | 14 | 14.5 | -0.5 | ±6.2 | -0.0 | unclear |
| Manuela Giugliano | AS Roma W, Italy Women's | 2019–2025 | 101 | 8 | 8.4 | -0.4 | ±5.1 | -0.0 | unclear |
| Rachel Daly | Aston Villa W, Houston Dash, England Women's | 2018–2024 | 102 | 12 | 12.2 | -0.2 | ±5.9 | -0.0 | unclear |
| Erin Cuthbert | Chelsea FCW, Scotland W | 2018–2024 | 163 | 15 | 15.2 | -0.2 | ±6.6 | -0.0 | unclear |
| Ebony Salmon | Bristol City WFC, Houston Dash, Aston Villa W | 2019–2024 | 137 | 14 | 14.0 | +0.0 | ±6.2 | +0.0 | unclear |
| Bethany England | Chelsea FCW, Tottenham Hotspur Women, England Women's | 2018–2024 | 198 | 34 | 33.9 | +0.1 | ±9.2 | +0.0 | unclear |

## Women: best chances per shot (xG per shot)

| player | teams | shots | xG per shot | goals | xG |
|---|---|---|---|---|---|
| Emma Stina Blackstenius | Sweden Women's, Arsenal WFC | 107 | 0.192 | 14 | 20.5 |
| Samantha May Kerr | Chelsea FCW, Chicago Red Stars, Australia Women's | 198 | 0.19 | 39 | 37.7 |
| Nikita Parris | Manchester City WFC, Manchester United W, England Women's | 114 | 0.189 | 23 | 21.5 |
| Ellen White | Manchester City WFC, England Women's, Birmingham City WFC | 151 | 0.182 | 30 | 27.5 |
| Bethany England | Chelsea FCW, Tottenham Hotspur Women, England Women's | 198 | 0.171 | 34 | 33.9 |
| Vivianne Miedema | Arsenal WFC, Netherlands Women's | 325 | 0.165 | 61 | 53.5 |
| Alessia Russo | Arsenal WFC, England Women's, Manchester United | 141 | 0.157 | 23 | 22.1 |
| Francesca Kirby | Chelsea FCW, England Women's | 139 | 0.156 | 27 | 21.7 |
| Lauren Hemp | Manchester City WFC, England Women's | 173 | 0.146 | 29 | 25.3 |
| Hayley Emma Raso | Real Madrid CF W, Everton LFC, Portland Thorns | 102 | 0.142 | 14 | 14.5 |
