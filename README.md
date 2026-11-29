# Stratégie des « dixièmes » — backtest d'un DCA à levier sur crypto

Backtest complet d'une stratégie de **DCA longue à effet de levier en position globale** (marge croisée)
sur BTC, ETH et SOL, avec analyse de robustesse (in-sample / out-of-sample, walk-forward), stress tests,
Monte Carlo, filtres de régime et spécification d'un bot de production.

> **Avertissement.** Ce dépôt est un travail de recherche personnel. Ce n'est pas un conseil en
> investissement. Le trading à effet de levier peut faire perdre la totalité du capital engagé, et
> les résultats d'un backtest ne garantissent rien pour l'avenir. Les résultats ci-dessous montrent
> d'ailleurs que la plupart des réglages agressifs finissent liquidés.

## Le principe

Le capital d'un cycle C est découpé en N tranches (10 par défaut, d'où les « dixièmes »), chacune avec
un levier L :

1. Un **déclencheur** (baisse de 2 % sous la clôture horaire précédente, Bollinger, RSI, ATR…) ouvre le
   cycle : la tranche 1 est achetée au marché.
2. Les tranches 2 à N sont posées d'avance en ordres limites. La tranche k+1 est placée **juste au-dessus
   du prix de liquidation** de la position formée par les tranches 1 à k. Chaque tranche remplie fait
   baisser le prix moyen et repousse la liquidation.
3. Le cycle se ferme en **take profit** dès que le résultat net (frais et funding inclus) atteint la cible,
   par exemple 2 % de C. Un nouveau cycle peut alors s'ouvrir.
4. Si le prix descend jusqu'à la liquidation de la position complète, le cycle est **ruiné** : tout C est perdu.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/echelle_dark.png">
  <img alt="Échelle x4 à 10 tranches pour une entrée à 100 : tranches de 100 à 43,3, prix moyen final 55,4, liquidation finale 41,7, soit une baisse encaissable de 58,3 %" src="docs/img/echelle_light.png">
</picture>

Le levier et le nombre de tranches fixent la baisse que l'échelle peut encaisser. Sans frais ni MMR,
x5 encaisse 49,8 % de baisse avec 10 tranches, 54,4 % avec 15 et 57,5 % avec 20. Toute la question est de
savoir si les krachs de la crypto dépassent ce seuil, et à quelle fréquence.

## Ce que montre le backtest

Données : bougies 1 h spot Binance depuis 2017 (2020 pour SOL), funding historique des perpétuels USDT-M.
Hypothèses prudentes : ordre intra-bougie le plus défavorable, pas de TP dans une bougie où une tranche se
remplit, glissement de 1 % sur les liquidations. Sélection toujours faite sur l'in-sample.

- **Sur tout l'historique, les réglages agressifs sont ruinés.** x5 N10 est liquidé sur BTC, ETH et SOL.
  En long permanent, seuls x2 (quel que soit le nombre de tranches) et x3 N20 survivent de 2017 à 2026.
- **Le choix du déclencheur compte peu** : les écarts entre D1 et D7 sont du même ordre que le bruit.
- **La volatilité a baissé, mais les chutes de 50 à 75 % existent toujours**, y compris en 2025-2026.
- **Un filtre de régime aide.** N'ouvrir de cycle que lorsque BTC clôture au-dessus de sa SMA 200 jours
  (et tout fermer sinon) est le meilleur filtre en temps réel testé. Garder le spot sur les mêmes périodes
  fait pourtant souvent aussi bien que l'échelle.
- **Le short miroir est liquidé** (SOL en janvier 2023 et à l'été 2026), sauf à x2, et rapporte peu.
- **Biais de sélection mesuré.** Depuis septembre 2022, x5 N10 et N15 affichent les meilleures performances,
  mais aucune de ces variantes ne survit sur l'historique complet. Le palmarès (`best`) le rend visible :
  survivants, sensibilité à la date de départ, solidité du voisinage de paramètres.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/survie_dark.png">
  <img alt="Part des variantes sans liquidation sur 2017-2026, par levier et nombre de tranches. Long permanent : x2 survit toujours, x3 seulement avec 20 tranches (22 % avec 15), x4 et x5 jamais. Avec le filtre SMA 200 j de BTC : x2 et x3 survivent toujours, x4 N10 à 89 %, x4 N15 et N20 à 100 %, x5 seulement avec 20 tranches." src="docs/img/survie_light.png">
</picture>

Le filtre de régime élargit nettement la zone viable, mais x5 N10 reste liquidé dans tous les cas.

### Stratégie retenue pour la production

SOL, x4, 10 tranches, déclencheur D6 (−2 % puis réentrée après TP), TP net de 2 %, actif seulement si
BTC est au-dessus de sa SMA 200 jours, **demi-taille** si SOL a monté de plus de 50 % en 7 jours.

Du 1er septembre 2022 au 6 octobre 2026, avec 10 000 $ au départ : **+400 %** (environ +48 %/an),
pire baisse −37 %, 136 cycles, 90 % de cycles gagnants, aucune liquidation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/equite_dark.png">
  <img alt="Équité depuis septembre 2022 : stratégie retenue 49 961 $ (+400 %, pire baisse −37 %), sans demi-taille 52 603 $ (+426 %, pire baisse −74 %), SOL détenu 38 374 $ (+282 %, pire baisse −79 %)" src="docs/img/equite_light.png">
</picture>

Risque connu : le 19 janvier 2025, un cycle ouvert au sommet (281 $) a subi −55 %, à 3 points de la baisse
encaissable (58,3 %). Une chute un peu plus forte aurait coûté le capital du cycle. C'est le creux de
mars 2025 visible sur la courbe : sans la demi-taille, le compte perd 74 % ; avec, 37 %. La demi-taille
coûte un peu de rendement (+400 % au lieu de +426 %) pour diviser la pire baisse par deux.

Cette période de départ a été choisie après coup, ce qui introduit un biais de sélection : la carte de
survie ci-dessus est le garde-fou.

La spécification complète du bot (ordres, stop final, réconciliation, alertes, vecteurs de test) est dans
[bot_spec/SPEC_BOT.md](bot_spec/SPEC_BOT.md).

## État du projet

- Backtest : terminé, rapports HTML générés localement.
- Bot : spécifié, pas encore codé.
- Plateforme : la spécification vise le perpétuel linéaire SOLUSDT de Bybit. Bybit EU ne propose que du
  **spot sur marge croisée**, avec des frais (0,25 %) et des règles de liquidation moins favorables. Ce mode
  est simulé (`config/bybit_spot_sept2022.yaml`, `python -m dixiemes.production`) : la baisse encaissable de
  x4 N10 tombe à environ 41 % et ce réglage y est liquidé. Seul x3 survit. La spécification n'a pas encore
  été adaptée à ce mode.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.11+ (testé en 3.12). Le moteur est compilé avec numba ; la première
exécution prend quelques secondes de compilation (mise en cache ensuite).
Les données ne sont pas versionnées : `download` les récupère depuis les points d'accès publics de Binance,
sans clé API.

## Utilisation

```bash
python -m dixiemes download     # télécharge / met à jour les données (cache Parquet dans data/)
python -m dixiemes reference    # étape 1 : configuration de référence, affichée en console
python -m dixiemes run          # toutes les expériences -> results/ (≈ 3 min)
python -m dixiemes report       # rapport -> reports/rapport_backtest.html
python -m dixiemes all          # download + run + report
python -m dixiemes bull         # analyse « bot actif seulement en phase haussière » -> reports/rapport_haussier.html
python -m dixiemes bull-report  # régénère seulement ce rapport
python -m dixiemes switch       # bascule long / short selon le régime -> reports/rapport_bascule.html
python -m dixiemes switch-report

# Tout refaire à partir de 2022 (rapports *_2022.html, résultats dans results_2022/)
python -m dixiemes run    --config config/depuis_2022.yaml
python -m dixiemes report --config config/depuis_2022.yaml
python -m dixiemes bull   --config config/depuis_2022.yaml
python -m dixiemes switch --config config/depuis_2022.yaml

# Depuis septembre 2022 + palmarès des meilleures performances (rapports *_2022_09.html)
python -m dixiemes best   --config config/depuis_sept2022.yaml

# Stratégie de production + petite grille autour d'elle, en spot sur marge Bybit EU
python -m dixiemes.production --config config/bybit_spot_sept2022.yaml

python -m pytest                # tests unitaires
python docs/figures.py          # figures du README -> docs/img/ (après download et best)
```

Options : `--config mon_fichier.yaml` (surcharge fusionnée avec `config/default.yaml`),
`--skip-mc`, `--skip-15m`, `--paths 200` (chemins Monte Carlo), `--refresh` (retéléchargement complet).

Exemple de surcharge (`config/test_x3.yaml`) :

```yaml
reference:
  leverage: 3
  n_tranches: 20
costs:
  funding_source: constant
  funding_default_annual: 0.15
```

## Paramètres

Tout est dans [config/default.yaml](config/default.yaml) : actifs et historiques,
frais, slippage, funding, MMR, plateforme (`perp` ou `spot_margin`), configuration de référence,
grilles des variantes (D1–D7, T1–T4, levier, tranches), règles de sélection, découpage IS/OOS,
walk-forward, épisodes de stress, Monte Carlo.

### Déclencheurs (`trigger`)

| type | paramètres | description |
|---|---|---|
| D1 | `ref: prev_close \| high24`, `drop` | baisse de `drop` depuis la clôture 1h précédente ou le plus haut 24 h |
| D2 | `k` | plus haut 24 h − k × ATR(14, 1h) |
| D3 | `tf: 1h \| 4h` | clôture sous la Bollinger basse (20, 2) → entrée à l'ouverture suivante |
| D4 | — | RSI(14, 1h) repasse au-dessus de 30 |
| D5 | `k` | EMA20(1h) − k × ATR(14, 1h) |
| D6 | `k` | D1 + réentrée armée après un TP : prix de sortie − k × ATR(14, 1h) |
| D7 | comme D1 | D1 filtré par clôture journalière > SMA 200 j |

### Take profit (`tp`)

| type | paramètres | description |
|---|---|---|
| T1 | `target` | résultat net du cycle = target × capital du cycle |
| T2 | `k` | prix moyen + k × ATR(14, journalier) (jamais sous le point mort) |
| T3 | `initial`, `reduction` | cible = max(plancher, initial − réduction × (tranches − 1)) |
| T4 | `base` (T2/T3), `m` | stop suiveur à m × ATR(1h) sous le plus haut une fois la cible atteinte |

### Filtre anti-sommet (`anti_top`, long seulement)

Si l'actif a trop monté, le cycle s'ouvre avec une fraction `scale` du capital (0 = entrée bloquée) :
`{type: rise, hours: 168, max: 0.5, scale: 0.5}` (hausse depuis le plus bas des `hours` dernières heures),
`{type: ext, days: 20, max: 0.35, scale: 0}` (écart à la SMA journalière) ou `{type: rsi, n: 14, max: 70, scale: 0}`.

## Analyse par régime (phases haussières)

`python -m dixiemes bull` rejoue la stratégie en n'autorisant le bot que pendant les phases haussières :
calendrier macro a posteriori (`regimes.macro_bull_periods`, avec retards d'activation / de coupure),
zigzag (borne supérieure) et indicateurs temps réel (SMA 200 j, golden cross, EMA 21 sem., SMA 50 sem.,
momentum 12 mois, calculés sur BTC ou sur l'actif). À la coupure, la position est fermée au marché
(`regimes.exit_mode: close`) ou laissée se terminer (`finish`). Comparaison avec le spot détenu sur les
mêmes périodes et aperçu des liquidations d'un short miroir en période baissière.

## Short miroir et bascule long / short

Le moteur est générique : chaque cycle est long (+1) ou short (−1). Le short est le miroir exact du long :
tranche 1 vendue sur un déclencheur miroir (D1 : +2 % au-dessus de la clôture précédente, D3 : Bollinger haute,
D4 : RSI repasse sous 70…), tranches suivantes vendues au-dessus, juste sous la liquidation
`(produit des ventes + marge) / (quantité × (1 + MMR))`, TP par rachat, funding reçu s'il est positif, ordre
intra-bougie défavorable ouverture → haut → bas → clôture. Une configuration peut avoir une échelle short différente :
`{..., "short": {"leverage": 2, "n_tranches": 20}}`. `python -m dixiemes switch` compare long seul / short seul /
bascule pour chaque définition de régime, une grille long × short, les signaux du short et des références
(spot filtré, 1x long/short, buy & hold).

`simulation.start` (ex. `"2022-01-01"`) limite la simulation à une période ; les indicateurs restent calculés
sur tout l'historique.

## Structure

```
config/default.yaml          paramètres
config/depuis_2022.yaml      surcharge « à partir de 2022 »
config/depuis_sept2022.yaml  surcharge « à partir de septembre 2022 »
config/bybit_spot_sept2022.yaml  surcharge spot sur marge Bybit EU (frais 0,25 %, intérêts USDC)
dixiemes/data.py             téléchargement Binance + cache + funding
dixiemes/indicators.py       indicateurs causaux + alignement sans biais d'anticipation
dixiemes/ladder.py           formules : tranches, liquidation, TP (testées)
dixiemes/signals.py          données de marché + déclencheurs D1–D7 + anti-sommet
dixiemes/engine.py           moteur numba bougie par bougie
dixiemes/backtest.py         configuration -> moteur, exécution parallèle
dixiemes/metrics.py          indicateurs de performance, score de robustesse
dixiemes/experiments.py      étapes 1/2/3, IS/OOS, walk-forward, contrôle 15 min
dixiemes/volatility.py       analyse de volatilité, stress tests
dixiemes/montecarlo.py       bootstrap par blocs
dixiemes/pipeline.py         orchestration -> results/
dixiemes/report.py           rapport HTML
dixiemes/regimes.py          datation des cycles, indicateurs de régime, évaluation
dixiemes/bull.py             expériences « phases haussières » + aperçu short
dixiemes/report_bull.py      rapport HTML des phases haussières
dixiemes/switch.py           bascule long / short
dixiemes/report_switch.py    rapport HTML de la bascule
dixiemes/best.py             palmarès : 1 728 stratégies, survivants, voisinage, sensibilité à la date de départ
dixiemes/report_best.py      rapport HTML du palmarès
dixiemes/production.py       stratégie de production + grille + sensibilité spot sur marge
bot_spec/                    spécification du bot + fichiers de référence (cycles, régime, vecteurs de test)
docs/figures.py              figures du README (versions claire et sombre) -> docs/img/
tests/                       tests unitaires
reports/conclusion*.html     conclusions rédigées, insérées dans les rapports
```

## Sorties

- `results/results.pkl` : tous les résultats (rechargés par `report`).
- `results/*.csv` : tableaux (étapes, effondrements OOS, walk-forward, ruines, volatilité, MC…).
- `reports/rapport_backtest.html` : rapport autonome (s'ouvre hors ligne).

Données, résultats et rapports générés ne sont pas versionnés ; seules les conclusions rédigées le sont.

Le détail des hypothèses de simulation (formule de liquidation, ordre intra-bougie, frais, funding,
ruine, sélection) est dans [CLAUDE.md](CLAUDE.md).
