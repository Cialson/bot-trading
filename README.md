# Backtest de la stratégie des « dixièmes »

DCA à effet de levier en position globale (longue uniquement) sur BTC, ETH et SOL,
avec analyse de robustesse (IS/OOS, walk-forward), analyse de la volatilité,
stress tests et Monte Carlo. Le rapport final est un fichier HTML autonome.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.11+ (testé en 3.12). Le moteur est compilé avec numba ; la première
exécution prend quelques secondes de compilation (mise en cache ensuite).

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

python -m pytest                # tests unitaires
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
frais, slippage, funding, MMR, configuration de référence, grilles des variantes
(D1–D7, T1–T4, levier, tranches), règles de sélection, découpage IS/OOS,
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
config/default.yaml      paramètres
dixiemes/data.py         téléchargement Binance + cache + funding
dixiemes/indicators.py   indicateurs causaux + alignement sans biais d'anticipation
dixiemes/ladder.py       formules : tranches, liquidation, TP (testées)
dixiemes/signals.py      données de marché + déclencheurs D1–D7
dixiemes/engine.py       moteur numba bougie par bougie
dixiemes/backtest.py     configuration -> moteur, exécution parallèle
dixiemes/metrics.py      indicateurs de performance, score de robustesse
dixiemes/experiments.py  étapes 1/2/3, IS/OOS, walk-forward, contrôle 15 min
dixiemes/volatility.py   analyse de volatilité, stress tests
dixiemes/montecarlo.py   bootstrap par blocs
dixiemes/pipeline.py     orchestration -> results/
dixiemes/report.py       rapport HTML
dixiemes/regimes.py      datation des cycles, indicateurs de régime, évaluation
dixiemes/bull.py         expériences « phases haussières » + aperçu short
dixiemes/report_bull.py  rapport HTML des phases haussières
dixiemes/switch.py       bascule long / short
dixiemes/report_switch.py rapport HTML de la bascule
dixiemes/best.py         palmarès : 1 728 stratégies, survivants, voisinage, sensibilité à la date de départ
dixiemes/report_best.py  rapport HTML du palmarès
config/depuis_sept2022.yaml  surcharge « à partir de septembre 2022 »
config/depuis_2022.yaml  surcharge « à partir de 2022 »
tests/                   tests unitaires
reports/conclusion.html  conclusion rédigée, insérée dans le rapport
reports/conclusion_haussier.html  conclusion du rapport « phases haussières »
```

## Sorties

- `results/results.pkl` : tous les résultats (rechargés par `report`).
- `results/*.csv` : tableaux (étapes, effondrements OOS, walk-forward, ruines, volatilité, MC…).
- `reports/rapport_backtest.html` : rapport autonome (s'ouvre hors ligne).

Voir [CLAUDE.md](CLAUDE.md) pour le détail des hypothèses de simulation.
