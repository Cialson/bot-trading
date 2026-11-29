# CLAUDE.md

Backtest d'une stratégie crypto de « dixièmes » : DCA longue avec levier en position
globale (marge croisée), avant une mise en production sur les perpétuels linéaires USDT
de Bybit EU (API V5). Actifs BTC, ETH, SOL ; chaque actif est simulé indépendamment
avec son propre capital (10 000 USD par défaut).

## Bot de production

La stratégie retenue (SOL, x4 N10, D6, TP 2 %, SMA 200 j BTC, demi-taille anti-sommet) est spécifiée dans
`bot_spec/SPEC_BOT.md`, avec les fichiers de référence générés par le backtest pour valider le bot.

## Commandes

```bash
pip install -r requirements.txt
python -m dixiemes download     # données -> data/*.parquet (incrémental)
python -m dixiemes reference    # étape 1 en console
python -m dixiemes run          # tout -> results/ (≈ 3 min ; --skip-mc, --skip-15m, --paths N)
python -m dixiemes report       # reports/rapport_backtest.html
python -m dixiemes all          # download + run + report
python -m dixiemes bull         # bot actif seulement en phase haussière -> reports/rapport_haussier.html (≈ 30 s)
python -m dixiemes switch       # bascule long / short -> reports/rapport_bascule.html (≈ 2 min)
# variantes 2022 → : ajouter --config config/depuis_2022.yaml (rapports *_2022.html, results_2022/)
python -m dixiemes best --config config/depuis_sept2022.yaml   # palmarès + contrôles (≈ 6 min)
python -m dixiemes.production --config config/bybit_spot_sept2022.yaml   # stratégie de production + grille (spot sur marge)
python -m pytest                # tests (tranches, liquidation, TP, ordre intra-bougie, lookahead)
```

Tous les paramètres sont dans `config/default.yaml` ; `--config autre.yaml` fusionne une surcharge.

## Architecture

- `dixiemes/data.py` : klines spot Binance (data.binance.vision mensuel + API REST pour la fin),
  funding perp USDT-M Binance (`fapi/v1/fundingRate`). Horodatages Binance en µs depuis 2025 :
  gérés par `_to_datetime`. Grille régulière, bougies manquantes = bougies plates (`gap=True`).
- `dixiemes/indicators.py` : indicateurs causaux ; `align()` décale chaque série de sa durée avant
  projection sur la grille de simulation (valeur de la bougie T disponible à T + durée).
- `dixiemes/ladder.py` : formules numba (liquidation, échelle, TP) partagées par le moteur et les tests.
- `dixiemes/signals.py` : `MarketData` (+ cache d'indicateurs) et `entry_levels()` pour D1–D7.
  Convention : NaN = pas d'entrée, +inf = entrée à l'ouverture (signal sur clôture), x = ordre déclenché à x.
- `dixiemes/engine.py` : `simulate()` numba (nogil) — une boucle sur les bougies, sortie = courbe
  de capital + tableau des cycles. Ne pas y mettre de logique pandas.
- `dixiemes/backtest.py` : config dict -> paramètres moteur ; `run`, `run_metrics`, `run_grid` (threads).
- `dixiemes/experiments.py` : étape 1, étape 2 (une dimension à la fois, + « 2 bis » réancrée sur le
  meilleur levier × tranches si la référence est ruinée), étape 3 (produit des top-k), tableau des
  effondrements IS/OOS, walk-forward chaîné, contrôle 15 min.
- `dixiemes/volatility.py`, `dixiemes/montecarlo.py` : analyses de volatilité 1–5.
- `dixiemes/pipeline.py` -> `results/results.pkl` ; `dixiemes/report.py` -> HTML (plotly inline).
  La conclusion rédigée vit dans `reports/conclusion.html` (à mettre à jour si les résultats changent).

- `dixiemes/regimes.py` : zigzag, calendrier macro, indicateurs de régime journaliers (`indicator_daily`),
  `to_mask()` (causal=True : état du jour d appliqué à partir de d+1). `dixiemes/bull.py` : expériences par régime
  (fenêtres macro indépendantes + simulation continue avec masque), aperçu short ; `dixiemes/report_bull.py`.
  Le moteur accepte `active` (masque d'autorisation d'entrée) et `regime_exit` (1 = fermeture au marché à la
  première bougie inactive, sortie de type 5 ; 0 = le cycle se termine).

- Moteur générique long / short : `s = +1/−1` par cycle, `sides[t]` (+1, −1, 0) donne le sens autorisé par bougie,
  paramètres par sens en tableaux de taille 2 (0 = long, 1 = short). Formules `*_side` dans `ladder.py` :
  short liq = (produit + marge)/(qté (1+MMR)), tranche k+1 à liq_k (1 − marge de sécurité), ordre intra-bougie
  ouverture → haut → bas → clôture, funding payé = s × qté × prix × taux. `conf["short"]` surcharge levier,
  tranches, déclencheur, TP pour le short. `dixiemes/switch.py` + `report_switch.py` : bascule selon le régime.
- `simulation.start` : la grille de simulation garde 400 j d'historique avant le départ (stress tests), les
  indicateurs (h1/d1) tout l'historique ; `MarketData.start` / `d1_sim` à utiliser au lieu de `index[0]`.
- `dixiemes/best.py` : grille unifiée (long permanent / long filtré / bascule), palmarès brut et robuste, survivants
  (aucune ruine sur la période ET sur l'historique complet), sensibilité à la date de départ (1 départ / mois),
  voisinage (part des 9 variantes déclencheur × TP qui survivent par levier × tranches).
- Les conclusions sont des fragments HTML figés (`runtime.conclusion_path`, `regimes.bull_conclusion_path`,
  `switch.conclusion_path`) : les mettre à jour si les résultats changent.

Une configuration de stratégie est un dict :
`{trigger: {type: D1, ref: prev_close, drop: 0.02}, tp: {type: T1, target: 0.02}, leverage: 5, n_tranches: 10, safety_margin: 0.005}`.
Plateforme (`costs.venue`) : `perp` (perpétuel linéaire, MMR + funding) ou `spot_margin` (spot sur marge croisée
Bybit EU, seul produit à levier disponible : intérêts sur la dette USDC seulement, liquidation au niveau du compte
quand le taux MM ≥ `liquidation_mmr`, SOL décoté). La liquidation spot se ramène aux formules perp avec des MMR
équivalents par sens (`ladder.spot_margin_mmr`, `backtest.venue_params`) ; le moteur reçoit `mmr2`, `borrow`, `brate2`.
`config/bybit_spot_sept2022.yaml` : frais 0,25 %, départ sept. 2022, `results_bybit_spot/`.

Clé optionnelle `anti_top` (filtre anti-sommet, long seulement, `signals.entry_scale`) :
`{type: rise, hours: 168, max: 0.5, scale: 0.5}` (hausse depuis le plus bas des `hours` dernières heures),
`{type: ext, days: 20, max: 0.35, scale: 0}` (écart à la SMA journalière) ou `{type: rsi, n: 14, max: 70, scale: 0}` ;
si le seuil est dépassé, le cycle s'ouvre avec C × `scale` (0 = entrée bloquée, D6 compris ; le reste hors marge).

## Hypothèses de simulation

- **Tranches** : capital du cycle C = équité × `capital_fraction_per_cycle` (1 par défaut), ou
  C = min(équité, `fixed_stake`) si la mise fixe est définie (surplus mis de côté, hors marge) ;
  marge par tranche m = C/N ; notionnel par tranche L × m. Tranche 1 au marché ; tranches 2..N
  placées dès l'ouverture en ordres limites, figées : tranche k+1 à liq_k × (1 + marge de sécurité, 0,5 %).
- **Formule de liquidation** : `prix_liq = (coût_total − marge_totale) / (quantité_totale × (1 − MMR))`,
  MMR = 0,5 %. Pour le placement, marge_totale = k × m (tranches remplies).
  Pour la liquidation effective, on raisonne au niveau du compte en marge croisée :
  marge = C − frais payés − funding payé. C'est identique à la formule après la dernière tranche ;
  avant, la liquidation effective est plus basse que celle de la formule car le capital non encore
  engagé soutient aussi la position (marge croisée).
  Validation : x5 sans MMR ni marge -> chute absorbable 49,8 % (N=10), 54,4 % (15), 57,5 % (20).
- **Ruine** : le prix atteint la liquidation -> tout le capital du cycle est perdu
  (`ruin_loses_all_engaged`). Mode `stop` : la simulation s'arrête si le capital restant est nul.
  Mode `reinject` : capital initial réinjecté, utilisé pour compter et dater toutes les ruines.
- **Take profit** : cible NETTE du cycle (frais d'entrée, de sortie et funding inclus), recalculée à
  chaque bougie (donc à chaque tranche remplie et à chaque paiement de funding). Sortie par ordre limite.
  T4 : stop suiveur au marché (frais marché + slippage), plancher = point mort + 0,5 % du capital.
- **Frais** : 0,02 % par ordre limite, 0,05 % par ordre au marché.
- **Slippage** : 0,05 % sur les ordres au marché ; 1 % sur une liquidation.
- **Funding** : historique Binance (8 h, parfois 4 h) réparti uniformément à l'heure, payé à la fin de
  chaque bougie sur le notionnel courant (quantité × clôture). Avant l'historique (2019-09 BTC,
  2019-11 ETH, 2020-09 SOL) : 10 %/an payé par les longs. Après le dernier point : dernier taux prolongé.
- **Ordre intra-bougie le plus défavorable** : ouverture -> bas -> haut -> clôture.
  1) ouverture : TP déjà franchi -> sortie à l'ouverture ; stop suiveur franchi -> sortie ;
  2) descente : stop suiveur, puis tranches remplies une à une, liquidation testée à chaque étape ;
  3) montée : TP / activation du suiveur, **seulement si aucune tranche n'a été remplie dans la bougie** ;
  4) clôture : funding, valorisation. Pas de sortie et d'entrée dans la même bougie.
- **Ordres limites** : remplis seulement si le bas est strictement sous le niveau (au niveau, ou à
  l'ouverture si elle est déjà en dessous).
- **Entrées** : niveaux calculés sur bougies clôturées ; un ordre conditionnel au niveau x est
  exécuté à x (ou à l'ouverture si elle est déjà sous x) + slippage marché.
- **Départ commun** : 30 jours après la première bougie (amorçage des indicateurs).
- **Sélection** : toujours sur l'IS (≤ 2023-12-31). Score = min sur les actifs du Calmar (plafonné à
  10) − 100 × nombre total de ruines (mode réinjection).
