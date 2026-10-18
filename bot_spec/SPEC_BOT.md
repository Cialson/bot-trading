# Spécification du bot — SOL, échelle x4 N10, filtre SMA 200 j BTC, demi-taille anti-sommet

Document d'entrée pour coder le bot de production (Raspberry Pi, Python, **Bybit EU, API V5**,
perpétuel linéaire SOLUSDT). Il décrit **exactement** la stratégie validée par le backtest du dossier
`dixiemes/`. En cas de doute sur une formule, la référence est le code du backtest :
`dixiemes/ladder.py` (formules), `dixiemes/engine.py` (déroulé d'un cycle),
`dixiemes/signals.py` (`entry_levels`, `entry_scale`), `dixiemes/regimes.py` (`indicator_daily`, `to_mask`).

Fichiers de référence de ce dossier (générés par le backtest, départ 1er septembre 2022, 10 000 $) :

| Fichier | Contenu | Usage |
|---|---|---|
| `strategie.yaml` | Tous les paramètres | Configuration du bot |
| `reference_vecteurs.json` | Échelle pour une entrée à 100 $ / 10 000 $, prix de TP après 1, 2, 3 tranches, stop final après 1 à 10 tranches | Tests unitaires |
| `reference_regime_BTC.csv` | Dates de changement d'état du filtre BTC | Test du filtre |
| `reference_demi_taille_SOL.csv` | Périodes où la demi-taille est active | Test du filtre anti-sommet |
| `reference_cycles_SOL.csv` | Les 136 cycles simulés (dates, prix, tranches, sortie, résultat) | Test de non-régression par rejeu |

---

## 1. Paramètres

| Paramètre | Valeur |
|---|---|
| Actif tradé | SOLUSDT perpétuel linéaire (catégorie `linear` de l'API V5), marge en USDT, position longue uniquement, mode « one-way » |
| Levier par tranche | 4 (notionnel d'une tranche = 4 × marge de la tranche) |
| Nombre de tranches | 10 (marge par tranche m = C / 10) |
| Marge de sécurité | 0,5 % au-dessus de la liquidation |
| Taux de marge de maintenance (MMR) supposé | 0,5 % |
| Déclencheur | D6, k = 1 : D1 −2 % sous la clôture horaire précédente + réentrée après TP à 1 ATR(14, 1 h) sous le prix de sortie |
| Prise de profit | T1 : +2 % **nets** du capital du cycle C (frais et funding déduits), ordre limite |
| Filtre de régime | Clôture journalière BTC > SMA 200 des clôtures journalières BTC ; sinon tout fermer |
| Anti-sommet | Si SOL > 1,5 × plus bas des 168 dernières bougies 1 h : cycle ouvert à demi-taille (C = 0,5 × équité) |
| Capital | Capital composé : C = équité totale (× 0,5 en demi-taille) |
| Frais supposés | 0,02 % ordre limite, 0,05 % ordre au marché ; glissement 0,05 % au marché (remplacer par les taux réels du compte, § 9) |
| Stop-loss final | Stop au marché sur toute la position, déclenché sur le prix de marque, au prix de liquidation **du cycle** (collatéral = C) + 0,5 % (§ 7 bis) |
| Compte | Sous-compte Bybit dédié au bot, compte unifié (UTA), **marge croisée** (seul mode permettant x10) : tout le solde du sous-compte sert de collatéral, donc seul le capital du bot y est déposé |
| Levier réglé sur Bybit | 10 (maximum). C'est un plafond, pas le levier de la stratégie : les quantités fixées par le bot donnent au plus 4 × C de notionnel |

Toutes les heures sont en **UTC**. Bougies horaires alignées sur HH:00 ; bougies journalières 00:00 → 24:00 UTC.

---

## 2. Filtre de régime (SMA 200 j de BTC)

- Chaque jour J, à la clôture (00:00 UTC de J+1) : `haussier = close_BTC(J) > moyenne(close_BTC(J−199 … J))`
  (moyenne simple des 200 dernières clôtures journalières, J inclus).
- L'état calculé à la clôture de J s'applique **de 00:00 UTC de J+1 à 00:00 UTC de J+2**. Pas de confirmation, pas d'hystérésis.
- Passage haussier → baissier : à 00:00 UTC, **fermer la position au marché** et annuler tous les ordres
  (tranches, TP, ordre d'entrée). Aucune entrée tant que l'état reste baissier.
- Passage baissier → haussier : les entrées redeviennent possibles dès 00:00 UTC.
- Vérification : `reference_regime_BTC.csv` liste chaque changement d'état depuis 2023 avec la clôture
  et la SMA de la veille. Le backtest utilise les clôtures BTCUSDT **spot** de Binance. En production, utiliser
  les bougies journalières BTCUSDT de Bybit (`GET /v5/market/kline`, interval `D`, catégorie `spot` de préférence ;
  sinon `linear`) : quelques bascules proches du seuil peuvent différer d'un jour (à journaliser, pas à corriger).

---

## 3. Filtre anti-sommet (demi-taille)

- À l'ouverture de chaque heure t : `hausse = close(t−1) / min(low(t−168 … t−1)) − 1`, sur les bougies 1 h
  **clôturées** de SOL (les 168 dernières, soit 7 jours).
- Si `hausse > 0,50`, un cycle **ouvert pendant cette heure** utilise C = 0,5 × équité. Sinon C = équité.
- Le filtre ne touche que l'**ouverture** d'un cycle. Un cycle en cours garde sa taille jusqu'à sa fermeture,
  et le cycle suivant reprend la taille normale si le filtre n'est plus actif.
- Il est actif environ 1 % du temps (24 périodes depuis septembre 2022, voir `reference_demi_taille_SOL.csv`).

**Hypothèse du backtest à respecter** : pendant un cycle en demi-taille, la moitié non engagée n'est
**pas exposée**. Le pire cas est la perte du capital du cycle C, jamais celle du reste du compte.

En production sur Bybit, la marge croisée est obligatoire (levier x10) : tout le solde du sous-compte sert de
collatéral, et la liquidation de Bybit se situe beaucoup plus bas que celle du cycle. Sans protection, une chute
au-delà de la baisse encaissable emporterait **aussi la moitié non engagée**. La protection est le **stop-loss
final (§ 7 bis)**, calculé avec C (la moitié) comme collatéral : il ferme la position au niveau où le backtest
considère le cycle comme ruiné, avant la liquidation de Bybit. La moitié non engagée reste sur le sous-compte.
Aucun transfert n'est nécessaire. Un transfert vers le compte Funding reste une protection supplémentaire
facultative contre un stop non exécuté (§ 9, point 9).

---

## 4. Entrée (déclencheur D6)

Hors cycle, pour chaque heure t où le régime est haussier :

1. Niveau D1 : `L1 = close(t−1) × (1 − 0,02)` (clôture de la dernière bougie 1 h clôturée).
2. Après une sortie par TP, le niveau D6 est **armé** : `L6 = prix_sortie − 1 × ATR14_1h`, où l'ATR est
   celui de la dernière bougie clôturée au moment de la sortie (ATR de Wilder :
   `TR = max(h − l, |h − c_prev|, |l − c_prev|)`, puis lissage exponentiel avec α = 1/14).
   L6 reste armé jusqu'à la prochaine ouverture de cycle, y compris pendant une coupure de régime.
   Une sortie par coupure de régime n'arme pas D6.
3. Niveau effectif de l'heure : `L = max(L1, L6)` si L6 est armé, sinon `L1`.
4. Exécution : si le prix d'ouverture de l'heure est déjà ≤ L, achat au marché immédiatement ;
   sinon, ordre d'achat à L, exécuté si le prix passe **strictement** sous L.
   Le niveau change à chaque heure : remplacer l'ordre à chaque nouvelle bougie.
5. **Pas d'entrée dans l'heure où un cycle vient de se fermer** : la première entrée possible est à
   l'ouverture de l'heure suivante.

Le backtest compte la tranche 1 comme un ordre au marché (0,05 % de frais + 0,05 % de glissement).
Un ordre limite posé à L est acceptable en production : il coûte moins cher et ne change pas la logique.

---

## 5. Échelle des tranches (fixée à l'ouverture du cycle)

Notations : p1 = prix moyen d'exécution réel de la tranche 1, C = capital du cycle, m = C/10,
notionnel par tranche N = 4 × m, MMR = 0,005, s = 0,005.

```
prix[1] = p1
pour k = 1 … 10 :
    q[k]   = N / prix[k]                      # notionnel constant par tranche
    cout_k = k × N ; qte_k = q[1] + … + q[k]
    liq[k] = (cout_k − k × m) / (qte_k × (1 − MMR))
    prix[k+1] = liq[k] × (1 + s)
```

- Les tranches 2 à 10 sont posées **dès l'ouverture** en ordres limites d'achat, à ces prix et quantités,
  et **ne sont jamais recalculées** pendant le cycle.
- Pour p1 = 100 et C = 10 000 : 100 ; 75,75 ; 65,30 ; 59,01 ; 54,64 ; 51,35 ; 48,75 ; 46,62 ; 44,82 ; 43,28
  (valeurs exactes dans `reference_vecteurs.json`). Liquidation après la 10e tranche : 41,73, soit
  **une baisse encaissable de 58,3 %** depuis p1.
- Arrondis : adapter aux filtres du contrat (`GET /v5/market/instruments-info`, catégorie `linear`,
  symbole SOLUSDT : `priceFilter.tickSize`, `lotSizeFilter.qtyStep`, `minOrderQty`, `minNotionalValue`).
  Arrondir les prix des tranches **vers le haut** (plus loin de la liquidation) et les quantités vers le bas.
- Taille minimale : avec 10 tranches, chaque tranche vaut 0,4 × capital en notionnel. Vérifier qu'elle
  reste au-dessus du minimum du contrat, surtout en demi-taille (0,2 × capital).
- Levier : le régler une fois à **10** sur le symbole (`POST /v5/position/set-leverage`, `buyLeverage` =
  `sellLeverage` = 10). En marge croisée, il ne fixe pas la taille des ordres ; c'est le bot qui fixe les
  quantités (notionnel total ≤ 4 × C). Un levier réglé élevé réduit seulement la marge initiale réservée par
  les ordres posés : 9 tranches en attente = 3,6 × C de notionnel, soit 0,36 × C réservés à x10, contre 0,9 × C
  à x4. **Ne jamais calculer les quantités à partir du levier de la plateforme.**

---

## 6. Prise de profit (TP)

Ordre limite de vente `reduceOnly = true`, GTC, portant sur toute la quantité détenue, au prix :

```
prix_TP = (cout + frais_payes + funding_paye + 0,02 × C) / (qte × (1 − frais_limite))
```

- `cout` = somme (quantité × prix d'exécution) des tranches remplies ; `frais_payes` = frais d'entrée réels ;
  `funding_paye` = funding net payé depuis l'ouverture (négatif s'il a été reçu) ; `frais_limite` = 0,0002
  (ou le vrai taux maker du compte). Les frais et le funding réels se lisent dans l'historique des exécutions
  et des transactions du compte (`/v5/execution/list`, `/v5/account/transaction-log`), à confirmer (§ 9).
- Bybit prélève le funding en une fois à chaque échéance (toutes les 8 h en général), pas à l'heure comme le
  lissage du backtest. Après chaque prélèvement, recalculer le TP.
- **Recalculer et remplacer l'ordre** après chaque tranche remplie et après chaque paiement de funding
  (une mise à jour par heure suffit).
- Le résultat net visé est toujours 2 % de **C**, quel que soit le nombre de tranches remplies : le prix
  de TP baisse fortement à chaque tranche (exemples dans `reference_vecteurs.json`).
- Après une sortie par TP : armer D6 (§ 4) et revenir à l'état « hors cycle ».

---

## 7. Fermeture d'un cycle

| Cause | Action | Ce qui suit |
|---|---|---|
| TP exécuté | Annuler les tranches restantes | D6 armé, nouvelle entrée possible à l'heure suivante |
| Régime devenu baissier (00:00 UTC) | Annuler tous les ordres, vendre toute la position au marché | Aucune entrée jusqu'au retour du régime haussier |
| Stop-loss final déclenché (§ 7 bis) | Annuler les ordres restants, constater la perte (≈ C), journaliser, alerter | Bot en pause : **redémarrage manuel uniquement** |
| Liquidation par Bybit (ne doit jamais arriver si le stop est en place) | Constater, journaliser, alerter | Bot en pause : **redémarrage manuel uniquement** |

Le stop-loss final est le **seul** stop : il ne se déclenche qu'au niveau où le backtest compte une ruine.
Au-dessus, la protection vient de l'échelle, du filtre de régime et de la demi-taille.

---

## 7 bis. Stop-loss final (obligatoire)

But : reproduire l'hypothèse du backtest « la perte maximale d'un cycle est son capital C », alors que Bybit
utilise tout le solde du sous-compte comme collatéral. C'est indispensable en demi-taille, et utile aussi en
taille normale (pas de frais de liquidation Bybit, pas de perte au-delà de C si l'équité a changé).

```
liq_cycle = (cout − (C − frais_payes − funding_paye)) / (qte × (1 − MMR))     # MMR = 0,005 (hypothèse du backtest)
stop      = liq_cycle × (1 + 0,005)          # seulement si liq_cycle > 0 ; sinon pas de stop
```

- Mêmes `cout`, `qte`, `frais_payes`, `funding_paye` que pour le TP (§ 6). C = capital du cycle
  (la moitié de l'équité en demi-taille).
- Pas de stop tant que `liq_cycle` ≤ 0 : c'est le cas avec 1 ou 2 tranches, la perte maximale reste alors
  inférieure à C. Exemples pour une entrée à 100 $ et C = 10 000 : stop à 13,14 après 3 tranches, 34,25 après 5,
  41,10 après 8, 41,95 après 10 (valeurs exactes dans `reference_vecteurs.json`).
- Le stop est toujours **sous la prochaine tranche** (par construction de l'échelle). Il ne peut donc pas
  empêcher une tranche de se remplir. Vérifier quand même `stop < prix de la prochaine tranche` et alerter sinon.
- **Recalculer et remplacer** le stop après chaque tranche remplie et après chaque prélèvement de funding
  (comme le TP). Le stop se rapproche du prix à chaque tranche.
- Ordre : stop au marché, `reduceOnly`, sur **toute** la position, déclenché sur le **prix de marque**
  (`triggerBy = MarkPrice`). Le plus simple : stop de position via `POST /v5/position/trading-stop`
  (`tpslMode = Full`, `slTriggerBy = MarkPrice`), qui couvre automatiquement la taille courante. Sinon, ordre
  conditionnel `reduceOnly` + `closeOnTrigger`. À confirmer (§ 9, point 12).
- Le stop est posé sur la plateforme : il reste actif si le Pi est coupé.
- Contrôle permanent : `stop > liqPrice` de Bybit (§ 8). En taille normale, les deux sont proches. Si la MMR
  réelle de Bybit est supérieure à 0,5 %, sa liquidation peut passer au-dessus du stop : alerte, et remonter le
  stop à `liqPrice × 1,01`.
- **Risque résiduel** : un stop au marché subit du glissement en cas de krach (souvent quelques %). La perte
  peut alors dépasser C d'environ `qte × glissement` (≈ 3 % de glissement → ≈ 0,1 × C de plus). En cas de panne
  de la plateforme ou de saut de prix, la marge croisée peut exposer la moitié non engagée.
- Vérification faite sur le backtest : ce stop n'aurait coupé **aucun** cycle, ni sur SOL depuis 2020, ni sur
  BTC et ETH depuis 2017. La marge la plus faible est de +7,3 % : le 28 février 2025, plus bas à 125,55 $ pour
  un stop à 117,02 $. Il ne change donc pas les performances simulées.

---

## 8. Liquidation et contrôles de sécurité (obligatoires)

- Le backtest raisonne en marge croisée au niveau du capital du cycle :
  `liq = (cout − (C − frais − funding)) / (qte × (1 − MMR))`.
  **Le prix de liquidation réel est celui de Bybit** (champ `liqPrice` de `GET /v5/position/list` ; en
  compte unifié et marge croisée, la liquidation se juge au niveau du compte : suivre aussi le taux de marge
  de maintenance du compte, `accountMMRate` de `GET /v5/account/wallet-balance`). La formule ne sert qu'au contrôle.
- Bybit liquide sur le **prix de marque** (mark price), pas sur le dernier prix : surveiller le prix de marque.
- La marge de maintenance de Bybit dépend de paliers de risque (risk limit) selon le notionnel. Le premier
  palier de SOLUSDT doit couvrir 4 × C ; sinon la MMR réelle dépasse l'hypothèse de 0,5 %.
- Contrôle à l'ouverture et à chaque heure : la prochaine tranche non remplie et le stop final doivent être
  **au-dessus** du prix de liquidation donné par la plateforme. Sinon, alerte immédiate (la MMR ou les paliers
  de marge réels diffèrent de l'hypothèse de 0,5 %) et ne pas ouvrir de nouveau cycle avant validation humaine.
- Contrôle à chaque heure : le stop final existe sur la plateforme, au bon prix et pour toute la quantité,
  dès que `liq_cycle > 0`. S'il manque : le reposer immédiatement et alerter.
- Alertes :
  - 5 tranches remplies, puis 8 tranches remplies ;
  - prix de marque à moins de 10 % du stop final ;
  - régime manqué (bot non actif à 00:00 UTC) ;
  - écart entre l'état local et l'état de la plateforme.
- Arrêt d'urgence : une commande (fichier drapeau ou message) qui annule tous les ordres et, en option,
  ferme la position au marché.

---

## 9. À vérifier chez Bybit EU avant de coder les ordres (ne pas supposer)

Le backtest a été fait sur des prix Binance avec des hypothèses génériques. Pour chaque point, confirmer dans
la documentation officielle de l'API V5 et sur le compte, puis noter la réponse dans `bot_spec/VERIFICATIONS.md` :

1. **Bloquant : accès aux perpétuels.** Le compte Bybit EU de l'utilisateur peut-il trader le perpétuel
   linéaire SOLUSDT (catégorie `linear`) par l'API ? D'après l'utilisateur, le levier va jusqu'à x10 en marge
   croisée uniquement : le confirmer pour SOLUSDT. Si ce n'est pas disponible, **s'arrêter et prévenir l'utilisateur**.
2. **URL de l'API** pour un compte Bybit EU (domaine propre ou `api.bybit.com`) et existence d'un environnement
   de test (testnet ou démo) pour ce compte.
3. Bibliothèque : SDK officiel `pybit` (API V5) s'il fonctionne avec Bybit EU, sinon requêtes signées HTTP.
4. Contrat SOLUSDT : `tickSize`, `qtyStep`, `minOrderQty`, `minNotionalValue`, levier maximal, intervalle de
   funding (`fundingInterval`).
5. Type de compte (unifié / classique), mode de marge (croisée / isolée / portefeuille), mode de position
   (one-way), et comment le choisir par l'API.
6. Liquidation : formule Bybit, paliers de risque et MMR de SOLUSDT, et si les ordres limites ouverts
   (les 9 tranches posées) **bloquent de la marge** en marge croisée. Si c'est le cas, vérifier que le capital
   suffit à poser les 10 tranches dès l'ouverture ; sinon, poser chaque tranche dès que la précédente est remplie.
7. Frais réels maker / taker du compte (hypothèse : 0,02 % / 0,05 %).
8. Ordres : limite GTC, `PostOnly`, `reduceOnly`, `orderLinkId` (identifiant client), modification d'ordre
   (`/v5/order/amend`), limites de requêtes.
9. (Facultatif) Transferts entre compte unifié et compte Funding par l'API, et permissions de clé requises :
   protection supplémentaire de la moitié non engagée en demi-taille (§ 3). Le stop final suffit sans cela.
10. Flux temps réel : websocket privé (`order`, `execution`, `position`, `wallet`) et public (`kline.60.SOLUSDT`).
11. Règles de validité des clés API (droits, restriction d'adresse IP, durée de validité d'une clé sans restriction).
12. Stop-loss : `POST /v5/position/trading-stop` (`tpslMode = Full`, `slTriggerBy = MarkPrice`) disponible en
    compte unifié et en marge croisée ; comportement quand la position grossit (le stop couvre-t-il la nouvelle
    quantité ?) ; modification du prix du stop ; interaction avec l'ordre TP limite `reduceOnly` posé séparément.
    Si ce mode ne convient pas, utiliser un ordre conditionnel `reduceOnly` + `closeOnTrigger`, et le remplacer à
    chaque tranche remplie.

## 10. Architecture recommandée

```
bot/
  config.py      lecture de strategie.yaml + variables d'environnement (clés)
  exchange.py    SEUL module qui appelle l'API Bybit V5 (REST + websocket, signatures, réessais, limites de requêtes)
  strategy.py    logique pure, sans réseau : (état, bougies, compte) -> ordres voulus
  state.py       état persistant (SQLite) : cycle en cours (C, tranches, frais, funding), D6 armé, TP et stop posés
  runner.py      boucle : réveil à HH:00:10 UTC + suivi des exécutions (websocket ou interrogation)
  notify.py      alertes (Telegram ou e-mail)
  replay.py      rejoue strategy.py sur des bougies historiques (comparaison avec le backtest)
tests/
```

- `strategy.py` ne fait aucun appel réseau. C'est ce qui permet de le tester contre les fichiers de référence.
- Au démarrage, **réconcilier** l'état local avec la plateforme (position, ordres ouverts) avant d'agir.
  En cas de divergence : alerter et ne rien faire.
- Identifiants d'ordre client déterministes (cycle + numéro de tranche), pour qu'un redémarrage ne double pas les ordres.
- Les tranches, le TP et le stop final sont des ordres posés sur la plateforme : une coupure du Pi ne les annule pas.
  Le Pi doit seulement les mettre à jour après chaque tranche et chaque funding.
  Le seul point sensible est la coupure de régime à 00:00 UTC (alerte si le bot n'a pas tourné).
- Service systemd avec redémarrage automatique, journaux rotatifs, heure système synchronisée (NTP).
- Mode `--dry-run` : calcule et journalise les ordres sans les envoyer.

### Clés API

- Dans un fichier `.env` hors du dépôt (droits 600), jamais commité, jamais affiché dans les journaux.
- Clé créée **sur le sous-compte du bot**, permissions minimales : lecture + ordres et positions sur les
  contrats (+ transfert interne seulement si l'option du § 3 est retenue). **Jamais de permission de retrait.**
  Restreindre à l'adresse IP publique du réseau si possible.
- Claude Code n'a pas besoin de lire les clés pour écrire le code. Ne pas ouvrir le fichier `.env`.

---

## 11. Validation avant de mettre de l'argent

1. **Tests unitaires** : l'échelle, les prix de TP et les stops finaux de `reference_vecteurs.json` à 1e-6 près ;
   les changements de régime de `reference_regime_BTC.csv` et les périodes de `reference_demi_taille_SOL.csv`,
   recalculés à partir des bougies Binance (`data.binance.vision`, SOLUSDT et BTCUSDT 1 h).
2. **Rejeu** : `replay.py` sur les bougies Binance 1 h depuis le 1er septembre 2022, avec les conventions
   du backtest. Dans une bougie, l'ordre supposé est ouverture → bas → haut → clôture ; pas de TP dans
   une bougie où une tranche s'est remplie ; ordre limite rempli seulement si le prix passe strictement
   sous le niveau. Il doit retrouver les 136 cycles de `reference_cycles_SOL.csv` : mêmes heures
   d'ouverture et de fermeture, mêmes tranches remplies, prix à 0,1 % près, équité finale ≈ 49 961 $.
   Le plus simple est de comparer aussi directement à `dixiemes.backtest.run` (dépendance de test uniquement).
3. **Testnet / compte démo** si disponible (§ 9), pour valider les ordres, annulations, le stop final (pose,
   mise à jour après chaque tranche, déclenchement) et la reprise après redémarrage.
4. **Mode simulation en direct** (2 à 4 semaines) : données Bybit réelles, ordres non envoyés.
   Vérifier les décisions chaque jour.
5. **Petit capital réel**, puis augmentation progressive.

## 12. Ce qu'il faut attendre (backtest, SOL, 1er sept. 2022 → 6 oct. 2026)

- +400 % (≈ +48 %/an), pire baisse −37 %, 136 cycles (≈ 3 par mois), 90 % de cycles gagnants, aucune liquidation.
- **Risque connu** : le 19 janvier 2025, un cycle ouvert à 281 $ a subi −55 %, à 3 points de la baisse
  encaissable (58,3 %), et à 7 % au-dessus du stop final. La demi-taille limitait alors la perte potentielle à
  la moitié du compte, et c'est le stop final qui garantit cette limite en marge croisée.
  Une chute de plus de 58 % depuis l'entrée d'un cycle, en régime haussier, déclencherait le stop : perte
  d'environ C (plus le glissement du stop).
