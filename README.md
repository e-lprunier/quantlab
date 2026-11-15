# quantlab

Backtesting de stratégies et optimisation de portefeuille, en Python, reproductible.

## État du projet

- [x] Moteur de backtest vectorisé (sans look-ahead, coûts de transaction, rebalancement)
- [x] Métriques : rendement annualisé, volatilité, Sharpe, Sortino, max drawdown, Calmar, turnover
- [x] Stratégie : croisement de moyennes mobiles
- [x] Stratégies momentum (12-1, coupe transversale) et value (score fondamental point-in-time)
- [x] Optimisation : min-variance, max-Sharpe, frontière efficiente, risk parity, covariance Ledoit-Wolf
- [x] Black-Litterman (vues absolues/relatives avec niveau de confiance, stratégie glissante)
- [ ] Validation hors échantillon (walk-forward)
- [x] Charte graphique (`DESIGN.md`, `.streamlit/config.toml`) : encre bleu de Prusse sur papier froid, titres Newsreader, texte IBM Plex Sans
- [x] Interface Streamlit à 7 onglets : Backtest, Méthode Buffett, Scénarios, Opportunités, Pricer d'options, M&A, quantlab tool (univers, stratégies comparées, coûts, frontière efficiente, vues Black-Litterman)
- [x] Onglet « Pricer d'options » : Black-Scholes-Merton, arbre binomial (européenne et américaine), Monte-Carlo et Longstaff-Schwartz, grecques, volatilité implicite
- [x] Annonces légales BODACC : alerte procédure collective, diagnostic des dépôts de comptes, cessions de fonds de commerce avec leurs prix
- [x] Onglet « M&A » : valorisation façon banque d'affaires (DCF, comparables, transactions, LBO, football field) pour sociétés cotées (Yahoo) ou non cotées (saisie / Excel)
- [x] Onglet « quantlab tool » (bonnes affaires du jour) : chaque matin, les meilleures actions PEA selon toutes les méthodes (Buffett, technique, scénarios, backtest, risque, actualités Google News), avec prix médian à 1 an et explications
- [x] Page « Opportunités » : scanner PEA (CAC 40, zone euro, moyennes valeurs FR) qui combine méthode Buffett (prix d'achat max) et analyse technique (moyennes mobiles, momentum, MACD, RSI, Bollinger, stochastique, volume)
- [x] Page « Scénarios » : avenirs possibles (bootstrap par blocs) à 6 mois, 1 an et 5 ans pour chaque stratégie
- [x] Page « Méthode Buffett » : 3 tests (bénéfices, cash, dette) + vraie valeur + score /100, données Yahoo Finance à la demande

## Installation

```bash
pip install -e ".[dev]"          # cœur + tests
pip install -e ".[app]"          # interface Streamlit (inclut données Yahoo et optimisation)
pytest
```

## Interface

```bash
pip install -e ".[app]"
streamlit run src/quantlab/app/streamlit_app.py
```

Deux sources de données : **Simulé** (hors-ligne, reproductible via la seed) ou **Yahoo Finance**
(univers prédéfinis ou tickers libres, mis en cache). On compare plusieurs stratégies côte à côte :
courbes d'equity, drawdown, tableau de métriques (exportable en CSV), poids dans le temps,
frontière efficiente et corrélations. Les vues Black-Litterman se saisissent dans un tableau.

### Page « Méthode Buffett »

Dans la barre latérale de l'app, l'onglet **Méthode Buffett** permet de chercher une entreprise par
son nom (ou ticker), de récupérer ses états financiers sur Yahoo Finance à ce moment-là, puis
d'afficher un score /100 et une décision (Acheter / Surveiller / Éviter) :

- **Bénéfices** : résultat net positif chaque année (4 derniers exercices) ;
- **Cash** : free cash flow positif chaque année ;
- **Dette** : couverture des intérêts (EBIT / intérêts) ≥ 3x OK, 1-3x attention, < 1x échec ;
- **Vraie valeur** : cash futur actualisé (taux, croissance réglables) moins la dette nette, par action,
  comparée au cours (marge de sécurité, P/B).

Un test raté force « Éviter », quel que soit le prix. Les banques et assurances sont exclues (le free
cash flow et la dette n'y ont pas le même sens). Outil pédagogique, pas un conseil en investissement.
Utilisable aussi en code : `from quantlab.buffett import analyze` et
`quantlab.buffett.provider.fetch_fundamentals("MC.PA")`.

### Onglet « M&A » (`quantlab.valuation`)

Valorisation d'entreprise comme en banque d'affaires, pour une société cotée (comptes, cours, bêta et
comparables suggérés via Yahoo Finance, petites valeurs comprises) ou n'importe quelle société
(saisie dans un tableau ou import d'un modèle Excel/CSV téléchargeable) :

- **DCF** : projection du flux disponible (EBIT après impôt + amortissements - capex - hausse du
  BFR), croissance convergeant vers le taux à l'infini, WACC par le CAPM avec prime de taille,
  valeur terminale de Gordon ou multiple de sortie, convention de milieu d'année, table de
  sensibilité WACC × croissance, passage aux fonds propres (dette nette, minoritaires, décote
  d'illiquidité pour une non cotée) ;
- **comparables boursiers** : VE/EBITDA, VE/CA, PER (médiane et quartiles, valeurs aberrantes
  exclues) ; le bêta médian des comparables sert pour une société non cotée ;
- **transactions précédentes** saisies à la main ;
- **LBO** : prix maximal payable par un fonds pour un TRI de 20 à 25 %, tableau de remboursement ;
- **football field** et fourchette centrale de valeur des fonds propres, prix d'acquisition indicatif
  avec prime de contrôle.

**Sociétés non cotées françaises** (`quantlab.valuation.inpi`) : recherche par nom ou SIREN via l'API
publique Recherche d'entreprises, puis comptes annuels publics (bilans saisis depuis 2017) via l'API
Entreprises de l'INPI. Les codes de la liasse fiscale (comptes complets et simplifiés) sont
convertis en chiffre d'affaires, EBITDA, résultat net, dette et trésorerie ; le capex est approché
par les amortissements et le BFR mis à 0 (non publiés), modifiables avant valorisation.
Identifiants dans les secrets Streamlit (jamais dans le code) :

```toml
# Streamlit Cloud : Settings > Secrets ; en local : .streamlit/secrets.toml (ignoré par Git)
[inpi]
username = "email-du-compte-data.inpi.fr"
password = "mot-de-passe"
```

### Onglet « Pricer d'options » (`quantlab.options`)

Prix et sensibilités d'une option sur action (call ou put, européenne ou américaine, position
acheteuse ou vendeuse), avec trois méthodes qui se vérifient entre elles :

- **Black-Scholes-Merton** (avec dividende continu) : prix exact et grecques analytiques ;
- **arbre binomial** de Cox-Ross-Rubinstein, avec exercice anticipé pour l'américaine (bascule sur
  Jarrow-Rudd si la volatilité est trop faible pour que l'arbre reste stable) ;
- **Monte-Carlo** avec variables antithétiques et variable de contrôle (erreur type et intervalle
  à 95 %), et **Longstaff-Schwartz** pour l'américaine.

Grecques (delta, gamma, vega par point, theta par jour, rho par point), **volatilité implicite**
(bissection sécurisée + Newton, refus des prix hors bornes de non-arbitrage), parité call-put
vérifiée, profil de gain, grecques selon le cours, sensibilité à la volatilité, convergence des
méthodes. Le cours, la volatilité historique et le rendement du dividende d'une action peuvent être
récupérés sur Yahoo Finance. Les options ne sont pas éligibles au PEA : outil pour apprendre.

### Annonces légales BODACC (`quantlab.valuation.bodacc`)

Open data libre, **sans compte ni clé** (API Opendatasoft, jeu `annonces-commerciales`). Le BODACC
ne publie aucun chiffre comptable : il complète l'INPI sur trois points, dans l'onglet M&A.

- **Procédures collectives** : sauvegarde, redressement, liquidation, plan. Une procédure en cours
  déclenche une alerte avant tout calcul, puisqu'un DCF n'a alors plus de sens. Le dernier jugement
  décide : une clôture lève l'alerte, une liquidation la rend sévère.
- **Dépôts de comptes** : dit si les comptes ont été déposés et s'ils sont accompagnés d'une
  déclaration de confidentialité (article L. 232-25). Explique précisément pourquoi l'INPI ne
  renvoie parfois aucun chiffre.
- **Ventes et cessions** : cessions de fonds de commerce avec leur prix, cherchables par activité,
  département et période. L'annonce ne publiant ni chiffre d'affaires ni EBITDA, on en tire une
  **fourchette de prix** (médiane et quartiles), pas des multiples.

Le BODACC est un bonus : une panne ou une réponse inattendue n'interrompt jamais la valorisation.

### Scores de santé financière (`quantlab.quality`)

- **Piotroski (F-score, /9)** : 9 critères comparés à l'année précédente. Rentabilité (ROA > 0,
  cash d'exploitation > 0, ROA en hausse, cash > bénéfice), structure (dette long terme en baisse,
  liquidité en hausse, pas de dilution), efficacité (marge brute et rotation de l'actif en hausse).
  Critères sans données ignorés, score ramené sur 9 si au moins 6 sont calculables.
- **Altman (Z-score)** : risque de faillite. > 2,99 zone sûre, 1,81-2,99 zone grise, < 1,81 zone
  de détresse. Conçu pour l'industrie, souvent bas pour les services aux collectivités, télécoms
  et distributeurs.

Affichés dans les onglets Méthode Buffett, Opportunités et quantlab tool. Un Piotroski de 2/9 ou
moins écarte l'action. Sur les données réelles, la plupart des grandes valeurs européennes
(services aux collectivités, BTP, télécoms, distribution) tombent sous 1,81 avec Altman : il est
donc affiché à titre indicatif, ne compte pas dans le score et n'alerte que s'il confirme un
Piotroski de 4/9 ou moins.

### Envoi par e-mail (`quantlab.deals.mailer`)

Chaque soir de semaine, après la clôture, la tâche GitHub envoie le récapitulatif (HTML + texte
brut, mêmes informations que l'onglet). **GitHub Actions bloque le SMTP sortant** : l'envoi passe
donc par une API HTTPS (Brevo par défaut, 300 messages/jour gratuits). Le SMTP reste disponible
pour un lancement depuis un poste local, avec bascule automatique 465 ↔ 587.

Secrets GitHub (Settings → Secrets and variables → Actions) :

| Secret | Rôle |
|---|---|
| `MAIL_API_KEY` | clé d'API du service d'envoi (active le mode HTTPS) |
| `MAIL_FROM` | adresse d'expédition, validée chez le fournisseur |
| `MAIL_TO` | destinataire(s), séparés par des virgules |
| `MAIL_USERNAME` / `MAIL_PASSWORD` | identifiants SMTP, pour un envoi hors GitHub |

`MAIL_API_URL` choisit le fournisseur : Brevo par défaut, ou `https://api.resend.com/emails` pour
Resend (le format de requête et l'en-tête d'authentification s'adaptent automatiquement). La clé
n'apparaît jamais dans les journaux ni dans les messages d'erreur.

### Onglet « quantlab tool » (bonnes affaires du jour)

L'onglet qui combine tout. Chaque matin de semaine, une tâche GitHub Actions
(`.github/workflows/daily-deals.yml`) lance `python -m quantlab.deals` et enregistre le résultat
dans `data/deals/latest.json` (plus une copie datée dans `data/deals/history/` pour mesurer
plus tard ce que sont devenues les recommandations) ; la page l'affiche instantanément (sinon elle calcule à la première
visite du jour, 1 à 3 minutes, et garde le résultat pour la journée).

Pour chaque action éligible PEA : filtre Buffett (3 tests + sous la vraie valeur), puis
**score /100 = 35 % Buffett + 15 % qualité (Piotroski) + 20 % technique + 20 % scénarios + 10 % actualités**. La page affiche
les actions au-dessus d'un seuil (60 par défaut) avec logo, cours, prix d'achat max, prix médian
des scénarios à 1 an (et sa fourchette), les raisons d'acheter maintenant, les points de vigilance,
un backtest « suivre la tendance vs garder », les mesures de risque (volatilité, pire baisse, bêta,
Sharpe, rendement du cash) et les titres Google News des 7 derniers jours avec leur ton.

Ce sont des pistes à étudier, pas des conseils en investissement.

### Page « Opportunités »

Scanne à la demande un univers d'actions éligibles au PEA (CAC 40, grandes valeurs zone euro,
moyennes valeurs françaises, ou ta propre liste) et combine deux analyses :

- **Fondamentaux (méthode Buffett)** : quoi acheter et à quel prix. Prix d'achat max = vraie valeur
  x (1 - marge de sécurité, 30 % par défaut). Catégories : 🟢 opportunité, 🟠 à surveiller,
  🔵 trop chère, 🔴 écartée, ⚪ banques/assurances (score technique seul).
- **Analyse technique** (`quantlab.indicators`) : quand acheter. Score /100 = tendance /40
  (moyennes 50/200 j, momentum 12-1), MACD /20, timing /30 (RSI, Bollinger, stochastique, divisé
  par deux en tendance baissière), volume /10. Fibonacci et supports/résistances tracés à la main
  sont exclus (peu de preuves, très subjectifs).

Score global = poids x Buffett + (1 - poids) x technique (60/40 par défaut, réglable). Un graphique
par action affiche cours, moyennes mobiles, Bollinger, RSI et MACD. Récap téléchargeable en CSV.

Listes indicatives (la composition des indices change). Outil de tri pour savoir quoi étudier,
pas un conseil en investissement.

### Page « Scénarios »

Pour chaque stratégie choisie, la page simule des milliers d'avenirs possibles à **6 mois, 1 an et
5 ans** : elle rebat au hasard, par blocs d'environ un mois, les rendements quotidiens passés de la
stratégie (frais inclus). Elle affiche un scénario médian, un mauvais et un bon cas (10e et 90e
centiles), la probabilité de perte et celle de subir une baisse d'au moins 20 %. Le rendement
supposé peut être réduit ou annulé, car le rendement passé est en partie dû à la chance.

**Ce ne sont pas des prédictions** : l'avenir est supposé ressembler au passé observé, et plus
l'historique est court, moins les chiffres sont fiables (surtout à 5 ans).
Utilisable en code : `from quantlab.scenarios import simulate_equity_paths, summarize_horizon`.

## Exemple

```python
from quantlab import BacktestConfig, MovingAverageCrossover, run_backtest
from quantlab.data import simulate_prices

prices = simulate_prices(n_days=2000, n_assets=4, seed=42)
cfg = BacktestConfig(commission_bps=5, slippage_bps=2, rebalance="ME")
result = run_backtest(prices, MovingAverageCrossover(fast=50, slow=200), cfg)
print(result.stats())
```

Optimisation de portefeuille, utilisable seule ou comme stratégie du backtester :

```python
from quantlab.portfolio import OptimizedPortfolio, ledoit_wolf, risk_parity

cov = ledoit_wolf(prices.pct_change().dropna())[0] * 252
print(risk_parity(cov))

result = run_backtest(prices, OptimizedPortfolio("risk_parity", lookback=252, step=21), cfg)
```

Black-Litterman avec des vues (rendements annualisés) :

```python
from quantlab.portfolio import AbsoluteView, RelativeView, black_litterman_weights

views = [
    AbsoluteView("AAPL", q=0.10, confidence=0.6),
    RelativeView(long="MSFT", short="GOOGL", q=0.03, confidence=0.4),
]
w = black_litterman_weights(cov, market_weights, views, tau=0.05, risk_aversion=2.5)
```

Avec de vraies données : `quantlab.data.load_prices(["AAPL", "MSFT"], start="2015-01-01")`
(prix ajustés, mis en cache en parquet).

## Conventions de rigueur

- **Pas de look-ahead** : une stratégie ne voit que les prix jusqu'à la clôture de t ;
  `execution_lag >= 1` est imposé.
- **Coûts** : commission + slippage en bps, appliqués au turnover (y compris l'entrée initiale).
- **Reproductibilité** : seeds fixes, données en cache, dépendances dans `pyproject.toml`.
- **Limites connues** : biais de survie si l'univers est composé des constituants actuels d'un
  indice ; les résultats passés ne préjugent pas des résultats futurs.

## Structure

```
src/quantlab/
├── data/        # chargement (yfinance + cache) et prix simulés
├── strategies/  # interface Strategy + implémentations
├── portfolio/   # covariance (Ledoit-Wolf), optimiseurs, stratégie ré-optimisée
├── backtest/    # moteur et configuration des coûts
├── metrics/     # métriques de performance et de risque
└── app/         # interface Streamlit (services testables + UI)
tests/
```
