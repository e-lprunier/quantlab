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
- [ ] Interface Streamlit (choix de l'univers, stratégie, coûts)

## Installation

```bash
pip install -e ".[dev]"          # cœur + tests
pip install -e ".[data,app,optim]"  # données Yahoo, interface, optimisation
pytest
```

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
└── metrics/     # métriques de performance et de risque
tests/
```
