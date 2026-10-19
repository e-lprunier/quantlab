# quantlab

Backtesting de stratégies et optimisation de portefeuille, en Python, reproductible.

## État du projet

- [x] Moteur de backtest vectorisé (sans look-ahead, coûts de transaction, rebalancement)
- [x] Métriques : rendement annualisé, volatilité, Sharpe, Sortino, max drawdown, Calmar, turnover
- [x] Stratégie : croisement de moyennes mobiles
- [x] Stratégies momentum (12-1, coupe transversale) et value (score fondamental point-in-time)
- [ ] Optimisation : Markowitz, risk parity, Black-Litterman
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
├── backtest/    # moteur et configuration des coûts
└── metrics/     # métriques de performance et de risque
tests/
```
