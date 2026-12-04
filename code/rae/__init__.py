"""Regime-Aware Optimal Execution (RAE): research code.

Modules
-------
data      download and cache daily OHLCV data, build features
regimes   Gaussian HMM regimes (fit, BIC selection, forward filter)
ac        classic Almgren-Chriss (discrete time, closed form)
regime_ac regime-switching Almgren-Chriss (backward Riccati recursion per regime)
sim       Monte Carlo execution simulator with regime switching
metrics   shortfall statistics (mean, std, CVaR) and tests
"""
