"""
Macro-Informed Portfolio Allocation – Boosted Version
====================================================


Strategies (all monthly rebalanced on the same universe)
-------------------------------------------------------
- MV: Mean–Variance with an ensemble µ (36m & 12m means), shrink & cap
- CMV: Conditional MV with RidgeCV on macro features (levels + changes), shrink & cap
- BL: Black–Litterman with dynamic confidence (Omega ∝ PΣPᵀ scaled by macro signal)
- REGIME: 3‑cluster regimes blended 30% with a macro anchor for stability
- ANCHOR: Macro anchor portfolio used as a prior via L2 penalty (unchanged core)
- SCEN_CVaR: Scenario CVaR with **macro+momentum weighted bootstrap**, α=0.90 (more offensive)

Data source
-----------
- Prices from Stooq via pandas-datareader (EOD Close). We resample monthly.

Run
---
    pip install pandas-datareader pandas numpy scikit-learn cvxpy matplotlib ecos scs osqp
    python macro_portfolio_backtest_boosted.py

Price returns are used (no dividends).
"""

from sklearn.linear_model import LogisticRegression
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

# Data reader (Stooq)
from pandas_datareader import data as pdr

# Optimization
import cvxpy as cp

# ML
from sklearn.linear_model import RidgeCV
from sklearn.cluster import KMeans

# =============================================================================
# Helpers: returns, covariances, shrinkage
# =============================================================================

def to_monthly_prices(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample('M').last()

def to_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff().dropna(how='all')


def annualize_returns(rets: pd.DataFrame, periods_per_year: int = 12) -> pd.Series:
    return rets.mean() * periods_per_year


def annualize_cov(rets: pd.DataFrame, periods_per_year: int = 12) -> pd.DataFrame:
    return rets.cov() * periods_per_year


def shrink_to_diag(S: pd.DataFrame, alpha: float = 0.2) -> pd.DataFrame:
    D = np.diag(np.diag(S.values))
    S_shrunk = (1 - alpha) * S.values + alpha * D
    return pd.DataFrame(S_shrunk, index=S.index, columns=S.columns)


def ewma_cov(rets: pd.DataFrame, halflife: float = 6.0, periods_per_year: int = 12) -> pd.DataFrame:
    lam = np.exp(-np.log(2) / halflife)
    X = rets.values
    n, k = X.shape
    S = np.zeros((k, k))
    for t in range(n):
        x = X[t : t + 1].T
        S = lam * S + (1 - lam) * (x @ x.T)
    return pd.DataFrame(S * periods_per_year, index=rets.columns, columns=rets.columns)


STRATEGY_LIST = ['MV','CMV','BL','REGIME','ANCHOR','SCEN_CVaR']
STRATEGY_TO_ID = {s:i for i,s in enumerate(STRATEGY_LIST)}
ID_TO_STRATEGY = {i:s for s,i in STRATEGY_TO_ID.items()}

def meta_utility(r: float, eta: float = 2.0) -> float:
    """
    Utilité d'un rendement mensuel r : r - eta * max(0, -r)
    (on pénalise davantage les mois négatifs).
    """
    return r - eta * max(0.0, -r)




def build_meta_feature_row(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame) -> np.ndarray:
    """
    Features méta au temps t (pas de look-ahead) = macro z-scores (déjà construits)
    + indicateurs techniques simples sur tes actifs :
      - vol SPY 6m
      - corr 6m eq/bond (SPY, IEF)
      - breadth 6m (part d'actifs avec mom6 > 0)
      - mom 6m/12m sur SPY/IEF/DBC/GLD
      - drawdown 12m SPY
    """
    X = hist_feats.dropna()
    z = X.iloc[-1] if len(X) else pd.Series(dtype=float)

    # 1) Macro (mêmes noms que build_macro_features)
    def zget(k): return float(z.get(k, 0.0))
    feats_macro = [zget('risk_on'), zget('curve'), zget('credit'), zget('infl'), zget('commod')]

    # 2) Indics marché
    def mom(series, n):
        s = series.dropna()
        return float(s.tail(n).sum()) if len(s) >= n else 0.0

    cols = hist_rets.columns
    # vols / corr 6m
    if 'SPY' in cols:
        vol6 = float(hist_rets['SPY'].tail(6).std()) if len(hist_rets['SPY']) >= 6 else 0.0
        dd12 = 0.0
        if len(hist_rets['SPY']) >= 12:
            # drawdown 12m basé sur l'indice cumulé
            G = np.exp(hist_rets['SPY'].tail(12).cumsum())
            dd12 = float(G / G.cummax() - 1.0).min()
    else:
        vol6, dd12 = 0.0, 0.0

    if 'SPY' in cols and 'IEF' in cols and len(hist_rets) >= 6:
        corr6 = float(hist_rets[['SPY','IEF']].tail(6).corr().iloc[0,1])
    else:
        corr6 = 0.0

    # breadth 6m : part d'actifs avec momentum 6m > 0
    if len(hist_rets) >= 6:
        mom6_all = hist_rets.tail(6).sum()
        breadth6 = float((mom6_all > 0).mean())
    else:
        breadth6 = 0.0

    # momentum 6/12m actifs clés
    feats_mom = []
    for sym in ['SPY','IEF','DBC','GLD']:
        if sym in cols:
            feats_mom += [mom(hist_rets[sym], 6), mom(hist_rets[sym], 12)]
        else:
            feats_mom += [0.0, 0.0]

    x = np.array(feats_macro + feats_mom + [vol6, corr6, breadth6, dd12], dtype=float)
    return x



# =============================================================================
# Optimizers and constraints
# =============================================================================
@dataclass
class Constraints:
    w_min: float = 0.0
    w_max: float = 0.50  # allow more concentration when signals are strong
    leverage_max: Optional[float] = 1.0  # pre-optimization leverage cap (overlay can add leverage)

@dataclass
class Regularization:
    l2_penalty: float = 0.0
    l1_penalty: float = 0.0
    turnover_penalty: float = 0.0
    # anchor term strength; if >0 you must pass w_anchor to the solver
    anchor_penalty: float = 0.0



# =============================================================================
# Overlays (trend & volatility targeting)
# =============================================================================

@dataclass
class OverlayConfig:
    use_trend_overlay: bool = True
    mom_lookback_months: int = 12
    mom_threshold: float = 0.0  # gate on cumulative 12m log return
    use_vol_targeting: bool = True
    target_vol_ann: float = 0.12
    leverage_cap: float = 1.5


def _compute_momentum_signal(hist_rets: pd.DataFrame, lookback: int = 12) -> pd.Series:
    if hist_rets.shape[0] < lookback:
        return pd.Series(0.0, index=hist_rets.columns)
    return hist_rets.tail(lookback).sum()


def apply_overlays(
    w: pd.Series,
    Sigma_ann: pd.DataFrame,
    overlays: OverlayConfig,
    mom_sig: Optional[pd.Series] = None,
) -> pd.Series:
    w2 = w.copy()
    # Trend overlay (binary gate)
    if overlays.use_trend_overlay and mom_sig is not None:
        gate = (mom_sig.reindex(w2.index).fillna(0.0) > overlays.mom_threshold).astype(float)
        if gate.sum() == 0:
            gate[:] = 1.0
        w2 = w2 * gate
        s = w2.sum()
        if s > 0:
            w2 = w2 / s
    # Vol targeting
    if overlays.use_vol_targeting:
        S = Sigma_ann.loc[w2.index, w2.index].values
        port_var = float(w2.values @ S @ w2.values)
        port_vol = np.sqrt(max(port_var, 1e-12))
        scale = overlays.target_vol_ann / port_vol
        abs1 = float(np.abs(w2).sum())
        if abs1 * scale > overlays.leverage_cap:
            scale = overlays.leverage_cap / max(abs1, 1e-12)
        w2 = w2 * max(0.0, scale)
    return w2

# =============================================================================
# Data: universe and macro proxies
# =============================================================================

UNIVERSE = [
    # Equities
    'SPY',   # US equities
    'VEA',   # Developed ex-US
    'EEM',   # Emerging markets
    # Bonds / Credit
    'IEF',   # 7-10Y Treasuries
    'LQD',   # IG Credit
    'HYG',   # High Yield
    'TIP',   # TIPS (real rates / inflation hedge)
    # Alternatives / Real assets
    'GLD',   # Gold
    'DBC',   # Broad commodities
    'VNQ',   # US REITs
    # Cash proxy
    'BIL',   # 1-3M T-Bills
]

MACRO_TICKERS = list(set(UNIVERSE + ['SHY', 'XLY', 'XLP', 'UUP']))


def download_prices(tickers: List[str], start: str, end: str) -> pd.DataFrame:
    """Download EOD Close prices from Stooq via pandas-datareader.
    Tries both 'TICKER' and 'TICKER.US'. Returns a wide DataFrame (Date x Tickers).
    """
    frames = []
    for t in tickers:
        tried = []
        got_it = False
        for sym in (t, f"{t}.US"):
            tried.append(sym)
            try:
                df = pdr.DataReader(sym, 'stooq', start=start, end=end)
                if df is None or df.empty:
                    continue
                df = df.sort_index()
                if 'Close' not in df.columns:
                    continue
                s = df['Close'].astype(float).rename(t)
                frames.append(s)
                got_it = True
                break
            except Exception:
                continue
        if not got_it:
            print(f"[WARN] Stooq: no data for {t} (tried {tried})")
    if not frames:
        raise RuntimeError("Stooq returned no data for requested tickers.")
    px = pd.concat(frames, axis=1)
    px = px.dropna(axis=1, how='all').dropna(axis=0, how='all')
    px = px.loc[str(start):str(end)]
    px = pd.concat(frames, axis=1).dropna(how='all')
    return px



def build_macro_features(prices_m: pd.DataFrame) -> pd.DataFrame:
    """Construct macro features from market proxies using 36m rolling z-scores.
    Features (all logs):
      - risk_on  = log(XLY/XLP)
      - curve    = log(IEF/SHY)
      - credit   = log(HYG/IEF)
      - infl     = log(TIP/IEF)
      - commod   = log(DBC/IEF)
      - dollar   = log(UUP) (proxy for broad USD)
    We also append 1m changes of each feature. All features are shifted by 1 month.
    """
    feats = {}
    def zscore(x: pd.Series, win: int=36) -> pd.Series:
        m = x.rolling(win).mean()
        s = x.rolling(win).std()
        return (x - m) / s

    def safe_log_ratio(a: str, b: Optional[str] = None) -> pd.Series:
        if a not in prices_m:
            return pd.Series(index=prices_m.index, dtype=float)
        s = np.log(prices_m[a]) if b is None else np.log(prices_m[a] / prices_m[b])
        return s

    feats['risk_on'] = zscore(safe_log_ratio('XLY','XLP'))
    feats['curve']   = zscore(safe_log_ratio('IEF','SHY'))
    feats['credit']  = zscore(safe_log_ratio('HYG','IEF'))
    feats['infl']    = zscore(safe_log_ratio('TIP','IEF'))
    feats['commod']  = zscore(safe_log_ratio('DBC','IEF'))
    feats['dollar']  = zscore(safe_log_ratio('UUP', None))

    Z = pd.DataFrame(feats)
    Zchg = Z.diff().add_suffix('_chg')
    Z = pd.concat([Z, Zchg], axis=1).shift(1)  # avoid look-ahead
    return Z

# =============================================================================
# Strategy blocks (now with improvements)
# =============================================================================

def mv_baseline(hist_rets: pd.DataFrame, risk_aversion: float, cons: Constraints, reg: Regularization, w_prev: Optional[pd.Series]) -> pd.Series:
    # Ensemble µ: blend long-term and recent means + shrink & cap
    mu36 = annualize_returns(hist_rets)
    mu12 = hist_rets.tail(12).mean() * 12.0 if hist_rets.shape[0] >= 12 else mu36
    mu_raw = 0.5 * mu36 + 0.5 * mu12
    mu_ann = (0.6 * mu_raw).clip(-0.20, 0.20)  # shrink to 0 and cap
    Sigma_ann = shrink_to_diag(annualize_cov(hist_rets), alpha=0.2)
    opt = MeanVarianceOptimizer(risk_aversion=risk_aversion)
    return opt.solve(mu_ann, Sigma_ann, cons, reg, w_prev=w_prev)


def cmv_macro(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame, cons: Constraints, reg: Regularization, w_prev: Optional[pd.Series], risk_aversion: float=3.0) -> pd.Series:
    X0 = hist_feats.dropna()
    if len(X0) < 24:
        return mv_baseline(hist_rets, risk_aversion, cons, reg, w_prev)
    X = X0.copy()
    Y = hist_rets.loc[X.index]

    mu_pred = {}
    alphas = np.logspace(-2, 1, 6)
    for col in Y.columns:
        y = Y[col]
        idx = X.index.intersection(y.index)
        if len(idx) < 24:
            mu_pred[col] = Y[col].mean()
            continue
        model = RidgeCV(alphas=alphas, fit_intercept=True)
        model.fit(X.loc[idx].values, y.loc[idx].values)
        x_t = X.iloc[[-1]].values
        mu_pred[col] = float(model.predict(x_t)) * 12.0

    mu_ann = pd.Series(mu_pred).reindex(hist_rets.columns).fillna(0.0)
    mu_ann = (0.6 * mu_ann).clip(-0.20, 0.20)
    Sigma_ann = shrink_to_diag(annualize_cov(hist_rets), alpha=0.2)
    opt = MeanVarianceOptimizer(risk_aversion=risk_aversion)
    return opt.solve(mu_ann, Sigma_ann, cons, reg, w_prev=w_prev)


def black_litterman_macro(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame, cons: Constraints, reg: Regularization, w_prev: Optional[pd.Series], risk_aversion: float=3.0) -> pd.Series:
    assets = list(hist_rets.columns)
    k = len(assets)
    w_mkt = pd.Series(1.0/k, index=assets)  # proxy equilibrium (could be cap-weighted)
    Sigma_ann = shrink_to_diag(annualize_cov(hist_rets), alpha=0.2)
    delta = risk_aversion
    pi = delta * (Sigma_ann @ w_mkt)

    X = hist_feats.dropna()
    if len(X) < 12:
        mu_ann = annualize_returns(hist_rets)
        opt = MeanVarianceOptimizer(risk_aversion=risk_aversion)
        return opt.solve(mu_ann, Sigma_ann, cons, reg, w_prev=w_prev)
    z = X.iloc[-1]

    # Macro relative views
    v1_strength = float(np.tanh(abs(z.get('risk_on', 0.0)) / 1.5))
    v1_sign = 1.0 if z.get('risk_on', 0.0) > 0 else -1.0
    v1 = 0.03 * v1_strength * v1_sign

    v2_strength = float(np.tanh(abs(z.get('infl', 0.0)) / 1.5))
    v2_sign = 1.0 if z.get('infl', 0.0) > 0 else -1.0
    v2 = 0.025 * v2_strength * v2_sign

    P = pd.DataFrame(0.0, index=['view1','view2'], columns=assets)
    if 'SPY' in assets and 'IEF' in assets:
        P.loc['view1','SPY'] = 1.0; P.loc['view1','IEF'] = -1.0
    if 'DBC' in assets: P.loc['view2','DBC'] += 0.5
    if 'GLD' in assets: P.loc['view2','GLD'] += 0.5
    if 'LQD' in assets: P.loc['view2','LQD'] += -1.0

    Q = pd.Series({'view1': v1, 'view2': v2})

    # Confidence (Omega) scaled to PΣPᵀ; smaller when |signal| is large
    tau = 0.05
    C = P.values @ Sigma_ann.values @ P.values.T
    s1 = 0.5 / (1e-3 + abs(z.get('risk_on',0.0)))
    s2 = 0.5 / (1e-3 + abs(z.get('infl',0.0)))
    Omega = np.diag([max(1e-6, s1*C[0,0]), max(1e-6, s2*C[1,1])])

    Sigma = Sigma_ann.values
    Pm = P.values
    A = np.linalg.inv(tau * Sigma)
    middle = np.linalg.inv(A + Pm.T @ np.linalg.inv(Omega) @ Pm)
    rhs = A @ pi.values + Pm.T @ np.linalg.inv(Omega) @ Q.values
    mu_bl = pd.Series(middle @ rhs, index=assets)

    opt = MeanVarianceOptimizer(risk_aversion=risk_aversion)
    return opt.solve(mu_bl, Sigma_ann, cons, reg, w_prev=w_prev)


def macro_anchor_mv(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame, cons: Constraints, reg: Regularization, w_prev: Optional[pd.Series], risk_aversion: float=3.0) -> pd.Series:
    assets = list(hist_rets.columns)
    mu_ann = annualize_returns(hist_rets)
    Sigma_ann = shrink_to_diag(annualize_cov(hist_rets), alpha=0.2)

    X = hist_feats.dropna()
    if len(X) == 0:
        w_star = pd.Series(1.0/len(assets), index=assets)
    else:
        z = X.iloc[-1]
        risk_on = z.get('risk_on', 0.0)
        infl = z.get('infl', 0.0)
        cats = {
            'EQ': [a for a in assets if a in ['SPY','VEA','EEM','VNQ']],
            'BND': [a for a in assets if a in ['IEF','LQD']],
            'HY': [a for a in assets if a in ['HYG']],
            'TIPS': [a for a in assets if a in ['TIP']],
            'CMD': [a for a in assets if a in ['DBC','GLD']],
            'CASH': [a for a in assets if a in ['BIL']],
        }
        allocs = {'EQ':0.35,'BND':0.30,'HY':0.10,'TIPS':0.10,'CMD':0.10,'CASH':0.05}
        if risk_on >= 0 and infl < 0:  # Goldilocks
            allocs['EQ'] += 0.05; allocs['BND'] += 0.05; allocs['CMD'] -= 0.05
        elif risk_on >= 0 and infl >= 0:  # Reflation
            allocs['EQ'] += 0.05; allocs['CMD'] += 0.05; allocs['BND'] -= 0.05
        elif risk_on < 0 and infl < 0:  # Slowdown
            allocs['BND'] += 0.05; allocs['CASH'] += 0.05; allocs['EQ'] -= 0.05
        else:  # Stagflation
            allocs['CMD'] += 0.05; allocs['TIPS'] += 0.05; allocs['EQ'] -= 0.05
        total = sum(allocs.values())
        for k in allocs: allocs[k] /= total
        w_star = pd.Series(0.0, index=assets)
        for k, names in cats.items():
            if len(names) == 0: continue
            w_star[names] = allocs[k] / len(names)

    opt = MeanVarianceOptimizer(risk_aversion=risk_aversion)
    reg2 = Regularization(l2_penalty=reg.l2_penalty, l1_penalty=reg.l1_penalty,
                          turnover_penalty=reg.turnover_penalty, anchor_penalty=5.0)
    return opt.solve(mu_ann, Sigma_ann, cons, reg2, w_prev=w_prev, w_anchor=w_star)


def regimes_mv(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame, cons: Constraints, reg: Regularization, w_prev: Optional[pd.Series], risk_aversion: float=3.0) -> pd.Series:
    X = hist_feats.dropna()
    if len(X) < 24:
        return mv_baseline(hist_rets, risk_aversion, cons, reg, w_prev)

    km = KMeans(n_clusters=3, n_init=10, random_state=0)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_

    x_t = X.iloc[[-1]].values
    dists = np.linalg.norm(centers - x_t, axis=1)
    weights = np.exp(-dists**2 / (2 * 1.0**2))
    p = weights / weights.sum()

    Y = hist_rets.loc[X.index]
    mu_s, Sig_s = [], []
    for s in range(3):
        Ys = Y[labels == s]
        if len(Ys) < 18:
            mu_s.append(annualize_returns(Y))
            Sig_s.append(shrink_to_diag(annualize_cov(Y), alpha=0.2))
        else:
            mu_s.append(annualize_returns(Ys))
            Sig_s.append(shrink_to_diag(annualize_cov(Ys), alpha=0.2))
    assets = Y.columns
    mu_mix = sum(p[i]*mu_s[i] for i in range(3))
    Sigma_mix = sum(p[i]*Sig_s[i].values for i in range(3))
    Sigma_mix = pd.DataFrame(Sigma_mix, index=assets, columns=assets)

    # Solve and blend with macro anchor (30%)
    opt = MeanVarianceOptimizer(risk_aversion=risk_aversion)
    w_rg = opt.solve(mu_mix, Sigma_mix, cons, reg, w_prev=w_prev)
    w_star = macro_anchor_mv(hist_rets, hist_feats, cons, reg, w_prev=None, risk_aversion=risk_aversion)
    return 0.7 * w_rg + 0.3 * w_star


def scenario_cvar(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame,
                  cons: Constraints, reg: Regularization,
                  w_prev: Optional[pd.Series]) -> pd.Series:
    """
    CVaR with macro-weighted bootstrap. Robust to NaNs:
    - drop NaN/inf in features
    - if not enough clean rows, use dummy feature to keep shapes consistent
    - ensure probabilities are finite, non-negative, sum to 1 (fallback = uniform)
    """
    # 1) Features propres
    Xraw = hist_feats.replace([np.inf, -np.inf], np.nan)
    valid_cols = Xraw.columns[Xraw.notna().sum() > 0]  # garde colonnes qui ont au moins une valeur
    X = Xraw[valid_cols].dropna(how="any")             # lignes sans aucun NaN
    if len(X) < 12:
        # Pas assez de lignes propres -> dummy feature
        X = pd.DataFrame(0.0, index=hist_rets.index, columns=["dummy"])

    # 2) Aligner retours/scénarios
    Y = hist_rets.loc[X.index]
    if Y.shape[0] < 5:
        raise RuntimeError("CVaR: not enough return history aligned with features.")

    # 3) Poids de similarité macro (RBF) vis-à-vis du dernier point
    x_t = X.iloc[[-1]].values
    diffs = X - x_t
    dist2 = (diffs**2).sum(axis=1)
    # Nettoyage distances -> poids
    dist2 = pd.to_numeric(dist2, errors="coerce").replace([np.inf, -np.inf], np.nan)
    # si tout NaN, mettre 0
    if dist2.isna().all():
        dist2 = pd.Series(0.0, index=X.index)
    w = np.exp(-dist2 / 2.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    s = float(w.sum())
    if not np.isfinite(s) or s <= 0:
        # fallback : uniforme
        w = pd.Series(1.0 / len(X), index=X.index)
    else:
        w = w / s
    # s'assurer de l’alignement exact avec Y
    w = w.reindex(Y.index).fillna(0.0)
    s = float(w.sum())
    if s <= 0:
        w[:] = 1.0 / len(w)
    else:
        w /= s

    # 4) Tirage de scénarios
    T = 500
    idx = np.random.choice(len(Y), size=T, replace=True, p=w.to_numpy())
    scen = Y.iloc[idx].replace([np.inf, -np.inf], np.nan).dropna(how="any")

    # 5) Optimisation CVaR (garde un petit L2 implicite côté solveur)
    opt = CVaROptimizer(alpha=0.95)
    return opt.solve(scen, cons, reg, w_prev=w_prev)


# =============================================================================
# Backtest engine
# =============================================================================
@dataclass
class BTConfig:
    start: str = '2010-01-01'
    end: str = '2024-12-31'
    lookback_months: int = 36
    risk_aversion: float = 3.0
    cons: Constraints = Constraints(w_min=0.0, w_max=0.50, leverage_max=1.0)
    reg: Regularization = Regularization(l2_penalty=1e-3, turnover_penalty=0.01)
    overlay: OverlayConfig = OverlayConfig()


# ======================================================================
# 1) META BANDIT : Ridge par stratégie -> utilité prédite -> softmax mix
# ======================================================================
def run_backtest_meta_bandit(cfg: BTConfig):
    from sklearn.linear_model import Ridge

    def build_meta_x(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame) -> np.ndarray:
        X = hist_feats.dropna()
        z = X.iloc[-1] if len(X) else pd.Series(dtype=float)

        def zget(k): return float(z.get(k, 0.0))
        feats_macro = [zget('risk_on'), zget('curve'), zget('credit'), zget('infl'), zget('commod')]

        def mom(series, n):
            s = series.dropna()
            return float(s.tail(n).sum()) if len(s) >= n else 0.0

        cols = hist_rets.columns
        m_SPY6 = mom(hist_rets['SPY'], 6) if 'SPY' in cols else 0.0
        m_SPY12 = mom(hist_rets['SPY'], 12) if 'SPY' in cols else 0.0
        m_IEF6 = mom(hist_rets['IEF'], 6) if 'IEF' in cols else 0.0
        m_IEF12 = mom(hist_rets['IEF'], 12) if 'IEF' in cols else 0.0
        m_DBC6 = mom(hist_rets['DBC'], 6) if 'DBC' in cols else 0.0
        m_DBC12 = mom(hist_rets['DBC'], 12) if 'DBC' in cols else 0.0
        m_GLD6 = mom(hist_rets['GLD'], 6) if 'GLD' in cols else 0.0
        m_GLD12 = mom(hist_rets['GLD'], 12) if 'GLD' in cols else 0.0

        # vol 6m SPY, corr 6m SPY-IEF, breadth 6m, drawdown 12m SPY
        vol6 = float(hist_rets['SPY'].tail(6).std()) if 'SPY' in cols and len(hist_rets) >= 6 else 0.0
        if 'SPY' in cols and len(hist_rets) >= 12:
            G = np.exp(hist_rets['SPY'].tail(12).cumsum())
            dd12 = float((G / G.cummax() - 1.0).min())
        else:
            dd12 = 0.0
        corr6 = float(hist_rets[['SPY','IEF']].tail(6).corr().iloc[0,1]) if {'SPY','IEF'}.issubset(cols) and len(hist_rets)>=6 else 0.0
        breadth6 = float((hist_rets.tail(6).sum() > 0).mean()) if len(hist_rets) >= 6 else 0.0

        x = np.array(feats_macro + [m_SPY6,m_SPY12,m_IEF6,m_IEF12,m_DBC6,m_DBC12,m_GLD6,m_GLD12,
                                    vol6, corr6, breadth6, dd12], dtype=float)
        return x

    def softmax(a: np.ndarray) -> np.ndarray:
        a = a - np.max(a)
        e = np.exp(a)
        s = e.sum()
        return e / s if s > 0 else np.ones_like(e) / len(e)

    # --- data ---
    tickers = sorted(list(set(UNIVERSE + MACRO_TICKERS)))
    raw_prices = download_prices(tickers, start='2012-01-01', end=cfg.end)
    prices_m = to_monthly_prices(raw_prices).loc[:cfg.end]
    pxU = prices_m[UNIVERSE].dropna(how='all')
    rets = to_log_returns(pxU)
    Z = build_macro_features(prices_m)

    rets = rets.loc[cfg.start:cfg.end]
    Z = Z.loc[rets.index]
    dates = rets.index
    start_idx = cfg.lookback_months
    dates_bt = dates[start_idx:-1]

    base = ['MV','CMV','BL','REGIME','ANCHOR','SCEN_CVaR']
    strategies = base + ['META_BANDIT']
    weights = {k: [] for k in strategies}
    w_prev = {k: None for k in strategies}
    rets_dict = {k: [] for k in strategies}

    # apprentissage en ligne : X_hist et utilités par stratégie
    X_hist: List[np.ndarray] = []
    U_hist: Dict[str, List[float]] = {s: [] for s in base}
    MIN_TRAIN = 24
    TAU = 0.7     # température softmax
    BASE = 0.45   # confiance minimale pour s'écarter de MV
    ETA_LOSS = 2.0  # pénalité pertes dans l'utilité

    for d in dates_bt:
        hist = rets.loc[:d].tail(cfg.lookback_months)
        feats = Z.loc[:d].tail(cfg.lookback_months)

        w_MV  = mv_baseline(hist, cfg.risk_aversion, cfg.cons, cfg.reg, w_prev['MV'])
        w_CMV = cmv_macro(hist, feats, cfg.cons, cfg.reg, w_prev['CMV'], risk_aversion=cfg.risk_aversion)
        w_BL  = black_litterman_macro(hist, feats, cfg.cons, cfg.reg, w_prev['BL'], risk_aversion=cfg.risk_aversion)
        w_RG  = regimes_mv(hist, feats, cfg.cons, cfg.reg, w_prev['REGIME'], risk_aversion=cfg.risk_aversion)
        w_AN  = macro_anchor_mv(hist, feats, cfg.cons, cfg.reg, w_prev['ANCHOR'], risk_aversion=cfg.risk_aversion)
        w_SC  = scenario_cvar(hist, feats, cfg.cons, cfg.reg, w_prev['SCEN_CVaR'])
        cands = {'MV':w_MV,'CMV':w_CMV,'BL':w_BL,'REGIME':w_RG,'ANCHOR':w_AN,'SCEN_CVaR':w_SC}

        # META_BANDIT: prédire utilité par Ridge par stratégie et mixer
        x_t = build_meta_x(hist, feats)
        w_META = w_MV.copy()
        if len(X_hist) >= MIN_TRAIN:
            U_hat = []
            X_mat = np.vstack(X_hist)
            for s in base:
                y = np.array(U_hist[s])
                if len(y) == len(X_mat) and len(y) >= MIN_TRAIN:
                    model = Ridge(alpha=1.0, fit_intercept=True)
                    model.fit(X_mat, y)
                    U_hat.append(float(model.predict(x_t.reshape(1, -1))))
                else:
                    U_hat.append(0.0)
            U_hat = np.array(U_hat)
            p = softmax(U_hat / TAU)
            conf = float(p.max())
            lam = max(0.0, min(1.0, (conf - BASE) / (1.0 - BASE)))
            w_mix = sum(p[i]*cands[base[i]] for i in range(len(base)))
            w_mix = w_mix / max(1e-12, float(w_mix.sum()))
            w_META = (1 - lam)*w_MV + lam*w_mix
            w_META = w_META / max(1e-12, float(w_META.sum()))

        # log poids
        for k, w in list(cands.items()) + [('META_BANDIT', w_META)]:
            weights[k].append(w.rename(d))
            w_prev[k] = w

        # réalisation r_{t+1}
        d_next = dates[dates.get_loc(d)+1]
        r_next = rets.loc[d_next]
        for k, w in list(cands.items()) + [('META_BANDIT', w_META)]:
            rets_dict[k].append(float((w.reindex(r_next.index).fillna(0.0) * r_next).sum()))

        # update apprentissage (utilité observée à t+1)
        utils = {s: (rets_dict[s][-1] - ETA_LOSS*max(0.0, -rets_dict[s][-1])) for s in base}
        X_hist.append(x_t)
        for s in base:
            U_hist[s].append(utils[s])

    W = {k: pd.DataFrame(v) for k,v in weights.items()}
    perf = pd.DataFrame({k: np.exp(pd.Series(v, index=dates_bt).cumsum()) for k,v in rets_dict.items()})
    perf.columns = [f"{c}_cum" for c in perf.columns]
    return W, perf


# ======================================================================
# 2) META GBM : GradientBoostingClassifier -> proba stratégie gagnante
# ======================================================================
def run_backtest_meta_gbm(cfg: BTConfig):
    from sklearn.ensemble import GradientBoostingClassifier

    def build_meta_x(hist_rets: pd.DataFrame, hist_feats: pd.DataFrame) -> np.ndarray:
        X = hist_feats.dropna()
        z = X.iloc[-1] if len(X) else pd.Series(dtype=float)

        def zget(k): return float(z.get(k, 0.0))
        feats_macro = [zget('risk_on'), zget('curve'), zget('credit'), zget('infl'), zget('commod')]

        def mom(series, n):
            s = series.dropna()
            return float(s.tail(n).sum()) if len(s) >= n else 0.0

        cols = hist_rets.columns
        extras = []
        for sym in ['SPY','IEF','DBC','GLD']:
            extras += [mom(hist_rets[sym], 6), mom(hist_rets[sym], 12)] if sym in cols else [0.0, 0.0]

        vol6 = float(hist_rets['SPY'].tail(6).std()) if 'SPY' in cols and len(hist_rets)>=6 else 0.0
        corr6 = float(hist_rets[['SPY','IEF']].tail(6).corr().iloc[0,1]) if {'SPY','IEF'}.issubset(cols) and len(hist_rets)>=6 else 0.0
        breadth6 = float((hist_rets.tail(6).sum() > 0).mean()) if len(hist_rets) >= 6 else 0.0

        # drawdown 12m SPY
        if 'SPY' in cols and len(hist_rets) >= 12:
            G = np.exp(hist_rets['SPY'].tail(12).cumsum())
            dd12 = float((G / G.cummax() - 1.0).min())
        else:
            dd12 = 0.0

        return np.array(feats_macro + extras + [vol6, corr6, breadth6, dd12], dtype=float)

    def softmax(a: np.ndarray) -> np.ndarray:
        a = a - np.max(a)
        e = np.exp(a)
        s = e.sum()
        return e / s if s > 0 else np.ones_like(e) / len(e)

    # --- data ---
    tickers = sorted(list(set(UNIVERSE + MACRO_TICKERS)))
    raw_prices = download_prices(tickers, start='2012-01-01', end=cfg.end)
    prices_m = to_monthly_prices(raw_prices).loc[:cfg.end]
    pxU = prices_m[UNIVERSE].dropna(how='all')
    rets = to_log_returns(pxU)
    Z = build_macro_features(prices_m)
    rets = rets.loc[cfg.start:cfg.end]
    Z = Z.loc[rets.index]
    dates = rets.index
    start_idx = cfg.lookback_months
    dates_bt = dates[start_idx:-1]

    base = ['MV','CMV','BL','REGIME','ANCHOR','SCEN_CVaR']
    strategies = base + ['META_GBM']
    weights = {k: [] for k in strategies}
    w_prev = {k: None for k in strategies}
    rets_dict = {k: [] for k in strategies}

    X_train: List[np.ndarray] = []
    y_train: List[int] = []
    w_train: List[float] = []
    MIN_TRAIN = 24
    TAU = 0.7
    BASE = 0.45
    ETA_LOSS = 2.0

    clf = GradientBoostingClassifier(random_state=0)

    for d in dates_bt:
        hist = rets.loc[:d].tail(cfg.lookback_months)
        feats = Z.loc[:d].tail(cfg.lookback_months)

        w_MV  = mv_baseline(hist, cfg.risk_aversion, cfg.cons, cfg.reg, w_prev['MV'])
        w_CMV = cmv_macro(hist, feats, cfg.cons, cfg.reg, w_prev['CMV'], risk_aversion=cfg.risk_aversion)
        w_BL  = black_litterman_macro(hist, feats, cfg.cons, cfg.reg, w_prev['BL'], risk_aversion=cfg.risk_aversion)
        w_RG  = regimes_mv(hist, feats, cfg.cons, cfg.reg, w_prev['REGIME'], risk_aversion=cfg.risk_aversion)
        w_AN  = macro_anchor_mv(hist, feats, cfg.cons, cfg.reg, w_prev['ANCHOR'], risk_aversion=cfg.risk_aversion)
        w_SC  = scenario_cvar(hist, feats, cfg.cons, cfg.reg, w_prev['SCEN_CVaR'])
        cands = {'MV':w_MV,'CMV':w_CMV,'BL':w_BL,'REGIME':w_RG,'ANCHOR':w_AN,'SCEN_CVaR':w_SC}

        x_t = build_meta_x(hist, feats)
        w_META = w_MV.copy()

        if len(X_train) >= MIN_TRAIN and len(set(y_train)) >= 2:
            clf.fit(np.vstack(X_train), np.array(y_train), sample_weight=np.array(w_train) if len(w_train)==len(y_train) else None)
            proba = clf.predict_proba(x_t.reshape(1,-1))[0]
            # projette sur base (classes 0..5)
            p = np.zeros(len(base))
            for i, c in enumerate(clf.classes_):
                if 0 <= c < len(base):
                    p[c] = proba[i]
            # sharpening + confiance
            if p.sum() > 0:
                p = (p/p.sum()) ** (1.0/TAU); p = p / p.sum()
            else:
                p[:] = 1.0/len(p)
            conf = float(p.max())
            lam = max(0.0, min(1.0, (conf - BASE) / (1.0 - BASE)))
            w_mix = sum(p[i]*cands[base[i]] for i in range(len(base)))
            w_mix = w_mix / max(1e-12, float(w_mix.sum()))
            w_META = (1 - lam)*w_MV + lam*w_mix
            w_META = w_META / max(1e-12, float(w_META.sum()))

        for k, w in list(cands.items()) + [('META_GBM', w_META)]:
            weights[k].append(w.rename(d))
            w_prev[k] = w

        d_next = dates[dates.get_loc(d)+1]
        r_next = rets.loc[d_next]
        for k, w in list(cands.items()) + [('META_GBM', w_META)]:
            rets_dict[k].append(float((w.reindex(r_next.index).fillna(0.0) * r_next).sum()))

        # cible de training (stratégie gagnante par utilité) + poids d'exemple
        utils = [rets_dict[s][-1] - ETA_LOSS*max(0.0, -rets_dict[s][-1]) for s in base]
        y = int(np.argmax(utils))
        X_train.append(x_t); y_train.append(y); w_train.append(max(utils))

    W = {k: pd.DataFrame(v) for k,v in weights.items()}
    perf = pd.DataFrame({k: np.exp(pd.Series(v, index=dates_bt).cumsum()) for k,v in rets_dict.items()})
    perf.columns = [f"{c}_cum" for c in perf.columns]
    return W, perf


# ======================================================================
# 3) HEDGEPLUS : suivi exponentiel, pénalise les pertes cumulées
# ======================================================================
def run_backtest_meta_hedgeplus(cfg: BTConfig):
    def softmax(a: np.ndarray) -> np.ndarray:
        a = a - np.max(a)
        e = np.exp(a)
        s = e.sum()
        return e / s if s > 0 else np.ones_like(e) / len(e)

    # --- data ---
    tickers = sorted(list(set(UNIVERSE + MACRO_TICKERS)))
    raw_prices = download_prices(tickers, start='2012-01-01', end=cfg.end)
    prices_m = to_monthly_prices(raw_prices).loc[:cfg.end]
    pxU = prices_m[UNIVERSE].dropna(how='all')
    rets = to_log_returns(pxU)
    Z = build_macro_features(prices_m)  # pas utilisé ici, mais gardé pour homogénéité

    rets = rets.loc[cfg.start:cfg.end]
    dates = rets.index
    start_idx = cfg.lookback_months
    dates_bt = dates[start_idx:-1]

    base = ['MV','CMV','BL','REGIME','ANCHOR','SCEN_CVaR']
    strategies = base + ['HEDGEPLUS']
    weights = {k: [] for k in strategies}
    w_prev = {k: None for k in strategies}
    rets_dict = {k: [] for k in strategies}

    # Exponential weights avancé
    cum_util = np.zeros(len(base))
    cum_down = np.zeros(len(base))
    ETA = 5.0      # agressivité sur utilité cumulée
    LAMBDA = 1.5   # pénalisation des pertes cumulées

    for d in dates_bt:
        hist = rets.loc[:d].tail(cfg.lookback_months)

        w_MV  = mv_baseline(hist, cfg.risk_aversion, cfg.cons, cfg.reg, w_prev['MV'])
        w_CMV = cmv_macro(hist, Z.loc[:d].tail(cfg.lookback_months), cfg.cons, cfg.reg, w_prev['CMV'], risk_aversion=cfg.risk_aversion)
        w_BL  = black_litterman_macro(hist, Z.loc[:d].tail(cfg.lookback_months), cfg.cons, cfg.reg, w_prev['BL'], risk_aversion=cfg.risk_aversion)
        w_RG  = regimes_mv(hist, Z.loc[:d].tail(cfg.lookback_months), cfg.cons, cfg.reg, w_prev['REGIME'], risk_aversion=cfg.risk_aversion)
        w_AN  = macro_anchor_mv(hist, Z.loc[:d].tail(cfg.lookback_months), cfg.cons, cfg.reg, w_prev['ANCHOR'], risk_aversion=cfg.risk_aversion)
        w_SC  = scenario_cvar(hist, Z.loc[:d].tail(cfg.lookback_months), cfg.cons, cfg.reg, w_prev['SCEN_CVaR'])
        cands = {'MV':w_MV,'CMV':w_CMV,'BL':w_BL,'REGIME':w_RG,'ANCHOR':w_AN,'SCEN_CVaR':w_SC}

        # poids exp : score = ETA * cum_util - LAMBDA * cum_down
        score = ETA * cum_util - LAMBDA * cum_down
        q = softmax(score)
        w_HP = sum(q[i]*cands[base[i]] for i in range(len(base)))
        w_HP = w_HP / max(1e-12, float(w_HP.sum()))

        for k, w in list(cands.items()) + [('HEDGEPLUS', w_HP)]:
            weights[k].append(w.rename(d))
            w_prev[k] = w

        d_next = dates[dates.get_loc(d)+1]
        r_next = rets.loc[d_next]
        for k, w in list(cands.items()) + [('HEDGEPLUS', w_HP)]:
            rets_dict[k].append(float((w.reindex(r_next.index).fillna(0.0) * r_next).sum()))

        # mise à jour cumuls
        r_base = np.array([rets_dict[s][-1] for s in base])
        util = r_base - 2.0*np.maximum(0.0, -r_base)  # même utilité que META
        down = np.maximum(0.0, -r_base)
        cum_util += util
        cum_down += down

    W = {k: pd.DataFrame(v) for k,v in weights.items()}
    perf = pd.DataFrame({k: np.exp(pd.Series(v, index=dates_bt).cumsum()) for k,v in rets_dict.items()})
    perf.columns = [f"{c}_cum" for c in perf.columns]
    return W, perf







def plot_performance(perf: pd.DataFrame, cfg: BTConfig):
    plt.figure(figsize=(10,5))
    for col in perf.columns:
        plt.plot(perf.index, perf[col], label=col)
    plt.title(f'Cumulative Performance ({cfg.start[:4]}–{cfg.end[:4]}, monthly rebalanced)')
    plt.xlabel('Date')
    plt.ylabel('Growth of $1')
    plt.legend()
    plt.tight_layout()
    plt.show()

# === Visualisations & diagnostics des pondérations ============================

def plot_weights_area(W_strategy: pd.DataFrame, title: str = "Weights over time",
                      tol: float = 1e-10, renorm: bool = True):
    """Aires empilées des poids (>=0). On clippe les petits négatifs et on renormalise."""
    wdf = W_strategy.sort_index().fillna(0.0).astype(float)

    # diagnostic rapide
    min_w = float(wdf.min().min())
    if min_w < -tol:
        print(f"[WARN] quelques poids négatifs existent (min={min_w:.2e}). "
              f"On les clippe à 0 pour le tracé.")

    # clip petits négatifs -> 0
    wdf = wdf.where(wdf >= -tol, 0.0)

    # renormalise chaque ligne (somme = 1 si possible)
    if renorm:
        row_sum = wdf.sum(axis=1)
        row_sum = row_sum.where(row_sum > 0, 1.0)   # évite division par 0
        wdf = wdf.div(row_sum, axis=0)

    # tri des colonnes par poids moyen pour lisibilité
    order = wdf.mean().sort_values(ascending=False).index
    ax = wdf[order].plot.area(figsize=(11, 6), title=title)
    ax.set_xlabel("Date"); ax.set_ylabel("Poids"); ax.legend(loc="upper left", ncol=3)
    plt.tight_layout(); plt.show()



def weight_cap_diagnostics(W: Dict[str, pd.DataFrame], w_min: float, w_max: float):
    """Affiche pour chaque stratégie: % de mois au cap max/min pour SPY & GLD,
    et % de colonnes au cap pour l'ensemble des actifs (utile pour détecter la saturation)."""
    tol = 1e-6
    for name, df in W.items():
        wdf = df.sort_index().fillna(0.0)
        n = len(wdf)
        # per-asset (SPY/GLD)
        spy = wdf.get("SPY", pd.Series(index=wdf.index, dtype=float))
        gld = wdf.get("GLD", pd.Series(index=wdf.index, dtype=float))
        spy_at_max = (spy >= w_max - tol).mean() if len(spy) else np.nan
        gld_at_max = (gld >= w_max - tol).mean() if len(gld) else np.nan
        spy_at_min = (spy <= w_min + tol).mean() if len(spy) else np.nan
        gld_at_min = (gld <= w_min + tol).mean() if len(gld) else np.nan
        # % de poids saturés toutes colonnes confondues
        share_cols_at_max = (wdf >= w_max - tol).sum(axis=1).mean() / max(1, wdf.shape[1])
        share_cols_at_min = (wdf <= w_min + tol).sum(axis=1).mean() / max(1, wdf.shape[1])
        print(
            f"{name}:  SPY max {spy_at_max:.0%}, min {spy_at_min:.0%} | "
            f"GLD max {gld_at_max:.0%}, min {gld_at_min:.0%} | "
            f"cols@max {share_cols_at_max:.0%}, cols@min {share_cols_at_min:.0%}"
        )

def sanitize_weights(df: pd.DataFrame, tol: float = 1e-12, renorm: bool = True) -> pd.DataFrame:
    """Nettoie les poids pour l'affichage : remplace les très petits négatifs par 0,
    puis renormalise chaque ligne pour que la somme ≈ 1."""
    w = df.sort_index().fillna(0.0).astype(float)
    w = w.where(w >= -tol, 0.0)  # clip petits négatifs num.
    if renorm:
        s = w.sum(axis=1)
        s = s.where(s > 0, 1.0)
        w = w.div(s, axis=0)
    return w

def weights_table(W: Dict[str, pd.DataFrame], strategy: str, round_to: int = 4) -> pd.DataFrame:
    """Renvoie la table des poids mensuels pour une stratégie donnée (MV, CMV, BL, REGIME, ANCHOR, SCEN_CVaR)."""
    if strategy not in W:
        raise KeyError(f"Stratégie inconnue: {strategy}. Choisis parmi: {list(W.keys())}")
    return sanitize_weights(W[strategy]).round(round_to)

def weights_table_all(W: Dict[str, pd.DataFrame], round_to: int = 4) -> pd.DataFrame:
    """Concatène toutes les stratégies avec un MultiIndex de colonnes (strategy, asset)."""
    parts = []
    for name, df in W.items():
        parts.append(sanitize_weights(df))
    out = pd.concat(parts, axis=1, keys=list(W.keys()))  # colonnes MultiIndex (strategy, asset)
    return out.round(round_to)

def weights_table_long(W: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Version longue (tidy) : colonnes = [date, strategy, asset, weight]. Pratique pour groupby/plots."""
    rows = []
    for name, df in W.items():
        w = sanitize_weights(df).reset_index().rename(columns={'index':'date'})
        long = w.melt(id_vars='date', var_name='asset', value_name='weight')
        long['strategy'] = name
        rows.append(long[['date','strategy','asset','weight']])
    return pd.concat(rows, ignore_index=True).sort_values(['strategy','date','asset'])


# =============================================================================
# Main
# =============================================================================
if __name__ == '__main__':
    # 1) Config backtest
    cfg = BTConfig(
        start='2010-01-01',
        end='2023-12-31',
        lookback_months=36,
        risk_aversion=3.0,
        cons=Constraints(w_min=0.0, w_max=0.35, leverage_max=1.0),
        reg=Regularization(l2_penalty=1e-3, turnover_penalty=0.01),
    )
    # --- choisis UNE des 3 variantes :
    # W, perf = run_backtest_meta_bandit(cfg)
    # W, perf = run_backtest_meta_gbm(cfg)
    W, perf = run_backtest_meta_hedgeplus(cfg)

    plot_performance(perf, cfg)  # ou plot_performance(perf) selon ta signature
    # Sauvegarde des poids (comme tu faisais déjà)
    for name, wdf in W.items():
        wdf.sort_index().to_csv(f'weights_{name}.csv')


print('MeanVarianceOptimizer in globals?', 'MeanVarianceOptimizer' in globals())