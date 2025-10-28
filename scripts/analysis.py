
import os
import json
import math
import pathlib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

# Matplotlib guidance: 1) use matplotlib, 2) one chart per figure, 3) no explicit colors
plt.rcParams.update({"figure.figsize": (9, 5)})

BASE = pathlib.Path(__file__).resolve().parents[1]
DATA = BASE / "data"
DOCS = BASE / "docs"
FIGS = DOCS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

TRADES_CSV = DATA / "hyperliquid_trades.csv"
SENTI_CSV = DATA / "fear_greed.csv"

# Column alias map so the code is robust to naming variations
COLUMN_ALIASES = {
    "execution_price": ["execution_price", "price", "exec_price"],
    "size": ["size", "qty", "quantity", "amount"],
    "side": ["side", "direction", "position_side"],
    "time": ["time", "timestamp", "executed_at"],
    "closedPnL": ["closedPnL", "pnl", "realized_pnl", "closed_pnl"],
    "account": ["account", "trader", "account_id"],
    "symbol": ["symbol", "asset", "pair", "ticker"],
    "leverage": ["leverage", "lev"],
    "start_position": ["start_position", "position_before", "start_pos"],
    "event": ["event", "type", "action"],
}

def _normalize_columns(df, required):
    # Lower-case, strip spaces, unify
    orig = df.columns.tolist()
    low = [c.strip().lower() for c in orig]
    df.columns = low

    mapping = {}
    for canonical, options in required.items():
        hit = None
        for opt in options:
            if opt.lower() in low:
                hit = opt.lower()
                break
        if hit is None:
            # not found, keep as missing
            mapping[canonical] = None
        else:
            mapping[canonical] = hit
    return mapping

def _require(col, mapping):
    src = mapping.get(col)
    if src is None:
        raise ValueError(f"Missing required column for '{col}'. Please update COLUMN_ALIASES or provide the column.")
    return src

def load_trades(path=TRADES_CSV):
    if not path.exists():
        raise FileNotFoundError(f"Trades file not found at {path}. Place hyperliquid_trades.csv into data/.")
    df = pd.read_csv(path)
    mapping = _normalize_columns(df, COLUMN_ALIASES)
    # Select and rename
    req = ["execution_price", "size", "side", "time", "closedPnL", "account", "symbol", "leverage"]
    keep = {}
    for k in req:
        keep[k] = _require(k, mapping)
    out = df[[keep[k] for k in req]].rename(columns={v:k for k,v in keep.items()})
    # Casting
    out["execution_price"] = pd.to_numeric(out["execution_price"], errors="coerce")
    out["size"] = pd.to_numeric(out["size"], errors="coerce")
    out["closedPnL"] = pd.to_numeric(out["closedPnL"], errors="coerce")
    out["leverage"] = pd.to_numeric(out["leverage"], errors="coerce")
    # time handling
    def parse_time(x):
        try:
            # try integer epoch milliseconds/seconds
            if pd.isna(x):
                return pd.NaT
            if isinstance(x, (int, float)) and not np.isnan(x):
                # heuristics: > 1e12 likely ms; >1e10 also ms; else seconds
                if x > 1e11:
                    return pd.to_datetime(int(x), unit="ms", utc=True)
                else:
                    return pd.to_datetime(int(x), unit="s", utc=True)
            # strings
            return pd.to_datetime(x, utc=True, errors="coerce")
        except Exception:
            return pd.NaT

    out["time"] = out["time"].apply(parse_time)
    out["date"] = out["time"].dt.tz_convert("UTC").dt.date
    # side normalization
    def norm_side(s):
        if isinstance(s, str):
            s = s.strip().lower()
            if s in ("buy", "long", "b", "l"):
                return "long"
            if s in ("sell", "short", "s"):
                return "short"
        return "unknown"
    out["side"] = out["side"].apply(norm_side)
    # basic filters
    out = out.dropna(subset=["execution_price", "size", "closedPnL", "date"])
    out = out[(out["size"] != 0)]
    out["notional"] = out["execution_price"].abs() * out["size"].abs()
    out["win"] = (out["closedPnL"] > 0).astype(int)
    # leverage buckets
    def lev_bucket(x):
        if pd.isna(x):
            return "unknown"
        if x < 2: return "x1-2"
        if x < 5: return "x2-5"
        if x < 10: return "x5-10"
        if x < 20: return "x10-20"
        return "x20+"
    out["lev_bucket"] = out["leverage"].apply(lev_bucket)
    return out

def load_sentiment(path=SENTI_CSV):
    if not path.exists():
        raise FileNotFoundError(f"Sentiment file not found at {path}. Place fear_greed.csv into data/.")
    s = pd.read_csv(path)
    # normalize
    cols = [c.strip().lower() for c in s.columns]
    s.columns = cols
    # required: date, classification
    if "date" not in s.columns:
        raise ValueError("Sentiment file must include a 'Date' column.")
    # handle classification
    if "classification" not in s.columns:
        # fallback if different naming
        alt = [c for c in s.columns if "class" in c or "regime" in c or "sentiment" in c]
        if not alt:
            raise ValueError("Sentiment file must include a 'Classification' column (e.g., Fear/Greed).")
        s = s.rename(columns={alt[0]: "classification"})
    s["date"] = pd.to_datetime(s["date"], utc=True, errors="coerce").dt.date
    def norm_regime(x):
        if not isinstance(x, str):
            return "unknown"
        z = x.strip().lower()
        if "fear" in z:
            return "fear"
        if "greed" in z:
            return "greed"
        if "neutral" in z:
            return "neutral"
        return "unknown"
    s["regime"] = s["classification"].apply(norm_regime)
    s = s[["date", "regime"]].dropna()
    s = s.drop_duplicates(subset=["date"], keep="last")
    return s

def ttest_two_groups(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return {"t": np.nan, "p": np.nan, "n_a": len(a), "n_b": len(b)}
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return {"t": float(t), "p": float(p), "n_a": int(len(a)), "n_b": int(len(b))}

def main():
    trades = load_trades()
    senti = load_sentiment()
    df = trades.merge(senti, how="left", on="date")
    # Basic aggregates
    grp = df.groupby("regime", dropna=False).agg(
        avg_pnl=("closedPnL", "mean"),
        winrate=("win", "mean"),
        count=("closedPnL", "size"),
        avg_notional=("notional", "mean")
    ).reset_index()
    grp["winrate"] = grp["winrate"] * 100.0

    # Per side & regime
    side_regime = df.groupby(["side","regime"], dropna=False).agg(
        avg_pnl=("closedPnL","mean"),
        winrate=("win","mean"),
        count=("closedPnL","size")
    ).reset_index()
    side_regime["winrate"] = side_regime["winrate"] * 100.0

    # Stats tests: Fear vs Greed
    fear_pnl = df.loc[df["regime"]=="fear","closedPnL"]
    greed_pnl = df.loc[df["regime"]=="greed","closedPnL"]
    test_pnl = ttest_two_groups(fear_pnl, greed_pnl)

    # Modeling baseline: predict positive PnL
    mdl_df = df.dropna(subset=["closedPnL", "side", "regime", "leverage", "size", "notional"])
    # simple encodings
    mdl_df["side_long"] = (mdl_df["side"]=="long").astype(int)
    mdl_df["regime_fear"] = (mdl_df["regime"]=="fear").astype(int)
    mdl_df["regime_greed"] = (mdl_df["regime"]=="greed").astype(int)
    X = mdl_df[["side_long","leverage","size","notional","regime_fear","regime_greed"]].values
    y = (mdl_df["closedPnL"] > 0).astype(int).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=1000, n_jobs=1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    # Save figures
    # 1) PnL by regime
    plt.figure()
    plt.bar(grp["regime"].astype(str), grp["avg_pnl"].astype(float))
    plt.title("Average Closed PnL by Regime")
    plt.xlabel("Regime")
    plt.ylabel("Average Closed PnL")
    plt.tight_layout()
    (FIGS / "pnl_by_regime.png").parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGS / "pnl_by_regime.png", dpi=160)
    plt.close()

    # 2) Winrate by regime
    plt.figure()
    plt.bar(grp["regime"].astype(str), grp["winrate"].astype(float))
    plt.title("Win-rate (%) by Regime")
    plt.xlabel("Regime")
    plt.ylabel("Win-rate (%)")
    plt.tight_layout()
    plt.savefig(FIGS / "winrate_by_regime.png", dpi=160)
    plt.close()

    # 3) Side vs regime matrix (avg pnl)
    pivot = side_regime.pivot(index="side", columns="regime", values="avg_pnl").fillna(0)
    plt.figure()
    # simple heatmap with imshow (no custom colors)
    plt.imshow(pivot.values, aspect="auto")
    plt.title("Avg PnL by Trade Side and Regime")
    plt.xlabel("Regime")
    plt.ylabel("Side")
    plt.xticks(ticks=range(pivot.shape[1]), labels=list(pivot.columns))
    plt.yticks(ticks=range(pivot.shape[0]), labels=list(pivot.index))
    plt.colorbar(label="Avg PnL")
    plt.tight_layout()
    plt.savefig(FIGS / "side_regime_matrix.png", dpi=160)
    plt.close()

    # Update report.html with summary
    report_path = DOCS / "report.html"
    summary = f"""
    <ul>
      <li><b>Total trades</b>: {len(df):,}</li>
      <li><b>Trades with sentiment match</b>: {df['regime'].notna().sum():,}</li>
      <li><b>Avg PnL (Fear)</b>: {np.nanmean(fear_pnl):.4f} | <b>Avg PnL (Greed)</b>: {np.nanmean(greed_pnl):.4f}</li>
      <li><b>t-test Fear vs Greed</b>: t={test_pnl['t']:.3f}, p={test_pnl['p']:.4f}, n_fear={test_pnl['n_a']}, n_greed={test_pnl['n_b']}</li>
      <li><b>Baseline model AUC</b>: {auc:.3f}</li>
    </ul>
    """
    if report_path.exists():
        html = report_path.read_text(encoding="utf-8")
        html = html.replace("Insert summary stats here...", summary)
        report_path.write_text(html, encoding="utf-8")
    else:
        DOCS.mkdir(parents=True, exist_ok=True)
        DOCS.joinpath("report.html").write_text(f"<html><body>{summary}</body></html>", encoding="utf-8")

    # Save textual metrics
    metrics = {
        "group_by_regime": grp.to_dict(orient="records"),
        "side_regime": side_regime.to_dict(orient="records"),
        "ttest_fear_vs_greed": test_pnl,
        "auc": float(auc),
        "classification_report": report
    }
    (DOCS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Analysis complete. Figures in docs/figures and summary in docs/report.html")

if __name__ == "__main__":
    main()
