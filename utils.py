import os
import json
import pickle
from dataclasses import dataclass
from typing import Dict, Optional, Any, Tuple, List

import numpy as np
import pandas as pd


# =============================
# CSV -> prices -> log returns
# =============================

def _to_numeric_series(s: pd.Series) -> pd.Series:
    """Convert messy numeric strings (e.g. '4,528.93') to float."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)

    s2 = s.astype(str).str.strip()
    # remove thousand separators and spaces
    s2 = s2.str.replace(" ", "", regex=False)
    s2 = s2.str.replace(",", "", regex=False)

    s2 = s2.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NA": np.nan})
    return pd.to_numeric(s2, errors="coerce")


def read_price_csv(csv_path: str) -> pd.DataFrame:
    """Read a price CSV and return a standardized dataframe: columns = [date, price].

    Heuristics:
      - date column: first column parseable as datetime, else a column named like date/time
      - price column: one of [Close, Adj Close, Price, Last] if exists, else first numeric column
    """
    df = pd.read_csv(csv_path)

    # date column detection
    date_candidates = [c for c in df.columns if str(c).lower() in {"date", "time", "datetime", "timestamp"}]
    date_col = None
    if date_candidates:
        date_col = date_candidates[0]
    else:
        # try parsing each column
        for c in df.columns:
            try:
                parsed = pd.to_datetime(df[c], errors="coerce", infer_datetime_format=True)
                if parsed.notna().mean() > 0.8:
                    date_col = c
                    break
            except Exception:
                continue

    if date_col is None:
        raise ValueError(f"No date-like column detected in {csv_path}. Columns: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy()

    # price column detection
    preferred = ["close", "adj close", "price", "last", "value"]
    price_col = None
    lower_map = {c: str(c).lower() for c in df.columns}
    for c in df.columns:
        if lower_map[c] in preferred:
            price_col = c
            break

    if price_col is None:
        # pick first column that becomes numeric after conversion and isn't date
        for c in df.columns:
            if c == date_col:
                continue
            num = _to_numeric_series(df[c])
            if num.notna().mean() > 0.8:
                price_col = c
                df[c] = num
                break

    if price_col is None:
        raise ValueError(
            f"No numeric price-like column detected in {csv_path}. Columns: {list(df.columns)}"
        )

    if not pd.api.types.is_numeric_dtype(df[price_col]):
        df[price_col] = _to_numeric_series(df[price_col])

    out = df[[date_col, price_col]].rename(columns={date_col: "date", price_col: "price"}).copy()
    out = out.dropna(subset=["date", "price"])
    out = out.sort_values("date").drop_duplicates("date")
    out.reset_index(drop=True, inplace=True)
    return out


def log_returns_from_prices(price_df: pd.DataFrame) -> pd.Series:
    prices = price_df["price"].astype(float)
    rets = np.log(prices).diff()
    rets.index = price_df["date"]
    rets = rets.dropna()
    return rets


# =============================
# Model bundle loading
# =============================

@dataclass
class ModelBundle:
    name: str
    model_type: str  # 'torch' or 'statsmodels'
    model: Any
    window: int = 30
    scaler: Optional[Any] = None
    vol_window: int = 60
    # standardized residual quantiles for BHS (keys: 'q05','q01')
    residual_q: Optional[Dict[str, float]] = None
    # optional meta
    meta: Optional[Dict[str, Any]] = None


def list_model_dirs(artifacts_dir: str = "artifacts") -> List[str]:
    if not os.path.isdir(artifacts_dir):
        return []
    dirs = []
    for d in sorted(os.listdir(artifacts_dir)):
        p = os.path.join(artifacts_dir, d)
        if os.path.isdir(p):
            dirs.append(p)
    return dirs


def _load_pickle(path: str) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def load_model_bundle(model_dir: str) -> ModelBundle:
    """Load a model bundle exported by the notebooks.

    Supports multiple export styles:
      - manifest.json + bundle.pkl + model.pt
      - bundle.pkl containing everything
      - statsmodels pickles (SARIMAXResults / ARIMAResults)

    We prioritize being *fault tolerant* over being pretty.
    """
    name = os.path.basename(os.path.abspath(model_dir))

    manifest_path = os.path.join(model_dir, "manifest.json")
    bundle_path = os.path.join(model_dir, "bundle.pkl")

    manifest = None
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    if os.path.isfile(bundle_path):
        bundle_obj = _load_pickle(bundle_path)
        # if it's already a ModelBundle, return it
        if isinstance(bundle_obj, ModelBundle):
            return bundle_obj

        # expected dict style
        if isinstance(bundle_obj, dict) and "model" in bundle_obj:
            return ModelBundle(
                name=bundle_obj.get("name", name),
                model_type=bundle_obj.get("model_type", "torch"),
                model=bundle_obj["model"],
                window=int(bundle_obj.get("window", 30)),
                scaler=bundle_obj.get("scaler"),
                vol_window=int(bundle_obj.get("vol_window", 60)),
                residual_q=bundle_obj.get("residual_q"),
                meta=bundle_obj.get("meta"),
            )

    # if manifest exists, try to assemble bundle
    if manifest is not None:
        model_type = manifest.get("model_type")
        # Support both 'window' and 'lookback' keys
        window = int(manifest.get("window") or manifest.get("lookback") or 30)
        vol_window = int(manifest.get("vol_window", 60))
        residual_q = manifest.get("residual_q")

        # optional scaler
        scaler = None
        scaler_file = manifest.get("scaler_file")
        if scaler_file:
            sp = os.path.join(model_dir, scaler_file)
            if os.path.isfile(sp):
                scaler = _load_pickle(sp)

        if model_type == "statsmodels":
            sm_file = manifest.get("statsmodel_file", "model.pkl")
            sm_path = os.path.join(model_dir, sm_file)
            model = _load_pickle(sm_path)
            return ModelBundle(name=name, model_type="statsmodels", model=model,
                               window=window, scaler=scaler, vol_window=vol_window,
                               residual_q=residual_q, meta=manifest)

        # torch
        torch_file = manifest.get("torch_model_file", "model.pt")
        torch_path = os.path.join(model_dir, torch_file)
        model = _load_torch_model(torch_path)
        return ModelBundle(name=name, model_type="torch", model=model,
                           window=window, scaler=scaler, vol_window=vol_window,
                           residual_q=residual_q, meta=manifest)

    # fallback: inspect files and check for meta.json
    files = [f for f in os.listdir(model_dir) if os.path.isfile(os.path.join(model_dir, f))]

    # Load meta.json if it exists to get model info
    fallback_meta = {}
    meta_json_path = os.path.join(model_dir, "meta.json")
    if os.path.isfile(meta_json_path):
        try:
            with open(meta_json_path, "r", encoding="utf-8") as f:
                fallback_meta = json.load(f)
        except Exception:
            pass

    # statsmodels pickles usually end with .pkl
    pkl_files = [f for f in files if f.lower().endswith(".pkl")]
    pt_files = [f for f in files if f.lower().endswith((".pt", ".pth"))]

    if pt_files:
        # Try to load meta info for window - support both 'window' and 'lookback'
        window = int(fallback_meta.get("window") or fallback_meta.get("lookback") or 30)
        scaler = None
        scaler_file = fallback_meta.get("scaler_file")
        if scaler_file:
            sp = os.path.join(model_dir, scaler_file)
            if os.path.isfile(sp):
                scaler = _load_pickle(sp)
        
        # Also check for residual quantiles in meta
        residual_q = None
        if "q05" in fallback_meta and "q01" in fallback_meta:
            residual_q = {"q05": float(fallback_meta["q05"]), "q01": float(fallback_meta["q01"])}
        
        model = _load_torch_model(os.path.join(model_dir, pt_files[0]))
        return ModelBundle(name=name, model_type="torch", model=model, window=window, scaler=scaler, residual_q=residual_q, meta=fallback_meta)

    if pkl_files:
        model = _load_pickle(os.path.join(model_dir, pkl_files[0]))
        return ModelBundle(name=name, model_type="statsmodels", model=model, window=30)

    raise FileNotFoundError(f"No loadable model file found in {model_dir}")


def _load_torch_model(path: str) -> Any:
    import torch
    import torch.nn as nn

    obj = torch.load(path, map_location="cpu")
    # torchscript modules have .forward but aren't dicts
    if hasattr(obj, "eval") and callable(obj.eval):
        obj.eval()
        return obj
    # state_dict export
    if isinstance(obj, dict) and all(isinstance(k, str) for k in obj.keys()):
        # try a common pattern: the notebook stored {'state_dict':..., 'model_class':...}
        if "state_dict" in obj and "model_class" in obj:
            cls = obj["model_class"]
            model = cls(**obj.get("model_kwargs", {}))
            model.load_state_dict(obj["state_dict"])
            model.eval()
            return model
        
        # try pattern: {'state_dict': ..., 'meta': ...} with model_type in meta
        if "state_dict" in obj and "meta" in obj:
            meta = obj.get("meta", {})
            model_type = meta.get("model_type", "").upper()
            
            if model_type == "LSTM":
                # Define SimpleLSTM for LSTM models
                class SimpleLSTM(nn.Module):
                    def __init__(self, hidden=64):
                        super().__init__()
                        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
                        self.fc = nn.Linear(hidden, 1)
                    def forward(self, x):
                        out, _ = self.lstm(x)
                        return self.fc(out[:, -1, :])
                
                hidden = int(meta.get("hidden", 64))
                model = SimpleLSTM(hidden=hidden)
                model.load_state_dict(obj["state_dict"])
                model.eval()
                return model
            
            elif model_type in ("MLP", "ANN", "ANN_MLP"):
                # Define MLP for ANN models with hardcoded architecture from notebooks
                class MLP(nn.Module):
                    def __init__(self, lookback: int = 20, hidden: int = 64):
                        super().__init__()
                        # Architecture: lookback -> 64 -> 32 -> 1 (as per notebook)
                        self.net = nn.Sequential(
                            nn.Linear(lookback, 64), nn.ReLU(),
                            nn.Linear(64, 32), nn.ReLU(),
                            nn.Linear(32, 1)
                        )
                    def forward(self, x):
                        # x: (B, T, 1) or (B, T)
                        if x.dim() == 3:
                            x = x.squeeze(-1)
                        return self.net(x)
                
                lookback = int(meta.get("lookback", 20))
                hidden = int(meta.get("hidden", 64))
                model = MLP(lookback=lookback, hidden=hidden)
                model.load_state_dict(obj["state_dict"])
                model.eval()
                return model
            
            elif model_type == "LSTM_AE":
                # LSTM AutoEncoder - the complex version with latent space
                # Infer latent dimension from state_dict since it's not always in meta
                hidden = int(meta.get("hidden", 64))
                
                # Try to infer latent_dim if available, otherwise use default
                latent = int(meta.get("latent", 32))
                
                class LSTMAutoEncoder(nn.Module):
                    def __init__(self, hidden=64, latent=32):
                        super().__init__()
                        self.encoder = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
                        self.to_latent = nn.Linear(hidden, latent)
                        
                        self.from_latent = nn.Linear(latent, hidden)
                        self.decoder = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
                        self.recon_out = nn.Linear(hidden, 1)
                        
                        self.pred_head = nn.Sequential(
                            nn.Linear(latent, 64), nn.ReLU(),
                            nn.Linear(64, 1)
                        )

                    def forward(self, x):
                        # x: (B, T, 1)
                        enc_out, (h, c) = self.encoder(x)
                        h_last = enc_out[:, -1, :]
                        z = self.to_latent(h_last)  # (B, latent)
                        
                        # prediction of next return from latent
                        yhat = self.pred_head(z)
                        
                        # reconstruction
                        B, T, _ = x.shape
                        dec_in = torch.zeros(B, T, 1, device=x.device)
                        h0 = torch.tanh(self.from_latent(z)).unsqueeze(0)  # (1,B,H)
                        c0 = torch.zeros_like(h0)
                        dec_out, _ = self.decoder(dec_in, (h0, c0))
                        xhat = self.recon_out(dec_out)  # (B,T,1)
                        
                        return xhat, yhat
                
                model = LSTMAutoEncoder(hidden=hidden, latent=latent)
                model.load_state_dict(obj["state_dict"])
                model.eval()
                return model
            
            elif model_type == "LSTM_GAN":
                # For GAN, return the generator only for inference
                hidden = int(meta.get("hidden", 64))
                z_dim = int(meta.get("z_dim", 8))
                
                class Generator(nn.Module):
                    def __init__(self, hidden=64, z_dim=8):
                        super().__init__()
                        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
                        self.fc = nn.Sequential(
                            nn.Linear(hidden + z_dim, hidden),
                            nn.ReLU(),
                            nn.Linear(hidden, 1)
                        )
                        self.z_dim = z_dim

                    def forward(self, x, z=None):
                        # x: (B, T, 1), z: (B, z_dim) or None
                        out, _ = self.lstm(x)
                        h = out[:, -1, :]
                        if z is None:
                            z = torch.randn(h.size(0), self.z_dim, device=h.device)
                        hz = torch.cat([h, z], dim=1)
                        return self.fc(hz)
                
                model = Generator(hidden=hidden, z_dim=z_dim)
                model.load_state_dict(obj["state_dict"])
                model.eval()
                return model
        
        # fallback: raw state_dict without model info
        raise ValueError(
            f"{path} looks like a state_dict but model class isn't bundled. "
            "Re-export as TorchScript (recommended) or include model_class in torch.save()."
        )
    return obj


# =============================
# Inference + VaR + backtesting
# =============================

def _rolling_volatility(returns: pd.Series, vol_window: int) -> pd.Series:
    return returns.rolling(vol_window).std().bfill()


def _predict_torch_returns(model: Any, returns: pd.Series, window: int, scaler: Optional[Any] = None) -> pd.Series:
    """One-step ahead predictions using a sliding window of past returns."""
    import torch

    r = returns.values.astype(np.float32)
    if len(r) <= window:
        raise ValueError(f"Not enough data to build windows (len={len(r)}) with window={window}")

    X = np.stack([r[i - window:i] for i in range(window, len(r))], axis=0)  # (n, window)
    if scaler is not None:
        try:
            X = scaler.transform(X)
        except Exception:
            # tolerate scaler expecting 2D
            X = scaler.transform(X.reshape(len(X), -1)).reshape(len(X), -1)

    # torch expects (n, window) for MLP, (n, window, 1) for LSTM-ish
    with torch.no_grad():
        x = torch.tensor(X)
        
        # Determine model type by checking class name
        model_class = model.__class__.__name__
        
        if model_class == "LSTMAutoEncoder":
            # AutoEncoder returns (enc_out, yhat) - we want yhat (prediction output)
            x_input = x.unsqueeze(-1)
            _, yhat = model(x_input)
            yhat = yhat.detach().cpu().numpy().reshape(-1)
        
        elif model_class == "Generator":
            # GAN Generator needs z noise; sample multiple times and average
            n_samples = 5
            yhats = []
            for _ in range(n_samples):
                x_input = x.unsqueeze(-1)
                yhat_sample = model(x_input, z=None)  # z will be sampled internally
                yhats.append(yhat_sample.detach().cpu().numpy().reshape(-1, 1))
            yhat = np.mean(np.concatenate(yhats, axis=1), axis=1)
        
        else:
            # Standard models (MLP, LSTM, etc.)
            # try both shapes
            try:
                yhat = model(x)
            except Exception:
                yhat = model(x.unsqueeze(-1))

            if isinstance(yhat, (tuple, list)):
                yhat = yhat[0]
            yhat = yhat.detach().cpu().numpy().reshape(-1)

    idx = returns.index[window:]
    return pd.Series(yhat, index=idx, name="pred_return")


def _predict_statsmodels_returns(model: Any, steps: int) -> np.ndarray:
    # statsmodels results objects generally support .forecast
    if hasattr(model, "forecast"):
        pred = model.forecast(steps=steps)
        # can be np array or pd series
        return np.asarray(pred)
    # fallback
    if hasattr(model, "get_forecast"):
        f = model.get_forecast(steps=steps)
        return np.asarray(f.predicted_mean)
    raise ValueError("Loaded statsmodels object doesn't support forecast/get_forecast")


def compute_var_bhs(
    pred_mean: pd.Series,
    returns_for_vol: pd.Series,
    residual_q: Optional[Dict[str, float]] = None,
    vol_window: int = 60,
) -> Tuple[pd.Series, pd.Series]:
    """BHS-style VaR.

    Practical version (works even if the bundle didn't store everything):
      - sigma_t estimated as rolling std of returns
      - quantile comes from standardized residual quantiles if provided; else Normal quantiles

    Returns:
      (VaR_95, VaR_99)
    """
    from scipy.stats import norm

    sigma = _rolling_volatility(returns_for_vol.reindex(pred_mean.index), vol_window)

    if residual_q and "q05" in residual_q and "q01" in residual_q:
        q05 = float(residual_q["q05"])
        q01 = float(residual_q["q01"])
    else:
        # Normal left-tail quantiles
        q05 = norm.ppf(0.05)
        q01 = norm.ppf(0.01)

    var95 = pred_mean + sigma * q05
    var99 = pred_mean + sigma * q01
    var95.name = "VaR_95"
    var99.name = "VaR_99"
    return var95, var99


def kupiec_pof_test(violations: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Kupiec Proportion of Failures (POF) test.

    Returns:
      (LR statistic, p-value)
    """
    from scipy.stats import chi2

    n = int(len(violations))
    x = int(np.sum(violations))

    if n == 0:
        return np.nan, np.nan

    # avoid log(0)
    eps = 1e-12
    p = alpha
    phat = x / n

    # Likelihood ratio
    L0 = (1 - p) ** (n - x) * (p ** x)
    L1 = (1 - phat + eps) ** (n - x) * ((phat + eps) ** x)

    LR = -2 * np.log((L0 + eps) / (L1 + eps))
    p_value = 1 - chi2.cdf(LR, df=1)
    return float(LR), float(p_value)


def infer_on_test(
    bundle: ModelBundle,
    train_csv: str,
    test_csv: str,
) -> pd.DataFrame:
    """Run inference on test CSV, return dataframe with actual vs predicted (returns + prices) + VaR."""

    train_df = read_price_csv(train_csv)
    test_df = read_price_csv(test_csv)

    # If there's an overlap date, drop overlap in test
    if len(train_df) and len(test_df):
        last_train_date = train_df["date"].iloc[-1]
        test_df = test_df[test_df["date"] > last_train_date].copy()

    train_rets = log_returns_from_prices(train_df)
    test_rets = log_returns_from_prices(test_df)

    # Predict returns over test horizon
    if bundle.model_type == "torch":
        # We predict using test returns history; include a prefix from end of train
        hist = pd.concat([train_rets.iloc[-bundle.window:], test_rets])
        pred_all = _predict_torch_returns(bundle.model, hist, window=bundle.window, scaler=bundle.scaler)
        # Keep only predictions that correspond to dates in test_rets
        pred = pred_all.reindex(test_rets.index).dropna()

    elif bundle.model_type == "statsmodels":
        pred_arr = _predict_statsmodels_returns(bundle.model, steps=len(test_rets))
        pred = pd.Series(pred_arr, index=test_rets.index, name="pred_return")

    else:
        raise ValueError(f"Unknown model_type: {bundle.model_type}")

    # Align actual
    actual = test_rets.reindex(pred.index)

    # Reconstruct predicted price path from actual previous price
    # Start from first test price (t-1) is the previous day price from test_df
    price_series = test_df.set_index("date")["price"].astype(float)
    # actual returns are defined on price[t] vs price[t-1], so use shifted
    prev_price = price_series.shift(1).reindex(pred.index)
    pred_price = prev_price * np.exp(pred.values)

    # VaR (BHS-ish)
    # volatility estimated from returns history (train+test)
    vol_source = pd.concat([train_rets, test_rets])
    var95, var99 = compute_var_bhs(pred, vol_source, residual_q=bundle.residual_q, vol_window=bundle.vol_window)

    df_out = pd.DataFrame({
        "date": pred.index,
        "actual_return": actual.values,
        "pred_return": pred.values,
        "actual_price": price_series.reindex(pred.index).values,
        "pred_price": pred_price.values,
        "VaR_95": var95.values,
        "VaR_99": var99.values,
    })

    # violations for left tail (actual return < VaR)
    df_out["viol_95"] = (df_out["actual_return"] < df_out["VaR_95"]).astype(int)
    df_out["viol_99"] = (df_out["actual_return"] < df_out["VaR_99"]).astype(int)

    # Metrics
    df_out["abs_err_return"] = np.abs(df_out["actual_return"] - df_out["pred_return"])
    df_out["abs_err_price"] = np.abs(df_out["actual_price"] - df_out["pred_price"])

    return df_out


def summarize_backtest(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute MAE + Kupiec p-values."""
    mae_r = float(df["abs_err_return"].mean())
    mae_p = float(df["abs_err_price"].mean())

    viol95 = df["viol_95"].values.astype(int)
    viol99 = df["viol_99"].values.astype(int)

    lr95, p95 = kupiec_pof_test(viol95, alpha=0.05)
    lr99, p99 = kupiec_pof_test(viol99, alpha=0.01)

    return {
        "MAE_return": mae_r,
        "MAE_price": mae_p,
        "violations_95": int(viol95.sum()),
        "violations_99": int(viol99.sum()),
        "kupiec_LR_95": lr95,
        "kupiec_p_value_95": p95,
        "kupiec_LR_99": lr99,
        "kupiec_p_value_99": p99,
        "n_obs": int(len(df)),
    }
