"""
Resumable version of construct_mfd.py (Bali, Kelly, Moerke & Rahman, "Machine Forecast Disagreement").

Model, hyperparameters, seed and the monthly loop are the authors' (copied from construct_mfd.py).
Added for running on a laptop:
  * RESUME: before each yearly refit the NumPy RNG state is saved to data/mfd/_checkpoints/.
    On restart, finished months are skipped. The run restarts at the beginning of the first
    unfinished 12-month refit block, restores that block's RNG state and refits, so every month
    in a block is still predicted by the same fitted models, as in an uninterrupted run.
  * PROGRESS: progress bar with ETA in the console, plus data/mfd/progress.log.
  * Keeps Windows awake (not the display) while running.

Run from the project root:
    .venv\\Scripts\\python.exe programs\\01_run_mfd\\construct_mfd_resumable.py
Re-run the same command to resume after an interruption.
"""

import ctypes
import datetime
import glob
import os
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

np.random.seed(987654321)
from scipy.stats.mstats import winsorize


def maybe_patch_sklearn():
    if platform.system() not in ("Windows", "Linux"):
        return False
    try:
        from sklearnex import patch_sklearn
        patch_sklearn()
        return True
    except Exception:
        return False


SKLEARNEX_ENABLED = maybe_patch_sklearn()

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
import xgboost as xgb

n_jobs = 16

ROOT = Path(__file__).resolve().parents[2]
DATA_DERIVED = ROOT / "data" / "derived"
SAVE_PATH = ROOT / "data" / "mfd"
CKPT_PATH = SAVE_PATH / "_checkpoints"
LOG_FILE = SAVE_PATH / "progress.log"


# %% Authors' classes (unchanged)

class ForecastModel(BaseEstimator):
    def __init__(self, m_type, params):
        self.m_type = m_type
        if self.m_type == "lasso":
            self.model = Lasso(fit_intercept=True, **params)
        elif self.m_type == "OLS":
            self.model = LinearRegression(fit_intercept=True, **params)
        elif self.m_type == "ridge":
            self.model = Ridge(fit_intercept=True, **params)
        elif self.m_type == "huber":
            self.model = HuberRegressor(fit_intercept=True, **params, epsilon=1.35)
        elif self.m_type == "enet":
            self.model = ElasticNet(fit_intercept=True, **params)
        elif self.m_type == "rf":
            self.model = RandomForestRegressor(criterion="squared_error", n_jobs=n_jobs, **params)
        elif self.m_type == "xgbm":
            self.model = xgb.XGBRegressor(tree_method="hist", objective="reg:squarederror",
                                          eval_metric="rmse", device="cpu", verbosity=0,
                                          nthread=8, **params)

    def fit(self, X, y):
        if self.m_type == "rf":
            self.model.fit(X, np.ravel(y))
        else:
            self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X, y):
        return -mean_squared_error(y, self.predict(X))


class Investor:
    def __init__(self, model_type, model_params, data_params):
        self.transformation = data_params["transformation"]
        self.m = data_params["m"]
        self.gamma = data_params["gamma"]
        self.random_feature = data_params["random_feature"]
        self.subsample = data_params.get("subsample", 1)
        self.colsample = data_params.get("colsample", 1)
        self.model_type = model_type
        self.model_params = model_params
        self.selected_features = None

    def set_weights(self, num_chars, feature_names):
        if self.transformation:
            if self.colsample < 1:
                m_frac = int(np.round(num_chars * self.colsample))
                tmp = np.zeros((num_chars, m_frac))
                enable = np.sort(list(np.random.choice(range(0, num_chars), m_frac, replace=False)))
                self.selected_features = [feature_names[x] for x in enable]
                tmp[enable] = np.eye(m_frac)
                weight_matrix = np.random.normal(loc=0, scale=self.gamma, size=(m_frac, self.m))
                self.weight_matrix = np.matmul(tmp, weight_matrix)
            else:
                self.weight_matrix = np.random.normal(loc=0, scale=self.gamma, size=(num_chars, self.m))
                self.selected_features = ["transformed_" + str(x) for x in range(self.m)]
        else:
            tmp = np.zeros((num_chars, self.m))
            enable = np.sort(list(np.random.choice(range(0, num_chars), self.m, replace=False)))
            self.selected_features = [feature_names[x] for x in enable]
            tmp[enable] = np.eye(self.m)
            self.weight_matrix = tmp

    def transform_chars(self, chars):
        chars = chars @ self.weight_matrix
        if self.random_feature.lower() == "relu":
            chars[chars < 0] = 0
        elif self.random_feature.lower() == "fourier":
            chars = np.hstack([np.sin(chars), np.cos(chars)])
        return chars

    def fit(self, chars, ret):
        if self.subsample < 1:
            ids = list(np.random.choice(range(0, ret.shape[0]), int(self.subsample * ret.shape[0]), replace=False))
            chars = chars.iloc[ids].sort_index()
            ret = ret.iloc[ids].sort_index()
        chars = self.transform_chars(chars.values)
        self.model = ForecastModel(self.model_type, self.model_params)
        self.model.fit(chars, ret.values)

    def predict(self, predict_chars):
        idx = predict_chars.index
        predicted = self.model.predict(self.transform_chars(predict_chars.values))
        return pd.DataFrame(predicted, index=idx, columns=["predicted"])


# %% Progress helpers

class Progress:
    def __init__(self, total, already_done):
        self.total = total
        self.start_done = already_done
        self.t0 = time.time()

    def show(self, done, note=""):
        frac = done / self.total
        width = 30
        bar = "#" * int(width * frac) + "-" * (width - int(width * frac))
        elapsed = time.time() - self.t0
        new = done - self.start_done
        if new > 0:
            eta = elapsed / new * (self.total - done)
            eta_s = str(datetime.timedelta(seconds=int(eta)))
        else:
            eta_s = "estimating..."
        line = (f"[{bar}] {done}/{self.total} months ({100*frac:5.1f}%) | "
                f"elapsed {datetime.timedelta(seconds=int(elapsed))} | ETA {eta_s} {note}")
        sys.stdout.write("\r" + line.ljust(130))
        sys.stdout.flush()
        return line


def log(msg):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a") as f:
        f.write(f"{stamp}  {msg}\n")


def keep_awake(on=True):
    if platform.system() == "Windows":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if on else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


# %% MFD with checkpoint/resume

class MFD:
    def __init__(self, window_length, fit_frequency, winsorize):
        self.window_length = window_length
        self.fit_frequency = fit_frequency
        self.winsorize = winsorize
        self.investors = []

    def append_investor(self, investors):
        self.investors += investors if isinstance(investors, list) else [investors]

    def set_data(self, norm_chars, mret):
        intersection = pd.merge(norm_chars.reset_index(), mret.reset_index(), on=["date", "permno"])
        intersection = intersection.set_index(["date", "permno"]).sort_index()
        self.mret = intersection[["ret"]]
        self.norm_chars = intersection[[c for c in intersection.columns if c != "ret"]]
        del intersection
        self.dates = list(self.norm_chars.index.get_level_values(level=0).unique())
        self.num_chars = self.norm_chars.shape[1]
        for inv in self.investors:
            inv.set_weights(self.num_chars, list(self.norm_chars.columns))

    def _month_done(self, i):
        return (SAVE_PATH / f"time={i}_disp.pq").exists() and (SAVE_PATH / f"time={i}_returns.pq").exists()

    def run(self):
        SAVE_PATH.mkdir(parents=True, exist_ok=True)
        CKPT_PATH.mkdir(parents=True, exist_ok=True)
        n_months = len(self.dates) - self.window_length

        # first unfinished month -> restart at the start of its refit block
        first_missing = next((i for i in range(n_months) if not self._month_done(i)), n_months)
        start = (first_missing // self.fit_frequency) * self.fit_frequency
        if first_missing == n_months:
            print("All months already computed.")
            return
        if start > 0:
            ckpt = CKPT_PATH / f"rng_block_start_{start}.pkl"
            if not ckpt.exists():
                raise SystemExit(f"Missing checkpoint {ckpt}; cannot resume consistently.")
            with open(ckpt, "rb") as f:
                np.random.set_state(pickle.load(f))
            msg = (f"RESUME: {first_missing} of {n_months} months done; restarting at month {start} "
                   f"(start of its refit block)")
        else:
            msg = f"START: {n_months} months to compute"
        print(msg)
        log(msg)

        prog = Progress(n_months, start)
        prog.show(start)
        for i in range(start, n_months):
            sample_dates = self.dates[i:(i + self.window_length + 1)]
            predict_date = sample_dates[-1]
            sample_dates = sample_dates[:-1]

            force_fit = (i % self.fit_frequency) == 0
            if force_fit:
                with open(CKPT_PATH / f"rng_block_start_{i}.pkl", "wb") as f:
                    pickle.dump(np.random.get_state(), f)
                chars = self.norm_chars.loc[sample_dates].copy()
                ret = self.mret.loc[sample_dates].copy()
                if self.winsorize:
                    ret = ret.groupby("date").ret.transform(lambda x: winsorize(x, [0.01, 0.01]))
                for l, inv in enumerate(self.investors):
                    prog.show(i, f"| refit {predict_date:%Y-%m}: investor {l+1}/{len(self.investors)}")
                    inv.fit(chars, ret)
                del chars, ret

            predict_chars = self.norm_chars.loc[predict_date].copy()
            preds = []
            for l, inv in enumerate(self.investors):
                p = inv.predict(predict_chars)
                p["investor"] = l
                preds.append(p)
            preds = pd.concat(preds)
            disp = pd.merge(preds.groupby(level=0).predicted.mean().rename("mean").to_frame(),
                            preds.groupby(level=0).predicted.std().rename("std").to_frame(),
                            left_index=True, right_index=True)
            disp["date"] = predict_date
            disp.index.name = "permno"
            disp = disp.reset_index()
            preds["predict_date"] = predict_date
            # write returns first, disp last: a month counts as done only when both exist
            preds.to_parquet(SAVE_PATH / f"time={i}_returns.pq")
            disp.to_parquet(SAVE_PATH / f"time={i}_disp.pq")

            line = prog.show(i + 1, f"| last {predict_date:%Y-%m}")
            if (i + 1) % 12 == 0 or i + 1 == n_months:
                log(line)
        print()

    def save(self):
        files = sorted(glob.glob(str(SAVE_PATH / "*_disp.pq")))
        self.dispersion = pd.concat([pd.read_parquet(f) for f in files])
        self.dispersion.to_csv(SAVE_PATH / "mfd.csv")
        log(f"DONE: wrote mfd.csv with {len(self.dispersion):,} rows")
        print(f"Wrote {SAVE_PATH / 'mfd.csv'}")


# %% Data and parameters (authors' settings)

if __name__ == "__main__":
    keep_awake(True)
    try:
        print("Loading data ...")
        norm_chars = pd.read_parquet(DATA_DERIVED / "JKP_ranknorm.pq")
        mret = pd.read_parquet(DATA_DERIVED / "RET.pq")

        norm_chars = norm_chars.reset_index()
        norm_chars.date = pd.to_datetime(norm_chars.date, format="%Y%m%d")
        norm_chars = norm_chars.set_index(["date", "permno"])

        mret = mret.rename(columns={"ret_exc_lead1m": "ret"}).reset_index()
        mret.date = pd.to_datetime(mret.date, format="%Y%m%d")
        mret = mret.set_index(["date", "permno"]).dropna()

        n = 100
        winsorize_flag = True
        window_length = 120
        fit_frequency = 12

        investors = []
        for _ in range(n):
            data_params = {"transformation": False, "m": 76, "gamma": 0.1,
                           "random_feature": "None", "colsample": 1, "subsample": 1}
            hyperparams = {"max_depth": 3, "n_estimators": 2000, "max_features": 0.05,
                           "max_samples": 0.05, "min_samples_split": 5}
            investors.append(Investor("rf", hyperparams, data_params))

        mfd = MFD(window_length, fit_frequency, winsorize_flag)
        mfd.append_investor(investors)
        mfd.set_data(norm_chars, mret)
        del norm_chars, mret
        mfd.run()
        mfd.save()
    finally:
        keep_awake(False)
