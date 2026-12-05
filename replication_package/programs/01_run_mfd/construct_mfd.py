"""
Replication code for:
Machine Forecast Disagreement

Authors:
Turan G. Bali, Bryan T. Kelly, Mathis Moerke, and Jamil Rahman

Purpose:
Extracts returns, market cap, and stock characteristics from 
Jensen et al. (2023) raw data
"""

import pandas as pd
import numpy as np
np.random.seed(987654321)
import os
import glob
import datetime
from scipy.stats.mstats import winsorize
import pickle
import platform
import xgboost as xgb

def maybe_patch_sklearn():
   
    if platform.system() not in ("Windows", "Linux"):
        return False

    try:
        from sklearnex import patch_sklearn  # provided by scikit-learn-intelex
        patch_sklearn()
        return True
    except Exception:
        return False

SKLEARNEX_ENABLED = maybe_patch_sklearn()
if not SKLEARNEX_ENABLED:
    print("sklearnex not available; using standard scikit-learn.")

from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Lasso, Ridge, ElasticNet, HuberRegressor, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.base import BaseEstimator

# %% Functions

def charNorm(df, flag = True):
    ranker = lambda x: 2*x.rank(method = "dense", pct = True) - 1
    if flag:
        df = df.groupby(level = 0, group_keys=False).apply(lambda x: ranker(x))
    else:
        df = ranker(df)
    return df

class KFoldMonths(KFold):
    def __init__(self, n_splits=5, weighted=False):
        self.n_splits = n_splits
        self.weighted = weighted

    def split(self, X, y=None, groups=None):
        if self.weighted:
            dates = X.groupby(level=0).size().sort_index()
            cum_w = dates.cumsum() / dates.sum()
            idx = np.searchsorted(cum_w, np.linspace(0, 1, self.n_splits, endpoint=False)[1:])
            dates_split = np.array_split(dates.index, idx)
        else:
            dates_split = np.array_split(np.sort(X.index.get_level_values(0).unique()), self.n_splits)
        for i in range(self.n_splits):
            val_dates = dates_split[i]
            val_index = np.argwhere(X.index.get_level_values(0).isin(val_dates)).T[0]

            test_dates = []
            for j in set(range(0, self.n_splits)) - set([i]):
                test_dates.append(dates_split[j])

            test_dates = np.concatenate(test_dates)

            test_index = np.argwhere(X.index.get_level_values(0).isin(test_dates)).T[0]
            yield test_index, val_index
            
# %% Classes

class ForecastModel(BaseEstimator):
    def __init__(self, m_type, params):
        self.m_type = m_type
        
        if self.m_type == "lasso":
            self.model = Lasso(fit_intercept = True, **params)
        elif self.m_type == "OLS":
            self.model = LinearRegression(fit_intercept = True, **params)
        elif self.m_type == "ridge":
            self.model = Ridge(fit_intercept = True, **params)
        elif self.m_type == "huber":
            self.model = HuberRegressor(fit_intercept = True, **params, epsilon = 1.35)
            
        elif self.m_type == "enet":
            self.model = ElasticNet(fit_intercept = True, **params)
        elif self.m_type == "rf":
            self.model = RandomForestRegressor(criterion = 'squared_error',
                                          n_jobs = n_jobs,
                                          **params) 
        elif self.m_type == "xgbm":
            device = "cpu"
            tree_method = "hist"
    
            self.model = xgb.XGBRegressor(tree_method = tree_method,
                                       objective = "reg:squarederror",
                                       #objective = "reg:pseudohubererror",
                                       #huber_slope = 1,
                                       eval_metric= "rmse",
                                       device = device,
                                       verbosity = 0, 
                                       nthread =8,
                                       **params) 
            
    def fit(self, X, y):
        if self.m_type == "rf":
            self.model.fit(X, np.ravel(y))
        else:
            self.model.fit(X, y)
            
    def predict(self, X):
        predicted = self.model.predict(X)
        return predicted
    
    def score(self, X, y):
        predicted = self.predict(X)
        return - mean_squared_error(y, predicted)

def pseudo_huber(delta, r):
    return delta**2 * (np.sqrt(1+r**2/delta**2) - 1)

def pseudo_huber_loss(estimator, X, y):
    if isinstance(y, pd.DataFrame):
        y = np.ravel(y.values)
    y_pred = estimator.predict(X)
    res = y_pred - y
    
    return -np.sqrt(np.mean(pseudo_huber(1, res)))



class Investor():
    
    def __init__(self, model_type, model_params, data_params):
        
        self.transformation = data_params["transformation"]
        self.m = data_params["m"]
        self.gamma = data_params["gamma"]
        self.random_feature = data_params["random_feature"]
        
        if "subsample" in data_params.keys():
            self.subsample = data_params["subsample"]
        else:
            self.subsample = 1
            
        if "colsample" in data_params.keys():
            self.colsample = data_params["colsample"]
        else:
            self.colsample = 1
                
        self.model_type = model_type
        self.model_params = model_params
        self.selected_features = None
        
    def set_weights(self, num_chars, feature_names):
        if self.transformation:
            if self.colsample < 1:
                m_frac = int(np.round(num_chars*self.colsample))
                tmp = np.zeros((num_chars, m_frac))
                enable = np.sort(list(np.random.choice(range(0,num_chars),m_frac, replace = False)))
                self.selected_features = [feature_names[x] for x in enable]
                tmp[enable] = np.eye(m_frac)
                
                weight_matrix = np.random.normal(loc=0, scale=self.gamma, size=(m_frac, self.m))
                self.weight_matrix = np.matmul(tmp, weight_matrix)
            else:
                self.weight_matrix = np.random.normal(loc=0, scale=self.gamma, size=(num_chars, self.m))
                self.selected_features = ["transformed_" + str(x) for x in range(self.m)]
        else:
            tmp = np.zeros((num_chars, self.m))
            enable = np.sort(list(np.random.choice(range(0,num_chars),self.m, replace = False)))
            self.selected_features = [feature_names[x] for x in enable]
            tmp[enable] = np.eye(self.m)
            self.weight_matrix = tmp
            
    def transform_chars(self, chars):
        chars = chars @ self.weight_matrix
        
        if self.random_feature.lower() == "relu":
            chars[chars<0]=0
        elif self.random_feature.lower() == "fourier":
            chars = np.hstack(
                [
                    np.sin(chars),
                    np.cos(chars)
                    ])
           
        return chars
    
    def to_dict(self):
        config = {
            "transformation": self.transformation,
            "m": self.m,
            "gamma": self.gamma,
            "random_feature": self.random_feature,
            "model_type": self.model_type,
            "subsample": self.subsample,
            "colsample": self.colsample,
            }
        config.update(self.model_params)
        return config
    
    def to_Series(self):
        series = pd.Series()
        series["transformation"] = self.transformation
        series["m"] = self.m
        series["gamma"] = self.gamma
        series["random_feature"] = self.random_feature
        series["model_type"] = self.model_type
        series = pd.concat([series, pd.Series(self.model_params)])
        
        return series.to_frame(name = 1).T
        
    def fit(self, chars, ret):
        if self.subsample < 1:
            ids = list(np.random.choice(range(0,ret.shape[0]), int(self.subsample * ret.shape[0]), replace = False))
            chars = chars.iloc[ids].sort_index()
            ret = ret.iloc[ids].sort_index()            
        chars = self.transform_chars(chars.values)
        self.model = ForecastModel(self.model_type, self.model_params)
        self.model.fit(chars, ret.values)
        
    def predict(self, predict_chars):
        idx = predict_chars.index
        predict_chars = self.transform_chars(predict_chars.values)
        predicted = self.model.predict(predict_chars)
        return pd.DataFrame(predicted, index=idx, columns=["predicted"])

  
class MFD():
    
    def __init__(self, window_length, fit_frequency, winsorize):
        self.window_length = window_length
        self.fit_frequency = fit_frequency
        self.winsorize = winsorize
        self.investors = []
        self.predictions = []
    
    def get_config(self):
        config = {}
        investors = {}
        for i in range(self.n_investors()):
            investors[i] = self.investors[i].to_dict()
        config["window_length"] = self.window_length
        config["fit_frequency"] = self.fit_frequency
        config["winsorize"] = self.winsorize
        config["investors"] = investors
        return config        

    def generate_save_name(self):
                        
        self.store_path = save_path
        os.makedirs(self.store_path, exist_ok = True)
        
        # with open(self.store_path + "/config.pkl", 'wb') as handle:
        #     pickle.dump(self.get_config(), handle, protocol=pickle.HIGHEST_PROTOCOL)
        
        # print("Written config file to {}".format(self.store_path))
        
    def append_investor(self, investors):
        if isinstance(investors, list):
            self.investors = self.investors + investors
        else:
            self.investors.append(investors)
            
    def n_investors(self):
        return len(self.investors)
        
    def set_data(self, norm_chars, mret):
        intersection = pd.merge(norm_chars.reset_index(), mret.reset_index(), on = ["date","permno"])
        intersection = intersection.set_index(["date","permno"]).sort_index()
        
        mret = intersection[["ret"]]
    
        norm_chars = intersection[[c for c in intersection.columns if not c=="ret"]]
        
        self.mret = mret
        self.norm_chars = norm_chars
        
        self.dates = list(self.norm_chars.index.get_level_values(level=0).unique())
    
        # number of characteristics
        self.num_chars = self.norm_chars.shape[1]
        
        # initialize weights for each investor
        for i in range(self.n_investors()):
            self.investors[i].set_weights(self.num_chars, list(self.norm_chars.columns))
            
    def run(self):
        
        self.generate_save_name()
    
        for i in range(len(self.dates) - (self.window_length)):
            
            print("{}: - Start with time period {}".format(
                str(datetime.datetime.now()),
                i))
        
            file_name = self.store_path + "/time={}_disp.pq".format(i)
            
            start_idx = i
                
            sample_dates = self.dates[start_idx:(i+self.window_length+1)]
            predict_date = sample_dates[-1]
            sample_dates = sample_dates[:-1]
            
            chars = self.norm_chars.loc[sample_dates].copy()
            ret = self.mret.loc[sample_dates].copy()
                        
            if self.winsorize:
                ret = ret.groupby("date").ret.transform(lambda x: winsorize(x, [0.01, 0.01]))
            
            predict_chars = self.norm_chars.loc[predict_date].copy()
            
            force_fit = (i%self.fit_frequency) == 0
            
            return_predictions = []
  
            if force_fit:
                print("Fiting for investors")
                for l in range(0, self.n_investors()):
                    self.investors[l].fit(chars, ret)
                
            for l in range(0, self.n_investors()):
                predict_investor = self.investors[l].predict(predict_chars)
                predict_investor["investor"] = l
                return_predictions.append(predict_investor)
            
            return_predictions = pd.concat(return_predictions)
            dispersion_std = return_predictions.groupby(level=0).predicted.std()
            dispersion_std.name = "std"
            dispersion_std = dispersion_std.to_frame()
            dispersion_mean = return_predictions.groupby(level=0).predicted.mean()
            dispersion_mean.name = "mean"
            dispersion_mean = dispersion_mean.to_frame()
            dispersion = pd.merge(dispersion_mean, dispersion_std, left_index = True, right_index = True)
            dispersion["date"] = predict_date
            dispersion.index.name = "permno"
            dispersion = dispersion.reset_index()
            dispersion.to_parquet(file_name)
            
            return_predictions["predict_date"] = predict_date
            
            return_predictions.to_parquet(file_name.replace("_disp","_returns"))
            
            del return_predictions
        
        self.aggregate_singles()
                
    def aggregate_singles(self):
        files = glob.glob(self.store_path + "/*_disp.pq")
        dispersion = []
        for file in files:
            dispersion.append(pd.read_parquet(file))
        self.dispersion = pd.concat(dispersion)
        
    def save(self):
        self.dispersion.to_csv(self.store_path + "/mfd.csv")
        
        # investor_info = []
        # for i in range(self.n_investors()):
        #     inv_info = self.investors[i].to_Series()
        #     inv_info["investor"] = i
        #     investor_info.append(inv_info)
        # investor_info = pd.concat(investor_info)    

        # investor_info.to_parquet(self.store_path + "/config.pq")
        # print("Dispersion and investor config saved to {}".format(self.store_path))

    
# %% parameters
n_jobs = 16
device = "cpu"


from pathlib import Path

def get_project_root():
    if "__file__" in globals():
        return Path(__file__).resolve().parents[2]
    else:
        # interactive / notebook / IDE execution
        return Path.cwd().resolve()

ROOT = get_project_root()

DATA_DERIVED = ROOT / "data" / "derived"
save_path = "data/mfd"

os.makedirs(save_path, exist_ok = True)

# %%
# Data settings
norm_chars = pd.read_parquet(DATA_DERIVED / 'JKP_ranknorm.pq')
mret = pd.read_parquet(DATA_DERIVED / 'RET.pq')
    
norm_chars = norm_chars.reset_index()
norm_chars.date = pd.to_datetime(norm_chars.date, format = "%Y%m%d")
norm_chars = norm_chars.set_index(["date","permno"])

mret = mret.rename(columns = {"ret_exc_lead1m": "ret"})
mret = mret.reset_index()
mret.date = pd.to_datetime(mret.date, format = "%Y%m%d")
mret = mret.set_index(["date","permno"])
mret = mret.dropna()

# %% construct MFD
n = 100

winsorize_flag = True
window_length = 120
fit_frequency = 12

investors = []
for i in range(n):
    
    data_params = {
        'transformation': False,
        'm': 76,
        'gamma': 0.1,
        'random_feature': 'None',
        'colsample': 1,
        'subsample': 1,
        } 
    
    model_type = "rf"
    hyperparams = {
        "max_depth": 3,
        "n_estimators": 2000,
        "max_features": 0.05,
        "max_samples": 0.05,
        "min_samples_split": 5, 
        }
    
    investors.append(Investor(model_type, hyperparams, data_params))
    
mfd = MFD(window_length, fit_frequency, winsorize_flag)
mfd.append_investor(investors)
mfd.set_data(norm_chars, mret)
mfd.run()
mfd.save()
    
    
    
        
        
        
        