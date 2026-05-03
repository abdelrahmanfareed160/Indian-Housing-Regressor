import pandas as pd
import numpy as np
from .Cleanser import Cleanser
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.preprocessing import StandardScaler
from sklearn import set_config
from copy import copy


# BasicCleanser transformer
class BasicCleanser(BaseEstimator, TransformerMixin):
  def __init__(self):
    pass

  def fit(self, X, y=None):
    self.fitted_ = True
    return self

  def transform(self, X):
    check_is_fitted(self)
    X = X.copy(deep=True)
    cleanser = Cleanser(X)
    return cleanser.clean()

# OutlierDealer transformer
class OutlierDealer(BaseEstimator, TransformerMixin):
  def __init__(self, cols, replace_nans=False):
    self.cols = cols
    self.bounds_dict = {}
    self.replace_nans = replace_nans
    pass

  def fit(self, X, y=None):
    # X = check_array(X)
    X = X.copy(deep=True)
    X[self.cols] = X[self.cols].apply(np.log1p)
    X['Size'] = X['Size'].apply(lambda r: np.sqrt(np.expm1(r)))
    if self.replace_nans:
      for col in self.cols:
        lb = X[col].quantile(0.01)
        ub = X[col].quantile(0.99)
        temp = {"ub":ub, "lb":lb}
        self.bounds_dict[col] = temp
    self.n_features_in_ = X.shape[1]
    return self

  def transform(self, X):
    check_is_fitted(self)
    X = X.copy(deep=True)
    # print(self.bounds_dict)
    # X = check_array(X)
    assert self.n_features_in_ == X.shape[1]
    X[self.cols] = X[self.cols].apply(np.log1p)
    X['Size'] = X['Size'].apply(lambda r: np.sqrt(np.expm1(r)))
    if self.replace_nans:
      for col in self.cols:
        filt = (X[col] > self.bounds_dict[col]["ub"]) | (X[col] < self.bounds_dict[col]["lb"])
        X.loc[filt, col] = np.nan
    return X


# CatImputer transformer
class CatImputer(BaseEstimator, TransformerMixin):
  def __init__(self):
    self.null_dict = {}
    self.cols_dict = {
        'Month' : ['City', 'Area Type'],
        'City' : ['Area Type', 'Month', 'Tenant Preferred'],
        'Tenant Preferred' : ['City', 'Point of Contact', 'Month'],
        'Point of Contact' : ['Tenant Preferred', 'City'],
        'Area Type' : ['City', 'Tenant Preferred', 'Point of Contact']
    }

  def calc(self, X, col):
    grp_list = copy(self.cols_dict[col])
    fill = {}
    while grp_list:
      grp = X.groupby(grp_list)
      temp_fill = grp[col].agg(lambda x: np.nan if x.mode().empty else x.mode()[0]).to_dict()
      fill[tuple(grp_list)] = temp_fill
      grp_list.pop()
    return fill

  def fit(self, X, y=None):
    X = X.copy(deep=True)
    self.features = self.cols_dict.keys()
    for name in self.features :
      self.null_dict[name] = self.calc(X, name)
    self.n_features_in_ = X.shape[1]
    return self

  def transform(self, X):
    X = X.copy(deep=True)
    check_is_fitted(self)
    assert self.n_features_in_ == X.shape[1]
    for col in self.features :
      col_dict = self.null_dict[col]
      col_lst = copy(self.cols_dict[col])
      while col_lst:
        X['temp'] = X[col_lst].apply(lambda row: tuple(row), axis=1)
        dict_key = tuple(col_lst)
        for i, j in col_dict[dict_key].items():
          filt = (X['temp'] == i) & (X[col].isna())
          X.loc[filt, col] = j
        col_lst.pop()
    X.drop(columns=['temp'], inplace=True)
    return X


# TargetScalar transformer
class TargetScaler(BaseEstimator, TransformerMixin):
  def __init__(self):
    self.scaler = StandardScaler()

  def fit(self, X, y=None):
    X = X.copy(deep=True)
    X = check_array(X)
    X = np.log1p(X)
    self.scaler.fit(X)
    self.is_fitted_ = True
    return self

  def transform(self, X):
    check_is_fitted(self)
    X = X.copy(deep=True)
    X = check_array(X)
    X = np.log1p(X)
    X = self.scaler.transform(X)
    return X

  def inverse_transform(self, X):
    check_is_fitted(self)
    X = check_array(X)
    X = self.scaler.inverse_transform(X)
    X = np.expm1(X)
    return X