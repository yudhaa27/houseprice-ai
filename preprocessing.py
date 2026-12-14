import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

def semantic_clean(frame):
    z = frame.copy()
    # Kode tipe rumah adalah kategori nominal.
    z['MSSubClass'] = z['MSSubClass'].map(lambda v: str(v) if pd.notna(v) else np.nan)
    # Dokumentasi menyatakan NA pada atribut berikut berarti tidak ada fasilitas.
    for c in ['Alley','PoolQC','Fence','MiscFeature']:
        z[c] = z[c].astype(object).fillna('NotPresent')
    # Hanya isi ketiadaan jika indikator fisik menguatkan interpretasi.
    garage_absent = z['GarageCars'].eq(0) & z['GarageArea'].eq(0)
    basement_absent = z['TotalBsmtSF'].eq(0)
    fireplace_absent = z['Fireplaces'].eq(0)
    for mask, cols in [
        (garage_absent, ['GarageType','GarageFinish','GarageQual','GarageCond']),
        (basement_absent, ['BsmtQual','BsmtCond','BsmtExposure','BsmtFinType1','BsmtFinType2']),
        (fireplace_absent, ['FireplaceQu'])]:
        for c in cols:
            z[c] = z[c].astype(object)
            z.loc[mask & z[c].isna(), c] = 'NotPresent'
    z.loc[garage_absent & z['GarageYrBlt'].isna(), 'GarageYrBlt'] = 0
    z['MasVnrType'] = z['MasVnrType'].astype(object)
    z.loc[z['MasVnrArea'].eq(0) & z['MasVnrType'].isna(), 'MasVnrType'] = 'NotPresent'
    return z

def add_features(frame):
    z=semantic_clean(frame)
    z['TotalSF']=z.TotalBsmtSF+z['1stFlrSF']+z['2ndFlrSF']
    z['HouseAge']=(z.YrSold-z.YearBuilt).clip(lower=0)
    z['RemodelAge']=(z.YrSold-z.YearRemodAdd).clip(lower=0)
    z['TotalBathrooms']=z.FullBath+.5*z.HalfBath+z.BsmtFullBath+.5*z.BsmtHalfBath
    for name,col in [('HasGarage','GarageCars'),('HasBasement','TotalBsmtSF'),('HasFireplace','Fireplaces')]:
        z[name]=z[col].gt(0).astype(float).where(z[col].notna())
    return z

def robust_features(frame):
    z=add_features(frame)
    for c in ['LotArea','LotFrontage','GrLivArea','TotalSF','TotalBsmtSF','1stFlrSF','2ndFlrSF','GarageArea','MasVnrArea']:
        z[c]=np.log1p(z[c].clip(lower=0))
    return z

class QuantileClipper(BaseEstimator, TransformerMixin):
    def __init__(self,q=.005): self.q=q
    def fit(self,X,y=None):
        self.lower_=np.quantile(X,self.q,axis=0); self.upper_=np.quantile(X,1-self.q,axis=0); return self
    def transform(self,X): return np.clip(X,self.lower_,self.upper_)
