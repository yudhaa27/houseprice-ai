from pathlib import Path
import joblib, numpy as np, pandas as pd
from xgboost import XGBRegressor
ROOT = Path(__file__).resolve().parent
prep = joblib.load(ROOT/'models/xgb_preprocessing.joblib')
model = XGBRegressor(n_jobs=2)
model.load_model(str(ROOT/'models/xgboost.ubj'))
X = pd.read_csv(ROOT/'data/example.csv')
p = model.predict(prep.transform(X))
np.testing.assert_allclose(p, np.load(ROOT/'data/xgb_expected.npy'), rtol=1e-6, atol=1e-6)
ridge = joblib.load(ROOT/'models/ridge.joblib')
import json
m = json.loads((ROOT/'models/metadata.json').read_text())
price = m['ridge_weight']*np.expm1(ridge.predict(X)) + m['xgb_weight']*np.expm1(p)
assert np.isfinite(price).all()
print('PASS: model XGBoost portable dan Ridge berhasil dimuat')
print('Prediksi hybrid contoh:', price)
