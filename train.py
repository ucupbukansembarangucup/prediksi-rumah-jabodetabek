import json, joblib, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

num=["land_size_m2","building_size_m2","bedrooms","bathrooms","floors","carports","garages"]
cat=["city","district"]
raw=pd.read_csv("data/mentah.csv")
df=raw[cat+num+["price_in_rp"]].dropna(subset=["price_in_rp","land_size_m2","building_size_m2"]).drop_duplicates()
for c in ["price_in_rp","land_size_m2","building_size_m2"]:
    df=df[df[c].between(df[c].quantile(.01),df[c].quantile(.99))]
df.to_csv("data/rumah_jabodetabek.csv",index=False)
print(len(raw),len(df),df.isna().sum().to_dict())
X,y=df[cat+num],df.price_in_rp
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42)
luas=["land_size_m2","building_size_m2"]
pre=ColumnTransformer([("luas",Pipeline([("log",FunctionTransformer(np.log1p)),("s",StandardScaler())]),luas),("num",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),[c for c in num if c not in luas]),
  ("cat",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=10,sparse_output=False),cat)])
models={"Linear Regression":(LinearRegression(),{"fit_intercept":[True,False],"positive":[False,True]},4),
 "Random Forest":(RandomForestRegressor(random_state=42),{"n_estimators":[100,200],"max_depth":[12,18,None],"min_samples_leaf":[1,2,4],"max_features":[0.3,0.6]},8),
 "Gradient Boosting":(GradientBoostingRegressor(random_state=42),{"n_estimators":[200,400],"learning_rate":[0.03,0.1],"max_depth":[2,3,4]},8)}
hasil,best={},{}
for nama,(est,grid,n) in models.items():
    pipe=Pipeline([("pre",pre),("m",TransformedTargetRegressor(est,func=np.log,inverse_func=np.exp))])
    s=RandomizedSearchCV(pipe,{"m__regressor__"+k:v for k,v in grid.items()},n_iter=n,cv=KFold(5,shuffle=True,random_state=42),
        scoring="neg_root_mean_squared_error",random_state=42).fit(Xtr,ytr)
    p=s.predict(Xte)
    hasil[nama]={"CV_RMSE":float(-s.best_score_),"Test_MAE":float(mean_absolute_error(yte,p)),
      "Test_RMSE":float(np.sqrt(mean_squared_error(yte,p))),"Test_R2":float(r2_score(yte,p)),
      "Test_MdAPE":float(np.median(np.abs(p-yte)/yte)*100),"params":{k.split("__")[-1]:v for k,v in s.best_params_.items()}}
    best[nama]=s.best_estimator_; print(nama,hasil[nama],flush=True)
nama=min(hasil,key=lambda k:hasil[k]["CV_RMSE"]); m=best[nama]
joblib.dump(m,"model.joblib",compress=3)
json.dump({"terbaik":nama,"hasil":hasil},open("hasil.json","w"),indent=2)
t=pd.DataFrame(hasil).T
fig,ax=plt.subplots(1,2,figsize=(11,4))
(t[["CV_RMSE","Test_MAE","Test_RMSE"]].astype(float)/1e6).plot.bar(ax=ax[0],rot=10,title="Error (Rp juta)")
t.Test_R2.astype(float).plot.bar(ax=ax[1],rot=10,title="R² data uji"); plt.tight_layout(); plt.savefig("grafik_perbandingan.png",dpi=130)
p=m.predict(Xte)
imp=pd.Series(permutation_importance(m,Xte,yte,n_repeats=5,random_state=42).importances_mean,X.columns).sort_values()
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].scatter(yte/1e9,p/1e9,s=5,alpha=.4); h=yte.max()/1e9; ax[0].plot([0,h],[0,h],"r"); ax[0].set(xlabel="Aktual (Rp miliar)",ylabel="Prediksi",title=nama)
imp.plot.barh(ax=ax[1],title="Permutation importance"); plt.tight_layout(); plt.savefig("evaluasi_model_terbaik.png",dpi=130)
print("TERBAIK",nama,imp[::-1].round(3).to_dict())
