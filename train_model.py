import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

df=pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
df["TotalCharges"]=df["TotalCharges"].fillna(df["TotalCharges"].median())
df=df.drop(columns=["customerID"])
X=df.drop("Churn",axis=1)
y=LabelEncoder().fit_transform(df["Churn"])
cat=X.select_dtypes(include="object").columns
pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),cat)],remainder="passthrough")
model=Pipeline([("pre",pre),("clf",RandomForestClassifier(random_state=42))])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
model.fit(Xtr,ytr)
print(classification_report(yte,model.predict(Xte)))
joblib.dump(model,"model.pkl")
print("Saved model.pkl")
