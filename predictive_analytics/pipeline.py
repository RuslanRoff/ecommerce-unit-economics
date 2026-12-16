import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

rng = np.random.default_rng(42)
n = 3000
X = pd.DataFrame({"orders": rng.poisson(3,n)+1, "recency_days": rng.integers(1,91,n), "average_order": rng.gamma(4,300,n)})
logit = -1 + .25*X.orders - .025*X.recency_days + .0003*X.average_order
y = rng.binomial(1, 1/(1+np.exp(-logit)))
X.assign(repeat_purchase=y).to_csv("synthetic_data.csv", index=False)
a,b,c,d = train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
baseline = DummyClassifier(strategy="prior")
for name,m in [("baseline",baseline),("model",model)]:
    m.fit(a,c)
    pred=m.predict_proba(b)[:,1]
    print(name, {"ROC_AUC":roc_auc_score(d,pred),"PR_AUC":average_precision_score(d,pred),"Brier":brier_score_loss(d,pred)})
joblib.dump(model,"model.joblib")
print("Example probability:",model.predict_proba(b.iloc[:1])[:,1])
