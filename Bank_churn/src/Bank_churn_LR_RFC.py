import pandas as pd
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix,classification_report,roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv(r"Bank_Churn_DS\Churn_Modelling.csv")
print(df.head(10))
print(df.shape)
print(df.describe())
print(df.info())
print(df.columns)


df =df.drop(["RowNumber","CustomerId","Surname"],axis=1)

print(df["Exited"].value_counts())
df = pd.get_dummies(df,drop_first=True)

X = df.drop("Exited",axis=1)
y = df["Exited"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
scaler =  StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


model = LogisticRegression(max_iter=1000,class_weight="balanced")
model.fit(X_train,y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
print("ROC AUC SCORE:",roc_auc_score(y_test,y_prob))

print(y_train.value_counts())

y_pred_new = (y_prob > 0.6).astype(int)
print(classification_report(y_test,y_pred_new))

pipeline = Pipeline([
    ("scaler",StandardScaler()),
    ("model",LogisticRegression(max_iter =1000,class_weight= "balanced"))
])
scores =cross_val_score(pipeline,X,y,cv=5,scoring="f1")
print(scores)


rfc = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42  
)
rfc.fit(X_train,y_train)

y_pred_rfc = rfc.predict(X_test)
y_prob_rfc = rfc.predict_proba(X_test)[:,1]
print(confusion_matrix(y_test,y_pred_rfc))
print(classification_report(y_test,y_pred_rfc))
print("ROC AUC Score:",roc_auc_score(y_test,y_prob_rfc))


pipeline = Pipeline([
    ("rfc",RandomForestClassifier(n_estimators=200,max_depth=None,class_weight="balanced",n_jobs=-1,random_state=42))  
])
scores = cross_val_score(pipeline,X,y,cv=5,scoring="f1")
print(scores)

y_pred_new_rfc = (y_prob_rfc > 0.4).astype(int)
print(classification_report(y_test,y_pred_new_rfc))






