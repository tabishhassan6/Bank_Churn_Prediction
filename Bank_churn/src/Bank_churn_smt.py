import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from imblearn.over_sampling import SMOTE
df = pd.read_csv(r"Customer Churn\Churn_Modelling.csv")
print(df.head(10))
print(df.shape)
print(df.columns)
print(df.describe)
print(df.info())
df = df.drop(columns={"RowNumber","CustomerId","Surname"})
print(df.head(10))
print(df.columns)

print(df["Exited"].value_counts())
print(df["Exited"].value_counts(normalize=True))

X= df.drop("Exited",axis=1)
y = df["Exited"]

X = pd.get_dummies(X,drop_first=True)



X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

smote = SMOTE(random_state=42)
X_train_sm,y_train_sm = smote.fit_resample(X_train,y_train)

scaler = StandardScaler()
X_train =scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression(max_iter=10000,class_weight="balanced")
model.fit(X_train_sm,y_train_sm)

y_pred = model.predict(X_test)
print("Accuracy is:",accuracy_score(y_test,y_pred))
print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred))
print("Classification Report:\n",classification_report(y_test,y_pred))