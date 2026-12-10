import numpy as np
import pandas as pd
import seaborn as sb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

df= sb.load_dataset("titanic")[["survived", "sex", "age", "sibsp", "fare", "embarked"]].copy()
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

df= pd.get_dummies(df, columns=["sex", "embarked"], drop_first=True, dtype=int)
print("Model Öncesi Hazır Sütunlar:\n", df.head(3))

X= df.drop(columns=["survived"])
y= df["survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,y, test_size=0.20, random_state=42, stratify=y
)

print(f"Eğitim Seti Boyutu. (X_train): {X_train.shape}")
print(f"Test Seti Boyutu (X_test): {X_test.shape}")

scaler= StandardScaler()

X_train_scaled= scaler.fit_transform(X_train)

X_test_scaled= scaler.transform(X_test) # Test setinde SADECE dönüştür 

X_train_scaled_df= pd.DataFrame(X_train_scaled, columns = X.columns)
print("\nStandardScaler Sonrası Eğitim Seti: ")
print(X_train_scaled_df[["age", "fare"]].describe().round(2))




