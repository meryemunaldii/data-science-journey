import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt

#titanic veri setini yükledik
df=sb.load_dataset("titanic")
print("Veri boyutu: ", df.shape)
print("Eksik değer sayıları: ", df.isna().sum()[df.isna().sum() > 0 ])


df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

df = df.drop(columns=["deck"])   #çok fazla eksik içeren deck sütununu analiz dışı bırakalım

#istatistik ve aykırı değer analizi
Q1, Q3 = np.percentile(df["fare"], [25,75])
IQR= Q3- Q1
ust_sinir= Q3 + 1.5 * IQR

aykiri_biletler = df[df["fare"]> ust_sinir]
print(f"Bilet Fiyatı Çarpıklığı: {df['fare'].skew():.2f}")
print(f"IQR Üst Sınırı: {ust_sinir:.2f} | Aykırı yüksek bilet sayısı: {len(aykiri_biletler)}")

sb.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Titanic Veri Seti - EDA", fontsize = 15, fontweight= "bold")

sb.barplot(data=df, x="sex", y="survived", hue="sex", palette= "Set2", legend= False, ax= axes[0,0])
axes[0,0].set_title("1.Cinsiyete Göre Hayatta Kalma Oranı")
axes[0,0].set_ylabel("Hayatta Kalma Oranı (0-1)")

sb.countplot(data=df, x="class", hue="survived", palette="pastel", ax=axes[0,1])
axes[0,1].set_title("2.Yolcu Sınıfına Göre Hayatta Kalma Sayıları")

sb.histplot(data=df, x="age", hue="survived", kde=True, element="step", ax=axes[1,0])
axes[1,0].set_title("3.Yaş Dağılımı ve Hayatta Kalma")


sb.boxplot(data=df, x= "class", y="fare", palette="muted", legend=False, ax=axes[1,1])
axes[1,1].set_title("4.Sınıflara Göre Bilet Fiyatı ve Aykırı Değerler")

plt.tight_layout
plt.savefig("titanic_eda_dashboard.png", dpi=300)
plt.show()













