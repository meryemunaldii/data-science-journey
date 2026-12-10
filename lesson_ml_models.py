import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split  #veriyi eğitim ve test olarak böler
from sklearn.preprocessing import StandardScaler   #veriyi standartlaştırır. 
from sklearn.linear_model import LogisticRegression  #sınıflandırma için doğrusal model
from sklearn.tree import DecisionTreeClassifier   #if else mantığıyla çalışan aağç modeli
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


#veriyi bozmamak için copy alıypruz.
df= sb.load_dataset("titanic")[["survived", "pclass", "sex", "age", "sibsp", "fare", "embarked"]].copy()
df["age"]= df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
df= pd.get_dummies(df, columns=["sex", "embarked"], drop_first=True, dtype=int)
#dummies veri setindeki string olan sütunları 0 ve 1 lere çevirir.

#modelin tahminde bulunurken kullanacağı ipuçları
X= df.drop(columns=["survived"])
y= df["survived"]    #modelin tahmni etmeye çalışacağı sonuç
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)   #%80 train %20 teset olarak ayırdık.
#42 ise kodu her çalıştırdığımızda aynı rastgele bölünmenin yapılmasını sağlar

scaler= StandardScaler()   #yaş ve bilet fiyatı farklı ölçeklerde olduğu için StandartScaler kullanıyoruz
X_train_scaled = scaler.fit_transform(X_train)  #fit transform SADECE eğitim setine uygulanır. ortlama ve standart sapma eğitim verisinden öğrenilir
X_test_scaled = scaler.transform(X_test)   #transform test setine uygulanır. test setiinin istatistiğine bakılmaz, eğitmden öğrenilen kural uygulanır

log_model= LogisticRegression(random_state=42)  #ikili sınıflandırma yapan(0-1) temel ve hızlı bir modeldir
log_model.fit(X_train_scaled, y_train)   #.fit model eğitim verisindeki örüntüleri ve ağırlıkları öğrenir
y_pred_log = log_model.predict(X_test_scaled)   #.predict öğrendiği kurallarla hiç görmediği test verisi için 0 veya 1 tahmnii üretir
print("-- MODEL 1: LOJİSTİK REGRESYON SONUÇLARI ---")
print(f"Doğruluk orani(accuracy): %{accuracy_score(y_test, y_pred_log) * 100:.2f}")
print("\n Detaylı Sınıflandrıma Raporu:\n", classification_report(y_test, y_pred_log))
#precision, recall ve f1 scor değrelrini sınıf bazında gösteren detaylı raporlama


"""ağaç tabanlı modeller mesafe hesaplamadığı için ölçeklendiremye ihtiayç duymaz. 
bu yüzden doğrudan ham X_train ve X_testile eğitebilirz."""
tree_model= DecisionTreeClassifier(max_depth=4, random_state=42)
tree_model.fit(X_train, y_train)
y_pred_tree= tree_model.predict(X_test)

"""max_depth=4 -> Ağacın en fazla 4 seviye derinleşmesine izin verir. Sınırsız bırakılırsa eğitim
 verisini ezberler (Overfitting) ve test setinde başarısı düşer."""

print("--- MODEL 2: KARAR AĞACI(MAX_DEPTH=4) SONUÇLARI ---")
print(f"Doğruluk oranı(accuracy: %{accuracy_score(y_test, y_pred_tree) *100:.2f})")

#2x2 lik hata matrisine dönüştürür.
cm= confusion_matrix(y_test, y_pred_log)

plt.figure(figsize=(6,4))  # 6x4 inç boyutunda yeni bir grafik penceresi açar

sb.heatmap(  #ısı haritası çizimi
    cm,
    annot=True,  #kutuların içine sayıları yazar
    fmt="d",   #sayıları bilimsel gösterim yerine decimal yazar
    cmap="Blues",
    xticklabels=["Öldü(0)", "Kurtuldu (1)"],
    yticklabels=["Öldü(0)", "Kurtuldu (1)"]
)

plt.title("Lojistik Regresyon - Confusion Matrix")
plt.xlabel("Modelin Tahmini (Predict)")
plt.ylabel("Gerçek Durum (Actual)")

plt.tight_layout()
plt.savefig("confusion_matrix_titanic.png", dpi=300)
plt.show()





















