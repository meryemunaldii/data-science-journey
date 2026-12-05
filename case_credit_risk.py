import numpy as np
import pandas as pd

# 1. Tablo: Müşteri Demografik Bilgileri
musteriler = pd.DataFrame({
    "musteri_id": [10, 20, 30, 40, 50, 60],
    "sehir": ["İstanbul", "Ankara", "Adana", "İzmir", "Bursa", "Adana"],
    "aylik_gelir": [45000, 32000, np.nan, 68000, 28000, 250000], # Dikkat: Eksik veri ve 250.000'lik uç değer var!
    "egitim": ["Lisans", "Yüksek Lisans", "Lise", "Lisans", "Önlisans", "Doktora"]
})

# 2. Tablo: Kredi Başvuruları
basvurular = pd.DataFrame({
    "basvuru_id": [1, 2, 3, 4, 5, 6, 7],
    "musteri_id": [10, 20, 10, 30, 40, 60, 99], # Dikkat: 99 numaralı müşteri 'musteriler' tablosunda yok!
    "kredi_turu": ["İhtiyaç", "Konut", "Taşıt", "İhtiyaç", "Konut", "İhtiyaç", "Taşıt"],
    "talep_tutar": [50000, 1200000, 350000, 40000, 1500000, 80000, 200000],
    "onay_durumu": ["Onaylandı", "Reddedildi", "Onaylandı", "Onaylandı", "Onaylandı", "Reddedildi", "Reddedildi"]
})

df= pd.merge(musteriler, basvurular, how="left", on= "musteri_id")
secili_sehirler= df[df["sehir"].isin(["İstanbul","Adana"])]
print("Seçili şehirlerin tablosu: ", secili_sehirler)

df["aylik_gelir"] = df["aylik_gelir"].fillna(df["aylik_gelir"].median())
print("Na lar gitmiş hali: ",df)

q1, q3 = np.percentile(df["aylik_gelir"], [25,75])
print(f"Q1 (%25): {q1}, Q3 (%75): {q3}")

df["gelir_temiz"]= np.clip(df["aylik_gelir"],a_min=25000, a_max=80000)
print("Temiz gelirli hali: ",df["gelir_temiz"])

df["borc_gelir_orani"] = df["talep_tutar"] / df["gelir_temiz"]
df["risk_grubu"] = np.where(df["borc_gelir_orani"] > 10, "Yüksek Risk", "Normal Risk")
print("risk analiz tablosu: ", df[["basvuru_id", "talep_tutar", "gelir_temiz", "borc_gelir_orani", "risk_grubu"]])

print("onay duurm yüzdelelri: :\n", df["onay_durumu"].value_counts(normalize=True) * 100)

pivot = pd.pivot_table(
    df,
    index="kredi_turu",
    columns="onay_durumu",
    values="talep_tutar",
    aggfunc="mean",
    fill_value=0
)
print("kredi türü ve onay durmuna göre ortalama talep: ",pivot)

df["hedef"] = df["onay_durumu"].map({"Onaylandı": 1, "Reddedildi": 0})

X = df[["gelir_temiz", "talep_tutar", "borc_gelir_orani"]].to_numpy()
print("ml özellik matrisi",X.shape)
print("sütun bazlı ortalmalar:", np.round(np.mean(X, axis=0), 2))

