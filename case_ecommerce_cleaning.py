import numpy as np
import pandas as pd

np.random.seed(42)

# Ham müşteri ve sipariş verisi
df = pd.DataFrame({
    "siparis_id": [101, 102, 103, 104, 105, 106, 107, 103],
    "musteri": ["  ali yılmaz", "AYŞE KAYA ", "mehmet demir", "Zeynep Ak", "caner öztürk", "  ali yılmaz", "elif şahin", "mehmet demir"],
    "kategori": ["Elektronik", "Giyim", "Elektronik", "Kitap", "Elektronik", "Elektronik", "Giyim", "Elektronik"],
    "tutar": ["4500", "320", "12500", np.nan, "45000", "2100", "450", "12500"],
    "indirim_orani": [0.10, 0.20, 0.05, 0.0, 0.15, 0.10, 0.25, 0.05],
    "tarih": ["2026-11-02", "2026-11-07", "2026-11-08", "2026-11-11", "2026-11-14", "2026-11-15", "2026-11-18", "2026-11-08"]
})

df = pd.DataFrame(df)

print("Orijinal DataFrame:\n", df)

#tekrar eden verileri temizleme 
print("Tekrarlayan satır sayısı: ",df.duplicated().sum())
df= df.drop_duplicates().reset_index(drop=True) #tekrarlayan satırları siler ve indexleri resetler.
print("Tekrarlayan satırlar temizlendikten sonra DataFrame:\n", df)

df["musteri"] = df["musteri"].str.strip().str.title() #boşlukları sil ve baş harfleri büyüt

df["tutar"] = df["tutar"].astype(float)  #tutar sütununu float tipine çeviriyoruz.
df["tutar"] = df["tutar"].fillna(df["tutar"].median()) #nan olanları medyan ile doldur

median_deger = df["tutar"].median()  #tutar sütununun medyanını hesapla
print("MEadian değerim: ", median_deger)
print(df)


df["tutar_temiz"] = np.clip(df["tutar"], a_min=200, a_max=15000)
print(df)

df["net_tutar"]= df["tutar_temiz"] * (1 - df["indirim_orani"])
print("Net tutar: ", df["net_tutar"])

df["tarih"] = pd.to_datetime(df["tarih"])
df["haftasonu_mu"]= np.where(df["tarih"].dt.dayofweek >=5, 1, 0)
print("Hafta sonu mu sütunu eklendikten sonra DataFrame:\n", df)

grup = df.groupby("kategori").agg(
    net_ciro = ("net_tutar", "sum"),
    ort_siparis =("tutar", "mean")
)
print(grup)

df_ml = pd.get_dummies(df, columns=["kategori"], dtype=int)
print("one hot encoding sonrası sütunlar: ", df_ml.columns.tolist())

X_tek_ozellik = df["net_tutar"].to_numpy().reshape(-1,1)
print("ML modeli için boyut:",X_tek_ozellik.shape)









