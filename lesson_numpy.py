import numpy as np
"""notlar= np.array([75,78,94,88,34,10])
print("Boyut: ",notlar.shape)
print("Veri tipi: ", notlar.dtype)

yeni_notlar = notlar +5
print("Sonra: ", yeni_notlar)


gecenler= notlar[notlar>=50]
print("Geçenler: ", gecenler)

print(f"Ortalam: {np.mean(notlar)}, medyan: {np.median(notlar)}, std. sapma: {np.std(notlar)}:")
"""
import pandas as pd
"""
veri = {
    "siparis_id": [1,2,3,4,5], 
    "kategori": ["telefon", "bilgisayar", "telefon", "bilgisayar", "telefon"],
    "fiyat": [1000, 2000, 1500, 3000, 2500],
    "adet": [1, 2, 1, 3, 2],
    "sehir": ["Adana", "Ankara", "Adana", "Bursa", "Antalya"]
}
df = pd.DataFrame(veri)
print(df)

df.head(3)
df.info()
df.describe()
df.isnull().sum()

print(df.loc[0:2, ["kategori", "fiyat"]])
print(df.iloc[0:2, 1:3])
filtre =df[(df["kategori"]=="telefon") & (df["fiyat"]>1500)]
print(filtre)
"""
satislar = np.array([
    [100, 200, 300],
    [400, 500, 600],
    [5000, np.nan, 105],
    [40, 50, 39]
])

#eğer nansum yerine sum yazsaydı, nan olan değerleri 0 olarak alırdı.
aylik_toplam = np.nansum(satislar, axis=0) #sütunları aşağı doğru toplar.
urun_ortalaması = np.nanmean(satislar, axis=1) #satırları sağa doğru toplar.
print("Aylık Toplam(axis=0): ", aylik_toplam)
print("Ürün Ortalaması(axis=1): ", np.round(urun_ortalaması, 1))

#Eksik Veri Tespiti ve Doldurma (np.isnan & np.where)
eksik_maske = np.isnan(satislar)
print("Eksik veri sayısı: ", np.sum(eksik_maske))
satislar_temiz = np.where(eksik_maske, 0, satislar ) #nan olan yerlere 0 yaz.

#Aykırı Değer Baskılama (np.clip) ve Çarpıklık Giderme (np.log1p)
baskilanmis = np.clip(satislar_temiz,a_min =30, a_max=300) 
print ("Clip sonrası 3.ürün: ", baskilanmis[2])

log_satis= np.log1p(baskilanmis) #log1p ile log(1+x) alırız. log(0) hatası vermemesi için.


# Boyut Yönetimi: reshape(-1, 1)
# Tek boyutlu (4,) diziyi Scikit-Learn'ün istediği (4, 1) 2D matrise çevirme
X_ozellik= urun_ortalaması.reshape(-1,1)
print("Eski boyut: ", urun_ortalaması.shape, "-> Yeni boyut: ", X_ozellik.shape)

#Sıralama ve Benzersiz Değer Sayma (argsort & unique)
kategoriler= np.array(["Elektronik", "Giyim", "Ev", "Elektronik", "Giyim", "Ev"])
benzersiz, adetler= np.unique(kategoriler, return_counts=True)
print("Kategori dağılımı: ",dict(zip(benzersiz, adetler)))

sirali_indexler= np.argsort(urun_ortalaması)
print("Sıralı indexler: ", sirali_indexler)














