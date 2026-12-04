import pandas as pd
import numpy as np
"""
#iki farklı tablo oluşturalım.
musteriler= pd.DataFrame({
    "musteri_id": [1,2,3,4,5],
    "ad": ["Ali", "Ayşe", "Mehmet", "Fatma", "Ahmet"],
    "şehir": ["İstanbul", "Ankara", "Adana", "Bursa", "Antalya"],
})

print("Müşteri tablosu: ", musteriler)

siparisler = pd.DataFrame({
    "siparis_id": [1,2,3,4,5],
    "musteri_id": [1,2,1,3,5],
    "kategori": ["telefon", "bilgisayar", "telefon", "bilgisayar", "telefon"],
    "fiyat": [1000, 2000, 1500, 3000, 2500],
    "tarih": ["2026-11-01", "2026-11-02", "2026-11-05", "2026-11-09", "2026-11-11"]
})

#merge sql de join mantığı ile aynı.
#how = inner kesişim dmeek. left soldakinin tamamı. outer birleşim.
birlesik = pd.merge(siparisler, musteriler, on="musteri_id", how="left")
print("1.birleştirilmiş tablo: ",birlesik)

#groupby ile toplulaştırma işlemi.
sehir_ozet= birlesik.groupby("şehir").agg(
    toplam_harcama=("fiyat", "sum"),
    ortalama_sepet= ("fiyat", "mean"),
    siparis_sayisi= ("siparis_id", "count")
).reset_index()       #gruplanan sütunu tekrar normal sütuna çevirir. 
print("Şehir bazlı özet tablo: ", sehir_ozet)

#satırlarda şehirler sütunlarda kategoriler yer alıacak şekilde toplam tutarlar
pivot= birlesik.pivot_table(
    index="şehir",
    columns="kategori",
    values="fiyat",
    aggfunc="sum",
    fill_value=0        #boş olan yerlere 0 yaz
)
print("Pivot tablo: ", pivot)


#string olan tarihi gerçek datetime a çeviriyorız
birlesik["tarih"] = pd.to_datetime(birlesik["tarih"])
birlesik["gun_adı"] = birlesik["tarih"].dt.day_name()
birlesik["haftasonu_mu"]= np.where(birlesik["tarih"].dt.dayofweek >=5, 1, 0)


#fiyata göre segment belirleme
def segment_belirle(fiyat):
    if(fiyat > 4000):
        return "Premium"
    elif(fiyat >= 500):
        return "Standart"
    return "Ekonomik"

birlesik["segment"] = birlesik["fiyat"].apply(segment_belirle)
print("SEgment eklenmiş son tablo: ", birlesik[["ad", "fiyat", "gun_adı", "haftasonu_mu", "segment"]])

"""
ham_veri = {
    "musteri": ["  meryem ünaldı ", "ESRA canpolat", "  meryem ünaldı ", "cansu pulat", "berfin özkan"],
    "sehir": ["Adana", "Karabük", "Adana", "İstanbul", "Ankara"],
    "fiyat": ["1500", "2400", "1500", "850", np.nan], # Dikkat: Sayılar string (metin) olarak gelmiş!
    "abone_mi": ["Evet", "Hayır", "Evet", "Evet", "Hayır"],
    "gereksiz_not": ["test1", "test2", "test1", "test3", "test4"]
}
df = pd.DataFrame(ham_veri)

#tekrar eden verileri temizleme 
print("Tekrarlayan satır sayısı: ",df.duplicated().sum())
df= df.drop_duplicates().reset_index(drop=True) #tekrarlayan satırları siler ve indexleri resetler.

df["musteri"] = df["musteri"].str.strip().str.title() #boşlukları sil ve baş harfleri büyüt
df["ad"] = df["musteri"].str.split().str[0]  #sadece ilk ismi ayır

df= df.drop(columns=["gereksiz_not"]) #gereksiz sütunu sil
df= df.rename(columns={"fiyat": "tutar"}) #sütun ismini değiştir

#veri tipi dönüşümleri
df["tutar"] = df["tutar"].astype(float) #string olan fiyatları float a çevir
df["tutar"] = df["tutar"].fillna(df["tutar"].median()) #nan olanları medyan ile doldur

secili_sehirler= df[df["sehir"].isin(["Adana", "Ankara"])] #seçili şehirleri filtrele   
print("Adana ve Ankara müşterileri: ", secili_sehirler)

print("Abone oranları: ", df["abone_mi"].value_counts(normalize=True)) #normalize ile oranları verir.

df["abone_kod"] = df["abone_mi"].map({"Evet": 1, "Hayır": 0}) #Evet=1, Hayır=0 olarak kodla
df_encoded = pd.get_dummies(df, columns = ["sehir"], dtype = int)

yeni_satir= pd.DataFrame({"musteri": ["Ali Veli"], "sehir": ["İzmir"], "tutar": [1200], "abone_mi": ["Evet"]})
son_tablo= pd.concat([df, yeni_satir], axis=0, ignore_index=True) #yeni satırı ekle ve indexleri resetle

print("Son tablo: ", son_tablo)





