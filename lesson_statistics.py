import numpy as np
import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt

#veri setini yükelidk
df= sb.load_dataset("tips")
veri= df["total_bill"]

ortalama = veri.mean()
medyan= veri.median()
std_sapma= veri.std()
carpiklik= veri.skew()   #0 a yakınsa normal. 0.5 den büyükse sağa çarpık

print(f"Ortalama: {ortalama:.2f}| Medyan: {medyan:.2f} | Std Sapma: {std_sapma:.2f}")
print(f"Çarpıklık: {carpiklik:.2f} (Sağa çarpık dağılım)")

#iqr ile aykırı değer tespiti
Q1 = np.percentile(veri,25)
Q3 = np.percentile(veri,75)
IQR = Q3  - Q1

alt_sinir = Q1 - 1.5 * IQR
ust_sinir = Q3 + 1.5 * IQR

#veya ile ikisini de aldık
iqr_aykirilar= df[(veri < alt_sinir) | (veri > ust_sinir)]
print(f"[IQR Yöntemi] Alt Sınır: {alt_sinir:.2f}, Üst Sınır: {ust_sinir:.2f}")
print(f"IQR ile yakalanan aykırı değer sayısı: {len(iqr_aykirilar)}")

#z score ile aykırı değer tespiti
df["z_score"] = (veri - ortalama) / std_sapma
z_aykirilar = df[df["z_score"].abs() > 3]
print(f"[Z-Score Yönetimi] |Z| > 3 olan aykırı değer sayısı: {len(z_aykirilar)}")
print(z_aykirilar[["total_bill","tip", "z_score"]])

#aykırı değerleri silmek yerine üst sınırda baskılaylıam(veri kaybını önler)
df["total_bill_baskilanmis"] = np.clip(veri, a_min=alt_sinir, a_max=ust_sinir)

#çarpıklığı azaltmak için log dönüşümü (np.log1p -> log(1 + x) hesaplar
df["total_bill_log"] = np.log1p(veri)
print(f"Log dönüşümü sonrası yeni çarpıklık: {df['total_bill_log'].skew():.2f}")

#görsel karşılaştırma
fix, axes = plt.subplots(1,2, figsize=(12, 5))

sb.histplot(df["total_bill"], kde=True, color='blue', ax=axes[0])
axes[0].set_title(f"Original Dağılım Grafiği {carpiklik:.2f}")

sb.histplot(df["total_bill_log"], kde=True, color='pink', ax=axes[1])
axes[1].set_title(f"Log Dönüşümü Sonrası {df['total_bill_log'].skew():.2f}")

plt.tight_layout()
plt.savefig("statistics_log_transform.png", dpi=300)
plt.show()






















