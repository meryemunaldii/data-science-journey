import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Gerçek veri setini yükle ve ilk bakışı at
df = sns.load_dataset("tips")
print("Veri Boyutu:", df.shape)
print(df.head())

# 2. Genel Görsel Stil Ayarı
sns.set_theme(style="whitegrid")

# 6 grafiği tek bir ekranda (2 satır, 3 sütun) göstermek için tuval (figure) açalım
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Keşifsel Veri Analizi (EDA) - Temel Görselleştirme Paneli", fontsize=15, fontweight="bold")

# GRAFİK 1: Histogram + KDE (Tek değişkenin dağılımı)
sns.histplot(data=df, x="total_bill", kde=True, color="#2b5c8f", ax=axes[0, 0])
axes[0, 0].set_title("1. Toplam Hesap Dağılımı (Sağa Çarpık)")

# GRAFİK 2: Box Plot (Günlere göre dağılım ve Aykırı Değer tespiti)
sns.boxplot(data=df, x="day", y="total_bill", hue="day", palette="Set2", legend=False, ax=axes[0, 1])
axes[0, 1].set_title("2. Günlere Göre Hesap & Aykırı Değerler")

# GRAFİK 3: Scatter Plot (İki sayısal değişken ilişkisi + 3. boyut olarak renk/hue)
sns.scatterplot(data=df, x="total_bill", y="tip", hue="time", style="smoker", ax=axes[0, 2])
axes[0, 2].set_title("3. Hesap vs Bahşiş İlişkisi (Öğün & Sigara)")

# GRAFİK 4: Count Plot (Kategorik frekans / Sınıf dağılımı)
sns.countplot(data=df, x="day", hue="sex", palette="pastel", ax=axes[1, 0])
axes[1, 0].set_title("4. Gün ve Cinsiyete Göre Müşteri Sayısı")

# GRAFİK 5: Violin Plot (Box Plot + Dağılım yoğunluğunun birleşimi)
sns.violinplot(data=df, x="time", y="tip", hue="time", palette="muted", legend=False, ax=axes[1, 1])
axes[1, 1].set_title("5. Öğün Zamanına Göre Bahşiş Yoğunluğu")

# GRAFİK 6: Heatmap (Korelasyon Matrisi)
korelasyon = df.corr(numeric_only=True)
sns.heatmap(korelasyon, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=axes[1, 2])
axes[1, 2].set_title("6. Sayısal Değişkenler Korelasyon Matrisi")

# Yazıların birbirine girmesini önle ve grafiği yüksek çözünürlüklü PNG olarak kaydet
plt.tight_layout()
plt.savefig("eda_dashboard.png", dpi=300) # GitHub repona görsel olarak ekleyebilirsin!
plt.show()

df["bahsis_orani"] = (df["tip"] / df["total_bill"]) * 100
sns.histplot(data=df, x= "bahsis_orani" ,kde=True, color = "#e07a5f" )
plt.figure(figsize=(8,5))
plt.axvline(df["bahsis_orani"].mean(), color="red",linestyle= "--", label= f"Ortalama: %{df['bahsis_orani'].mean(): .1f}")
plt.title("Bahşiş oranı dağılımı")
plt.xlabel("Bahşiş oranı")
plt.legend()
plt.savefig("bahsis_orani_dagilimi.png", dpi=300)
plt.show()



