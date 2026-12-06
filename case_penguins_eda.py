import pandas as pd
import seaborn as sb
import matplotlib.pyplot as plt

df= sb.load_dataset("penguins").dropna()
print("Temiz veri boyutu", df.shape)
print(df.head())

sb.set_theme(style="ticks")

fig, axes= plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Palmer Penguenleri - Keşifsel Veri Analizi (EDA)", fontsize=15, fontweight="bold")

sb.countplot(data=df, x="species", hue="sex", palette="Set1", ax= axes[0,0])
axes[0,0].set_title("1.Penguen Türü ve Cinsiyet Dağılımı")
axes[0,0].set_xlabel("Tür")
axes[0,0].set_ylabel("Adet")

sb.scatterplot(
    data=df,
    x="flipper_length_mm",
    y= "body_mass_g",
    hue="species",
    style ="sex",
    s=70,
    ax=axes[0,1]
)

axes[0,1].set_title("2.Yüzgeç Uzunluğu ve Vücut Ağırlığı İlişkisi")
axes[0,1].set_xlabel("Yüzgeç Uzunluğu(mm)")
axes[0,1].set_ylabel("Vücut Ağırlığı(g)")


sb.boxplot(data=df, x="species", y="body_mass_g", hue="species", palette="Pastel1", legend=False, ax=axes[1,0])
axes[1,0].set_title("3.Türlere Göre Vücut Ağırlığı Dağılımı")
axes[1,0].set_xlabel("Tür")
axes[1,0].set_ylabel("Vücut Ağırlığı(g)")

korelasyon= df.corr(numeric_only=True)
sb.heatmap(korelasyon, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5, ax= axes[1,1])
axes[1,1].set_title("4.Sayısal Değişkenler Korelasyon Matrisi")

plt.tight_layout()
plt.savefig("penguins_eda_dashboard.png", dpi=300)
plt.show()





