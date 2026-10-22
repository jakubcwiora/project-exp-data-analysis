import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("./metadata.csv")

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update(
  {
    "font.sans-serif": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
  }
)

# Kolumny numeryczne do analizy jednowymiarowej
numeric_cols = [
  "mean_intensity",
  "std_intensity",
  "defect_pixel_count",
  "defect_area_pct",
]

stats_summary = (
  df[numeric_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]]
)
stats_summary["skewness"] = df[numeric_cols].skew()

print("=== TABELA STATYSTYK OPISOWYCH (CAŁY ZBIÓR) ===")
print(stats_summary.round(2))

plt.figure(figsize=(8, 4.5))

ax = sns.countplot(
  data=df,
  x="anomaly_type",
  hue="split",
  order=["good", "broken_large", "broken_small", "contamination"],
  palette={"train": "#4C72B0", "test": "#DD8452"},
)

plt.title("Liczność próbek wg typu anomalii i zbioru (train vs test)", pad=12)
plt.xlabel("Kategoria / Typ anomalii", labelpad=8)
plt.ylabel("Liczba próbek", labelpad=8)
plt.legend(title="Zbiór", frameon=True)

# Dodanie etykiet liczbowych nad słupkami (dobra praktyka raportowa)
for patch in ax.patches:
  height = patch.get_height()
  if height > 0:
    ax.annotate(
      f"{int(height)}",
      (patch.get_x() + patch.get_width() / 2.0, height),
      ha="center",
      va="bottom",
      fontsize=9,
      xytext=(0, 2),
      textcoords="offset points",
    )

plt.tight_layout()
plt.savefig("wykres1_licznosc_klas.png", dpi=300)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Lewy panel: Średnia jasność
sns.histplot(
  data=df, x="mean_intensity", kde=True, ax=axes[0], color="#2b5c8f", bins=20
)
axes[0].set_title("Rozkład średniej jasności pikseli (mean_intensity)")
axes[0].set_xlabel("Średnia jasność [skala 0–255]")
axes[0].set_ylabel("Liczba próbek")

# Prawy panel: Kontrast / dyspersja jasności
sns.histplot(data=df, x="std_intensity", kde=True, ax=axes[1], color="#c44e52", bins=20)
axes[1].set_title("Rozkład odchylenia jasności / kontrastu (std_intensity)")
axes[1].set_xlabel("Odchylenie standardowe jasności")
axes[1].set_ylabel("Liczba próbek")

plt.tight_layout()
plt.savefig("wykres2_jasnosc_kontrast.png", dpi=300)
plt.show()

# Filtrujemy tylko uszkodzone próbki
df_defects = df[df["is_anomaly"] == 1].copy()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Lewy panel: Wykres pudełkowy (Boxplot)
sns.boxplot(
  data=df_defects, x="anomaly_type", y="defect_area_pct", ax=axes[0], palette="Set2"
)
axes[0].set_title("Wykres pudełkowy powierzchni defektu")
axes[0].set_xlabel("Typ defektu")
axes[0].set_ylabel("Powierzchnia defektu [% obrazu]")

# Prawy panel: Krzywe gęstości prawdopodobieństwa (KDE)
sns.kdeplot(
  data=df_defects,
  x="defect_area_pct",
  hue="anomaly_type",
  common_norm=False,
  fill=True,
  alpha=0.3,
  palette="Set2",
  ax=axes[1],
)
axes[1].set_title("Rozkład gęstości (KDE) wielkości defektu")
axes[1].set_xlabel("Powierzchnia defektu [% obrazu]")
axes[1].set_ylabel("Gęstość prawdopodobieństwa")

plt.tight_layout()
plt.savefig("wykres3_wielkosc_defektow.png", dpi=300)
plt.show()
