import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

df = pd.read_csv("housing.csv")

print("Размер таблицы (строки, столбцы):", df.shape)
print("\nПервые строки:")
print(df.head())
print("\nТипы данных:")
print(df.info())
print("\nОсновная статистика:")
print(df.describe())
print("\nКатегории ocean_proximity:")
print(df["ocean_proximity"].value_counts())

print("\nПропуски по столбцам:")
print(df.isna().sum())
print("Дубликатов:", df.duplicated().sum())

df["total_bedrooms"] = df["total_bedrooms"].fillna(df["total_bedrooms"].median())

before = len(df)
df = df[df["median_house_value"] < 500001]
print(f"Удалено строк с обрезанной ценой: {before - len(df)}")
print("Осталось строк:", len(df))

# График 1: гистограмма цен
plt.figure(figsize=(7, 5))
plt.hist(df["median_house_value"], bins=40, edgecolor="black")
plt.title("Распределение медианной цены жилья")
plt.xlabel("Цена, $")
plt.ylabel("Количество районов")
plt.savefig("hist_price.png")
plt.show()

# График 2: доход и цена
plt.figure(figsize=(7, 5))
plt.scatter(df["median_income"], df["median_house_value"], alpha=0.15, s=8)
plt.title("Связь дохода и цены жилья")
plt.xlabel("Медианный доход (десятки тысяч $)")
plt.ylabel("Цена, $")
plt.savefig("scatter_income_price.png")
plt.show()

# График 3: цена по близости к океану
order = ["INLAND", "<1H OCEAN", "NEAR BAY", "NEAR OCEAN"]
groups = [df[df["ocean_proximity"] == c]["median_house_value"] for c in order]
plt.figure(figsize=(8, 5))
plt.boxplot(groups, tick_labels=order)
plt.title("Цена жилья по близости к океану")
plt.ylabel("Цена, $")
plt.savefig("boxplot_ocean.png")
plt.show()

# График 4: карта (широта и долгота), цвет = цена
plt.figure(figsize=(7, 6))
sc = plt.scatter(df["longitude"], df["latitude"],
                 c=df["median_house_value"], cmap="viridis", s=5, alpha=0.6)
plt.colorbar(sc, label="Цена, $")
plt.title("Цены жилья на карте Калифорнии")
plt.xlabel("Долгота")
plt.ylabel("Широта")
plt.savefig("map_price.png")
plt.show()

ALPHA = 0.05

# Гипотеза 1: доход и цена жилья коррелируют
# H0: корреляции нет (r = 0), H1: корреляция есть
print("\n=== Гипотеза 1: корреляция дохода и цены ===")
print("Коэффициент корреляции (pandas):",
      round(df["median_income"].corr(df["median_house_value"]), 3))
r, p = stats.pearsonr(df["median_income"], df["median_house_value"])
print(f"Пирсон: r = {r:.3f}, p-value = {p:.3g}")
if p < ALPHA:
    print("Вывод: H0 отвергаем, корреляция статистически значима.")
else:
    print("Вывод: оснований отвергнуть H0 нет.")

# Гипотеза 2: цена у океана отличается от цены вдали от него
# H0: средние цены равны, H1: средние цены различаются
print("\n=== Гипотеза 2: цена INLAND и NEAR OCEAN ===")
inland = df[df["ocean_proximity"] == "INLAND"]["median_house_value"]
ocean = df[df["ocean_proximity"] == "NEAR OCEAN"]["median_house_value"]
print(f"Средняя цена INLAND: {inland.mean():.0f}")
print(f"Средняя цена NEAR OCEAN: {ocean.mean():.0f}")
t, p2 = stats.ttest_ind(inland, ocean, equal_var=False)
print(f"t-тест Уэлча: t = {t:.2f}, p-value = {p2:.3g}")
if p2 < ALPHA:
    print("Вывод: H0 отвергаем, средние цены статистически различаются.")
else:
    print("Вывод: оснований отвергнуть H0 нет.")