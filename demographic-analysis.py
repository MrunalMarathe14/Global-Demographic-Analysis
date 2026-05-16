# ============================================================
# DATA ENGINEERING MINI PROJECT
# Topic: Demographic Data Analysis
#
# Project by:
# Mahalakshmi Iyer   [PA-50]
# Urvi Somashetti    [PA-51]
# Mrunal Marathe     [PA-52]
# Ketavya Chitransh  [PA-58]
#
# Guided by: Prashant Lahane Sir
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# ============================================================
# DATA LOADING & CLEANING
# ============================================================

# Load the datasets
file_path = '../data/world_population_by_year_1950_2023.csv'
data = pd.read_csv(file_path)
data2 = pd.read_csv('../data/world-data-2023.csv')

# Clean dataset 1
data.drop_duplicates(inplace=True)
data.set_index('country', inplace=True)
print("Dataset 1 dtypes:")
print(data.dtypes)

# ============================================================
# VISUALIZATION 1: Population Growth Over Time for a Country
# ============================================================

def plot_population_growth(country_name):
    plt.figure(figsize=(12, 6))
    plt.plot(data.columns, data.loc[country_name], marker='o')
    plt.title(f'Population Growth Over Time for {country_name}', fontsize=14)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Population', fontsize=12)
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

plot_population_growth('India')

# ============================================================
# VISUALIZATION 2: Comparative Population Growth
# ============================================================

def compare_population_growth(countries):
    plt.figure(figsize=(12, 6))
    for country in countries:
        plt.plot(data.columns, data.loc[country], marker='o', label=country)
    plt.title('Comparative Population Growth', fontsize=14)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Population', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

compare_population_growth(['India', 'China', 'United States'])

# ============================================================
# VISUALIZATION 3: Top 10 Most Populous Countries in 2023
# ============================================================

def plot_top_10_populous_2023():
    data_2023 = data['2023'].sort_values(ascending=False).head(10)
    plt.figure(figsize=(12, 6))
    plt.barh(data_2023.index, data_2023.values, color='skyblue')
    plt.title('Top 10 Most Populous Countries in 2023', fontsize=14)
    plt.xlabel('Population', fontsize=12)
    plt.gca().invert_yaxis()  # Invert y-axis to have the largest on top
    plt.tight_layout()
    plt.show()

plot_top_10_populous_2023()

# ============================================================
# VISUALIZATION 4: Population Distribution (Pie Chart)
# ============================================================

def plot_population_distribution_2023():
    data_2023 = data['2023'].sort_values(ascending=False).head(10)
    plt.figure(figsize=(10, 8))
    plt.pie(
        data_2023.values,
        labels=data_2023.index,
        autopct='%1.1f%%',
        startangle=140
    )
    plt.title('Population Distribution (Top 10 Countries) in 2023', fontsize=14)
    plt.tight_layout()
    plt.show()

plot_population_distribution_2023()

# ============================================================
# VISUALIZATION 5: World Population Over Time (1950–2023)
# ============================================================

def plot_world_population_over_time():
    # Reset index for this analysis
    data_reset = pd.read_csv(file_path)
    data_reset.drop_duplicates(inplace=True)
    data_reset.reset_index(inplace=True)

    # Sum across all countries per year
    numeric_cols = [col for col in data_reset.columns if col.isdigit() if col.isdigit() or col[:-1].isdigit()]
    year_cols = [col for col in data_reset.columns if str(col).isdigit()]
    world_population = data_reset[year_cols].sum(axis=0)

    plt.figure(figsize=(12, 6))
    plt.plot(world_population.index, world_population.values, marker='o', color='green')
    plt.title('World Population Over Time (1950-2023)', fontsize=14)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Population', fontsize=12)
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

plot_world_population_over_time()

# ============================================================
# VISUALIZATION 6: World Population Density Map (Choropleth)
# ============================================================

def plot_world_population_density():
    data_map = pd.read_csv(file_path)
    data_map.drop_duplicates(inplace=True)
    data_map.set_index('country', inplace=True)
    data_map.columns = data_map.columns.astype(int)

    pop_2023 = data_map[2023].reset_index()
    pop_2023.columns = ['country', 'population']

    fig = px.choropleth(
        pop_2023,
        locations='country',
        locationmode='country names',
        color='population',
        title='World Population Density in 2023',
        color_continuous_scale='Blues'
    )
    fig.show()

plot_world_population_density()

# ============================================================
# VISUALIZATION 7: Population Prediction (Polynomial Regression)
# ============================================================

def predict_population(country_name):
    country_data = data.loc[country_name]
    years = np.array([int(y) for y in country_data.index]).reshape(-1, 1)
    populations = country_data.values

    # Polynomial regression (degree=3)
    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(years)
    model = LinearRegression()
    model.fit(X_poly, populations)

    # Predict future years
    future_years = np.arange(2024, 2031).reshape(-1, 1)
    future_poly = poly.transform(future_years)
    future_preds = model.predict(future_poly)

    plt.figure(figsize=(12, 6))
    plt.plot(years, populations, marker='o', color='blue', label='Historical Population')
    plt.plot(future_years, future_preds, marker='o', color='red', linestyle='--', label='Predicted Population')
    plt.title(f'Population Prediction for {country_name}', fontsize=14)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Population', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

predict_population('South Korea')

# ============================================================
# DATASET 2 ANALYSIS: world-data-2023.csv
# ============================================================

world_data_2023 = pd.read_csv('../data/world-data-2023.csv')
print(world_data_2023.head())
print(world_data_2023.dtypes)

# Clean GDP and numeric columns
world_data_2023['GDP'] = pd.to_numeric(
    world_data_2023['GDP'].str.replace('$', '').str.replace(',', ''),
    errors='coerce'
)
world_data_2023['Armed Forces size'] = pd.to_numeric(
    world_data_2023['Armed Forces size'].str.replace(',', ''),
    errors='coerce'
)
world_data_2023['Population'] = pd.to_numeric(
    world_data_2023['Population'].str.replace(',', ''),
    errors='coerce'
)

# ============================================================
# VISUALIZATION 8: Life Expectancy Distribution
# ============================================================

plt.figure(figsize=(10, 6))
sns.histplot(data=world_data_2023, x='Life expectancy', bins=30)
plt.title('Life Expectancy Distribution', fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 9: Top 10 Countries by CO2 Emissions
# ============================================================

world_data_2023['Co2-Emissions'] = pd.to_numeric(
    world_data_2023['Co2-Emissions'],
    errors='coerce'
)
world_data_2023 = world_data_2023.dropna(subset=['Co2-Emissions'])
top_emissions = world_data_2023.nlargest(10, 'Co2-Emissions')

plt.figure(figsize=(12, 6))
sns.barplot(data=top_emissions, x='Country', y='Co2-Emissions')
plt.title('Top 10 Countries by CO2 Emissions', fontsize=14)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 10: Pairplot – GDP, Population, Life Expectancy, Birth Rate
# ============================================================

sns.pairplot(world_data_2023[['GDP', 'Population', 'Life expectancy', 'Birth Rate']])
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 11: Birth Rate vs Life Expectancy (Scatter)
# ============================================================

plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=world_data_2023,
    x='Birth Rate',
    y='Life expectancy',
    hue='Country',
    s=100,
    alpha=0.7
)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
plt.title('Birth Rate vs Life Expectancy', fontsize=14)
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 12: Labor Force Participation vs Unemployment Rate
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].scatter(
    world_data_2023['Population: Labor force participation (%)'],
    world_data_2023['Unemployment rate'],
    color='teal'
)
axes[0].set_title('Labor Force Participation vs Unemployment Rate')
axes[0].set_xlabel('Labor Force Participation (%)')
axes[0].set_ylabel('Unemployment Rate (%)')

axes[1].scatter(
    world_data_2023['Gross tertiary education enrollment (%)'],
    world_data_2023['Urban_population'],
    color='purple'
)
axes[1].set_title('Tertiary Education Enrollment vs Urban Population')
axes[1].set_xlabel('Gross Tertiary Education Enrollment (%)')
axes[1].set_ylabel('Urban Population (%)')

plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 13: GDP vs Life Expectancy
# ============================================================

plt.figure(figsize=(10, 6))
sns.scatterplot(data=world_data_2023, x='GDP', y='Life expectancy')
plt.title('GDP vs Life Expectancy (2023)')
plt.xlabel('GDP')
plt.ylabel('Life Expectancy')
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 14: Birth Rate vs Fertility Rate
# ============================================================

plt.figure(figsize=(10, 6))
sns.scatterplot(data=world_data_2023, x='Birth Rate', y='Fertility Rate')
plt.title('Birth Rate vs Fertility Rate (2023)')
plt.xlabel('Birth Rate')
plt.ylabel('Fertility Rate')
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 15: Life Expectancy vs Infant Mortality (Top 10 GDP)
# ============================================================

top_10_gdp = world_data_2023.nlargest(10, 'GDP')

plt.figure(figsize=(10, 6))
sns.scatterplot(data=top_10_gdp, x='Life expectancy', y='Infant mortality')
plt.title('Life Expectancy vs Infant Mortality (Top 10 GDP Countries, 2023)')
plt.xlabel('Life Expectancy')
plt.ylabel('Infant Mortality')
for i, row in top_10_gdp.iterrows():
    plt.annotate(row['Country'], (row['Life expectancy'], row['Infant mortality']))
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 16: GDP vs Unemployment Rate (Top 10 GDP)
# ============================================================

plt.figure(figsize=(10, 6))
sns.scatterplot(data=top_10_gdp, x='GDP', y='Unemployment rate')
plt.title('GDP vs Unemployment Rate (Top 10 GDP Countries, 2023)')
plt.xlabel('GDP')
plt.ylabel('Unemployment Rate')
for i, row in top_10_gdp.iterrows():
    plt.annotate(row['Country'], (row['GDP'], row['Unemployment rate']))
plt.tight_layout()
plt.show()

# ============================================================
# VISUALIZATION 17: Population vs Armed Forces Size (Top 10 GDP)
# ============================================================

plt.figure(figsize=(10, 6))
sns.scatterplot(data=top_10_gdp, x='Population', y='Armed Forces size')
plt.title('Population vs Armed Forces Size (Top 10 GDP Countries, 2023)')
plt.xlabel('Population')
plt.ylabel('Armed Forces Size')
for i, row in top_10_gdp.iterrows():
    plt.annotate(row['Country'], (row['Population'], row['Armed Forces size']))
plt.tight_layout()
plt.show()