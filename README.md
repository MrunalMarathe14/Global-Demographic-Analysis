# 🌍 Global Demographic Analysis

> An interactive data engineering project that explores global population trends, demographic indicators, and predictive models across 190+ countries from 1950 to 2023.

---

## 📌 Project Overview

This project was built as part of a **Data Engineering Mini Project** at **MIT World Peace University, Pune**. It combines big data technologies, statistical modeling, and interactive dashboards to answer questions like:

- Which countries are growing fastest?
- How do GDP, birth rate, and life expectancy relate to each other?
- What will India's population look like in 2035?

---

## 👥 Team

| Name | Roll No |
|------|---------|
| Mahalakshmi Iyer | PA-50 |
| Urvi Somashetti | PA-51 |
| Mrunal Marathe | PA-52 |
| Ketavya Chitransh | PA-58 |

**Guided by:** Prashant Lahane Sir

---

## 🛠️ Tech Stack

| Layer | Tools |
|-------|-------|
| Data Processing | Python, Pandas, PySpark |
| Database | MongoDB (NoSQL) |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn (Linear & Polynomial Regression) |
| Dashboard | Streamlit |

---

## 📂 Project Structure

```
global-demographic-analysis/
│
├── data/
│   ├── world_population_by_year_1950_2023.csv   # Year-wise population per country
│   └── world-data-2023.csv                       # Country-level demographic indicators
│
├── notebooks/
│   └── demographic_analysis.py                   # Full analysis script
│
├── dashboard/
│   └── app.py                                    # Streamlit interactive dashboard
│
├── assets/
│   └── poster.png                                # Project poster
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Key Analyses & Visualizations

### Population Trends
- Year-wise population growth for any country (1950–2023)
- Comparative growth: India vs China vs USA
- Top 10 most populous countries in 2023
- World population growth over 73 years

### Demographic Correlations
- GDP vs Life Expectancy
- Birth Rate vs Fertility Rate
- Life Expectancy vs Infant Mortality
- Labor Force Participation vs Unemployment Rate
- Urban Population vs Tertiary Education Enrollment

### Predictive Modeling
- **Linear Regression** — baseline trend extrapolation
- **Polynomial Regression (degree=3)** — captures non-linear growth curves
- Forecast population for any country up to 2050

### World Map
- Choropleth map of global population density (2023)
- Scatter geo-map of population density by country

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/your-username/global-demographic-analysis.git
cd global-demographic-analysis
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the datasets
Place these two CSV files inside the `data/` folder:
- `world_population_by_year_1950_2023.csv` — available on [Kaggle](https://www.kaggle.com/)
- `world-data-2023.csv` — available on [Kaggle](https://www.kaggle.com/)

### 4. Run the analysis script
```bash
cd notebooks
python demographic_analysis.py
```

### 5. Launch the Streamlit dashboard
```bash
cd dashboard
streamlit run app.py
```

---

## 🗃️ Datasets

| Dataset | Source | Records | Key Columns |
|---------|--------|---------|-------------|
| `world_population_by_year_1950_2023.csv` | Kaggle | 234 countries | Year (1950–2023), Country |
| `world-data-2023.csv` | Kaggle | 195 countries | GDP, Life Expectancy, Birth Rate, CO2, Fertility Rate, etc. |

> **Note:** Dataset files are not included in this repository due to size. Download them from Kaggle and place them in the `data/` folder.

---

## 📈 Sample Insights

- **India overtook China** as the world's most populous country in 2023 (~1.43B vs ~1.42B).
- **World population** grew from ~2.5B (1950) to over **8B** (2023).
- Strong **negative correlation** between life expectancy and infant mortality — countries with higher life expectancy consistently show near-zero infant mortality rates.
- **Birth rate and fertility rate** show a near-perfect positive linear relationship.
- **South Korea** shows a classic population plateau pattern, predicted by polynomial regression to stabilize around 52M.

---

## 🔮 Model Performance

| Model | Use Case | Behavior |
|-------|----------|----------|
| Linear Regression | Baseline trend | Assumes constant growth rate |
| Polynomial Regression (deg=3) | Country-level prediction | Captures growth plateaus and acceleration |

---

## 📄 License

This project is for academic purposes only. All datasets belong to their respective sources on Kaggle.
