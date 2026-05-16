# ============================================================
# Global Demographic Analysis – Streamlit Dashboard
# DE Mini Project | MIT-WPU
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# ── Page config ─────────────────────────────────────────────
st.set_page_config(
    page_title="Global Demographic Dashboard",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Global Demographic Analysis Dashboard")
st.markdown("**DE Mini Project | MIT-WPU** — Interactive dashboard to explore global population trends.")

# ── Data loading ─────────────────────────────────────────────
@st.cache_data
def load_data():
    pop = pd.read_csv('../data/world_population_by_year_1950_2023.csv')
    pop.drop_duplicates(inplace=True)
    pop.set_index('country', inplace=True)

    world = pd.read_csv('../data/world-data-2023.csv')

    # Clean numeric columns
    world['GDP'] = pd.to_numeric(
        world['GDP'].str.replace('$', '').str.replace(',', ''), errors='coerce'
    )
    world['Armed Forces size'] = pd.to_numeric(
        world['Armed Forces size'].str.replace(',', ''), errors='coerce'
    )
    world['Population'] = pd.to_numeric(
        world['Population'].str.replace(',', ''), errors='coerce'
    )
    world['Co2-Emissions'] = pd.to_numeric(world['Co2-Emissions'], errors='coerce')

    return pop, world

pop_data, world_data = load_data()
all_countries = pop_data.index.tolist()
years = pop_data.columns.tolist()

# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.header("🔎 Filters")
selected_country = st.sidebar.selectbox("Select a Country", all_countries, index=all_countries.index('India'))
compare_countries = st.sidebar.multiselect(
    "Compare Countries (Population Growth)",
    all_countries,
    default=['India', 'China', 'United States']
)

# ── Tab layout ───────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Population Trends",
    "🗺️ World Map",
    "📊 Country Deep Dive",
    "🔮 Prediction"
])

# ── TAB 1: Population Trends ─────────────────────────────────
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader(f"Population Growth – {selected_country}")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(pop_data.columns, pop_data.loc[selected_country], marker='o', color='steelblue')
        ax.set_title(f'Population Growth: {selected_country}')
        ax.set_xlabel('Year')
        ax.set_ylabel('Population')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Comparative Population Growth")
        if compare_countries:
            fig, ax = plt.subplots(figsize=(8, 4))
            for country in compare_countries:
                ax.plot(pop_data.columns, pop_data.loc[country], marker='o', label=country)
            ax.set_title('Comparative Population Growth (1950–2023)')
            ax.set_xlabel('Year')
            ax.set_ylabel('Population')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

    st.divider()
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Top 10 Most Populous Countries (2023)")
        data_2023 = pop_data['2023'].sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(data_2023.index, data_2023.values, color='skyblue')
        ax.set_xlabel('Population')
        ax.invert_yaxis()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.subheader("Population Distribution – Top 10 (2023)")
        data_2023 = pop_data['2023'].sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.pie(data_2023.values, labels=data_2023.index, autopct='%1.1f%%', startangle=140)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.subheader("World Population Over Time (1950–2023)")
    world_pop = pop_data.sum(axis=0)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(world_pop.index, world_pop.values, marker='o', color='green')
    ax.set_xlabel('Year')
    ax.set_ylabel('Total World Population')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── TAB 2: World Map ─────────────────────────────────────────
with tab2:
    st.subheader("World Population Density in 2023 (Choropleth)")
    pop_2023 = pop_data['2023'].reset_index()
    pop_2023.columns = ['country', 'population']

    fig = px.choropleth(
        pop_2023,
        locations='country',
        locationmode='country names',
        color='population',
        title='World Population in 2023',
        color_continuous_scale='Blues',
        labels={'population': 'Population'}
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Population Density by Country (from world-data-2023)")
    density_data = world_data[['Country', 'Density\n(P/Km2)', 'Latitude', 'Longitude']].dropna()
    density_data.columns = ['Country', 'Density', 'Latitude', 'Longitude']
    density_data['Density'] = pd.to_numeric(density_data['Density'], errors='coerce')

    fig2 = px.scatter_geo(
        density_data,
        locations='Country',
        locationmode='country names',
        size='Density',
        hover_name='Country',
        title='Population Density by Country (2023)',
        color='Density',
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── TAB 3: Country Deep Dive ──────────────────────────────────
with tab3:
    st.subheader(f"Data for {selected_country}")
    country_row = world_data[world_data['Country'] == selected_country]
    if not country_row.empty:
        st.dataframe(country_row.T.rename(columns={country_row.index[0]: selected_country}), use_container_width=True)
    else:
        st.info(f"No data in world-data-2023.csv for {selected_country}.")

    st.divider()
    col5, col6 = st.columns(2)

    with col5:
        st.subheader("GDP vs Life Expectancy (2023)")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=world_data, x='GDP', y='Life expectancy', ax=ax)
        ax.set_title('GDP vs Life Expectancy')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col6:
        st.subheader("Birth Rate vs Fertility Rate (2023)")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=world_data, x='Birth Rate', y='Fertility Rate', ax=ax)
        ax.set_title('Birth Rate vs Fertility Rate')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    col7, col8 = st.columns(2)

    with col7:
        st.subheader("Life Expectancy vs Infant Mortality")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=world_data, x='Life expectancy', y='Infant mortality', ax=ax)
        ax.set_title('Life Expectancy vs Infant Mortality')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col8:
        st.subheader("Top 10 CO2 Emitting Countries")
        top_co2 = world_data.dropna(subset=['Co2-Emissions']).nlargest(10, 'Co2-Emissions')
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(data=top_co2, x='Country', y='Co2-Emissions', ax=ax, color='coral')
        ax.set_title('Top 10 Countries by CO2 Emissions')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.subheader("Life Expectancy Distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.histplot(data=world_data, x='Life expectancy', bins=30, ax=ax)
    ax.set_title('Life Expectancy Distribution (2023)')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── TAB 4: Prediction ────────────────────────────────────────
with tab4:
    st.subheader("🔮 Population Prediction (Polynomial Regression)")
    pred_country = st.selectbox("Select Country to Predict", all_countries, index=all_countries.index(selected_country))
    forecast_year = st.slider("Forecast up to year", min_value=2024, max_value=2050, value=2035)

    country_data = pop_data.loc[pred_country]
    years_arr = np.array([int(y) for y in country_data.index]).reshape(-1, 1)
    pops = country_data.values.astype(float)

    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(years_arr)
    model = LinearRegression()
    model.fit(X_poly, pops)

    future_years = np.arange(2024, forecast_year + 1).reshape(-1, 1)
    future_poly = poly.transform(future_years)
    future_preds = model.predict(future_poly)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(years_arr, pops, marker='o', color='steelblue', label='Historical Population')
    ax.plot(future_years, future_preds, marker='o', color='red', linestyle='--', label='Predicted Population')
    ax.set_title(f'Population Prediction for {pred_country}')
    ax.set_xlabel('Year')
    ax.set_ylabel('Population')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    pred_df = pd.DataFrame({'Year': future_years.flatten(), 'Predicted Population': future_preds.astype(int)})
    st.dataframe(pred_df, use_container_width=True)

    st.caption("Model: Polynomial Regression (degree=3) | Linear Regression also used for baseline trend analysis.")
