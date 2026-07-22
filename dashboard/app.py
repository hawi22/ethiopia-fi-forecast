import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import numpy as np

# 1. Page Configuration
st.set_page_config(page_title="Ethiopia FI Forecast System", layout="wide")

st.title("🇪🇹 Ethiopia Digital Financial Inclusion Forecast")
st.markdown("Analyzing and Predicting Digital Transformation (2025-2027)")

# 2. Load Data
@st.cache_data
def load_data():
    df = pd.read_csv('data/processed/ethiopia_fi_enriched.csv')
    df['observation_date'] = pd.to_datetime(df['observation_date'], format='mixed')
    return df

df = load_data()

# 3. Sidebar - Scenario Selector
st.sidebar.header("Scenario Settings")
shock_magnitude = st.sidebar.slider("Fayda ID Impact (Percentage Points)", 0, 10, 5)
target_value = st.sidebar.number_input("National Target (%)", value=60)

# 4. Tabs
tab1, tab2, tab3 = st.tabs(["Historical Analysis", "2027 Forecast", "Event Impact"])

with tab1:
    st.subheader("Account Ownership & Events (2011-2024)")
    acc_df = df[df['indicator_code'] == 'ACC_OWNERSHIP'].sort_values('observation_date')
    acc_df['year'] = acc_df['observation_date'].dt.year
    
    fig_hist = px.line(acc_df, x='year', y='value_numeric', markers=True, title="Historical Trend")
    st.plotly_chart(fig_hist, use_container_width=True)
    
    st.markdown("**Key Milestone:** P2P digital transfers surpassed ATM withdrawals for the first time in late 2023.")

with tab2:
    st.subheader("Future Projections (2025-2027)")
    
    # Regression Logic
    hist_acc = acc_df.dropna(subset=['year', 'value_numeric'])
    X_hist = hist_acc[['year']].values
    y_hist = hist_acc['value_numeric'].values
    
    model = LinearRegression().fit(X_hist, y_hist)
    future_years = np.array([[2025], [2026], [2027]])
    base_forecast = model.predict(future_years)
    augmented_forecast = base_forecast + np.array([shock_magnitude * 0.6, shock_magnitude, shock_magnitude])
    
    # Visualization
    fig_fore = go.Figure()
    fig_fore.add_trace(go.Scatter(x=hist_acc['year'], y=hist_acc['value_numeric'], name="Historical"))
    fig_fore.add_trace(go.Scatter(x=[2025, 2026, 2027], y=augmented_forecast, name="Forecast", line=dict(dash='dash', color='green')))
    fig_fore.add_hline(y=target_value, line_dash="dot", line_color="red", annotation_text="Target")
    
    st.plotly_chart(fig_fore, use_container_width=True)
    
    col1, col2 = st.columns(2)
    col1.metric("Projected 2027 Ownership", f"{augmented_forecast[-1]:.1f}%", f"+{augmented_forecast[-1]-49:.1f}% from 2024")
    col2.metric("Gap to Target", f"{target_value - augmented_forecast[-1]:.1f}%")

with tab3:
    st.subheader("Event Association Matrix")
    st.markdown("This matrix shows how different national events affect inclusion indicators.")
    # You can insert your Heatmap here (simplified as a table for the app)
    impact_links = df[df['record_type'] == 'impact_link']
    st.dataframe(impact_links[['pillar', 'related_indicator', 'impact_magnitude', 'impact_direction', 'lag_months']])

st.sidebar.markdown("---")
st.sidebar.info("Developed by Selam Analytics for the FI Consortium.")