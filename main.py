# House Price Predictor - Streamlit app
# Put this file in the same folder as data.csv, then run:
#     pip install streamlit
#     streamlit run house_price_streamlit.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="House Price Predictor", layout="wide")


# ---------------------------------------------------------------
# 1. Load + clean the data, train the 3 models
#    (@st.cache_resource = do this only once, not on every click)
# ---------------------------------------------------------------
@st.cache_resource
def load_and_train():
    df = pd.read_csv("resources/data.csv")
    df = df[df["price"] > 0]

    q1 = df["price"].quantile(0.25)
    q3 = df["price"].quantile(0.75)
    iqr = q3 - q1
    df = df[(df["price"] >= q1 - 3 * iqr) & (df["price"] <= q3 + 3 * iqr)]

    # df keeps the city names (for charts), model_df is all numbers (for the models)
    model_df = df.drop(columns=["date", "street", "statezip", "country"])
    model_df = pd.get_dummies(model_df, columns=["city"], drop_first=True)

    X = model_df.drop(columns=["price"])
    y = model_df["price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    scores = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        scores.append([name,
                       mean_absolute_error(y_test, pred),
                       np.sqrt(mean_squared_error(y_test, pred)),
                       r2_score(y_test, pred)])
    scores = pd.DataFrame(scores, columns=["Model", "MAE ($)", "RMSE ($)", "R2"])
    return df, X, models, scores


with st.spinner("Training the models, please wait..."):
    df, X, models, scores = load_and_train()

rf = models["Random Forest"]            # main model used for predictions
cities = sorted(df["city"].unique())
median_lot = df["sqft_lot"].median()

# ---------------------------------------------------------------
# 2. Page title + 4 tabs
# ---------------------------------------------------------------
st.title("House Price Predictor")
st.caption("Predict house prices with Random Forest and explore the data")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Predict Price", "Price by Area", "Price by Bedrooms", "Model Accuracy"])

# ---------------------------------------------------------------
# TAB 1: Predict the price of a house
# ---------------------------------------------------------------
with tab1:
    st.subheader("Enter house details")
    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox("City / Area", cities, index=cities.index("Seattle"))
        beds = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6, 7], index=2)
        baths = st.selectbox("Bathrooms", [1, 1.5, 2, 2.5, 3, 3.5, 4, 5], index=2)
        floors = st.selectbox("Floors", [1, 1.5, 2, 2.5, 3], index=0)
    with col2:
        sqft = st.number_input("Living area (sq ft)", min_value=300, max_value=8000,
                               value=1800, step=50)
        year = st.number_input("Year built", min_value=1900, max_value=2026, value=1990)
        condition = st.selectbox("Condition (1 = poor, 5 = excellent)", [1, 2, 3, 4, 5], index=2)
        waterfront = st.selectbox("Waterfront", ["No", "Yes"])

    if st.button("Predict Price", type="primary"):
        # build one row with the same columns the model was trained on
        row = {col: 0 for col in X.columns}
        row["bedrooms"] = beds
        row["bathrooms"] = baths
        row["sqft_living"] = sqft
        row["sqft_lot"] = median_lot
        row["floors"] = floors
        row["waterfront"] = 1 if waterfront == "Yes" else 0
        row["condition"] = condition
        row["sqft_above"] = sqft          # assume no basement
        row["yr_built"] = year
        if "city_" + city in row:         # the first city (alphabetically) has all zeros
            row["city_" + city] = 1

        price = rf.predict(pd.DataFrame([row])[X.columns])[0]
        st.metric("Predicted price", f"${price:,.0f}")

        # what similar houses in the dataset sold for
        similar = df[(df["city"] == city) & (df["bedrooms"] == beds)]["price"]
        if len(similar) >= 3:
            st.info(f"{len(similar)} similar houses ({beds} bedrooms in {city}) in the data: "
                    f"median ${similar.median():,.0f}, "
                    f"range ${similar.min():,.0f} - ${similar.max():,.0f}")
        else:
            st.warning(f"Not enough {beds}-bedroom houses in {city} to compare.")

# ---------------------------------------------------------------
# TAB 2: Average price in each area
# ---------------------------------------------------------------
with tab2:
    area = st.selectbox("Choose an area", cities, index=cities.index("Seattle"), key="area")
    area_data = df[df["city"] == area]
    per_sqft = (area_data["price"] / area_data["sqft_living"]).median()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Houses", len(area_data))
    c2.metric("Average price", f"${area_data['price'].mean():,.0f}")
    c3.metric("Median price", f"${area_data['price'].median():,.0f}")
    c4.metric("Price per sq ft", f"${per_sqft:,.0f}")

    # bar chart: average price of every city with at least 20 houses
    counts = df["city"].value_counts()
    big_cities = counts[counts >= 20].index
    avg = df[df["city"].isin(big_cities)].groupby("city")["price"].mean().sort_values()
    if area not in avg.index:                       # make sure the chosen area is shown
        avg[area] = area_data["price"].mean()
        avg = avg.sort_values()
    colors = ["red" if c == area else "steelblue" for c in avg.index]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(avg.index, avg.values / 1000, color=colors)
    ax.set_xlabel("Average price ($ thousands)")
    ax.set_title("Average house price by area (red = selected area)")
    st.pyplot(fig)

# ---------------------------------------------------------------
# TAB 3: Average price by number of bedrooms
# ---------------------------------------------------------------
with tab3:
    room_city = st.selectbox("Area", ["All areas"] + cities, key="rooms_city")
    data = df if room_city == "All areas" else df[df["city"] == room_city]

    stats = data.groupby("bedrooms")["price"].agg(["count", "mean"])
    stats = stats[(stats["count"] >= 3) & (stats.index >= 1)]   # skip counts with too few houses

    if stats.empty:
        st.warning("Not enough houses in this area to draw a chart.")
    else:
        st.write(f"{room_city}: {len(data)} houses in total")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(stats.index.astype(int).astype(str), stats["mean"] / 1000, color="orange")
        for bar, n in zip(bars, stats["count"]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{n} houses",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xlabel("Number of bedrooms")
        ax.set_ylabel("Average price ($ thousands)")
        ax.set_title(f"Average price by bedrooms - {room_city}")
        st.pyplot(fig)

# ---------------------------------------------------------------
# TAB 4: How accurate are the models?
# ---------------------------------------------------------------
with tab4:
    st.subheader("Model comparison on test houses")
    st.dataframe(scores.style.format({"MAE ($)": "{:,.0f}", "RMSE ($)": "{:,.0f}", "R2": "{:.3f}"}),
                 hide_index=True)

    st.markdown(
        "- **MAE** = average mistake in dollars (lower is better)\n"
        "- **RMSE** = like MAE but punishes big mistakes more (lower is better)\n"
        "- **R2** = how much of the price variation is explained (higher is better)\n\n"
        "The *Predict Price* tab uses the Random Forest model.")