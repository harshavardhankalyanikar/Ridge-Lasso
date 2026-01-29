import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Page config
st.set_page_config("Ridge & Lasso Regression", layout="centered")


# Load CSS
def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css("style.css")

# Title
st.markdown(
    """
<div class="card">
<h1>Ridge & Lasso Regression</h1>
<p>Predict <b>Car Price</b> using Regularization Techniques</p>
</div>
""",
    unsafe_allow_html=True,
)


# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("CarPrice.csv")


df = load_data()

# Dataset preview
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown("</div>", unsafe_allow_html=True)

# Select features
features = ["wheelbase", "enginesize", "horsepower", "citympg", "highwaympg"]
X = df[features]
y = df["price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model selection
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Choose Regression Model")

model_type = st.radio("Select Model", ["Ridge Regression", "Lasso Regression"])
alpha = st.slider("Alpha (Regularization Strength)", 0.01, 10.0, 1.0)

if model_type == "Ridge Regression":
    model = Ridge(alpha=alpha)
else:
    model = Lasso(alpha=alpha)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

st.markdown("</div>", unsafe_allow_html=True)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Performance
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")

c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("RMSE", f"{rmse:.2f}")

c3 = st.columns(1)[0]
c3.metric("R² Score", f"{r2:.3f}")

st.markdown("</div>", unsafe_allow_html=True)

# Coefficients
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Coefficients")

coef_df = pd.DataFrame({"Feature": features, "Coefficient": model.coef_})

st.dataframe(coef_df)
st.markdown("</div>", unsafe_allow_html=True)

# Visualization
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Actual vs Predicted Price")

fig, ax = plt.subplots()
ax.scatter(y_test, y_pred, alpha=0.6)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red")
ax.set_xlabel("Actual Price")
ax.set_ylabel("Predicted Price")

st.pyplot(fig)
st.markdown("</div>", unsafe_allow_html=True)

# Prediction section
st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict Car Price")

wheelbase = st.slider(
    "Wheelbase", float(df.wheelbase.min()), float(df.wheelbase.max()), 100.0
)
enginesize = st.slider(
    "Engine Size", float(df.enginesize.min()), float(df.enginesize.max()), 130.0
)
horsepower = st.slider(
    "Horsepower", float(df.horsepower.min()), float(df.horsepower.max()), 100.0
)
citympg = st.slider("City MPG", float(df.citympg.min()), float(df.citympg.max()), 25.0)
highwaympg = st.slider(
    "Highway MPG", float(df.highwaympg.min()), float(df.highwaympg.max()), 30.0
)

input_data = scaler.transform(
    [[wheelbase, enginesize, horsepower, citympg, highwaympg]]
)
pred_price = model.predict(input_data)[0]

st.markdown(
    f'<div class="prediction-box">Predicted Price: ${pred_price:,.2f}</div>',
    unsafe_allow_html=True,
)

st.markdown("</div>", unsafe_allow_html=True)