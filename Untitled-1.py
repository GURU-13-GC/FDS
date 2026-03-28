
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = [
	"Math",
	"Physics",
	"Chemistry",
	"English",
	"Age",
	"Cholesterol",
	"BP",
	"HeartDisease",
	"Year",
	"CancerDeaths",
	"Height",
	"Revenue",
]


def build_sample_data(rows: int = 120) -> pd.DataFrame:
	rng = np.random.default_rng(42)
	years = np.tile(np.arange(2012, 2024), int(np.ceil(rows / 12)))[:rows]

	data = pd.DataFrame(
		{
			"Math": rng.integers(35, 100, rows),
			"Physics": rng.integers(30, 98, rows),
			"Chemistry": rng.integers(40, 99, rows),
			"English": rng.integers(45, 100, rows),
			"Age": rng.integers(20, 75, rows),
			"Cholesterol": rng.normal(205, 35, rows).clip(110, 320).round(0),
			"BP": rng.normal(128, 18, rows).clip(90, 190).round(0),
			"Year": years,
			"CancerDeaths": rng.normal(430, 80, rows).clip(150, 720).round(0),
			"Height": rng.normal(168, 9, rows).round(1),
			"Revenue": rng.normal(180000, 42000, rows).clip(35000, None).round(0),
		}
	)

	risk_index = (
		0.02 * (data["Age"] - 20)
		+ 0.015 * (data["Cholesterol"] - 160)
		+ 0.012 * (data["BP"] - 110)
	)
	threshold = np.median(risk_index)
	data["HeartDisease"] = (risk_index > threshold).astype(int)

	return data


def load_data(csv_path: str = "universal_data.csv") -> tuple[pd.DataFrame, bool]:
	try:
		data = pd.read_csv(csv_path)
		has_all_columns = all(col in data.columns for col in REQUIRED_COLUMNS)
		if not has_all_columns:
			return build_sample_data(), False
		return data[REQUIRED_COLUMNS].copy(), True
	except (FileNotFoundError, pd.errors.EmptyDataError):
		return build_sample_data(), False


def main() -> None:
	st.set_page_config(page_title="Unified Analytics Dashboard", layout="wide")

	st.title("Unified Analytics Dashboard")
	st.caption(
		"Student, health, and revenue analysis from one dataset with interactive insights."
	)

	data, loaded_from_csv = load_data()
	data = data.dropna().copy()

	with st.sidebar:
		st.header("Controls")
		min_year = int(data["Year"].min())
		max_year = int(data["Year"].max())
		selected_years = st.slider("Year Range", min_year, max_year, (min_year, max_year))
		filtered = data[(data["Year"] >= selected_years[0]) & (data["Year"] <= selected_years[1])]
		sampled_fraction = st.slider("Sample Fraction", 0.1, 1.0, 0.25, 0.05)

	if loaded_from_csv:
		st.success("Loaded data from universal_data.csv")
	else:
		st.warning("Using generated sample data because universal_data.csv is missing/incomplete")

	st.subheader("KPI Overview")
	avg_revenue = float(filtered["Revenue"].mean())
	avg_return = float(filtered["Revenue"].pct_change().dropna().mean()) if len(filtered) > 1 else 0.0
	revenue_risk = float(filtered["Revenue"].pct_change().dropna().std()) if len(filtered) > 1 else 0.0
	filtered["Average"] = filtered[["Math", "Physics", "Chemistry", "English"]].mean(axis=1)
	pass_rate = float((filtered["Average"] > 50).mean())

	c1, c2, c3, c4 = st.columns(4)
	c1.metric("Rows", f"{len(filtered):,}")
	c2.metric("Avg Revenue", f"{avg_revenue:,.0f}")
	c3.metric("Pass Rate", f"{pass_rate:.1%}")
	c4.metric("Revenue Volatility", f"{revenue_risk:.2%}")

	left, right = st.columns(2)

	with left:
		st.subheader("Subject Correlation")
		corr = filtered[["Math", "Physics", "Chemistry", "English"]].corr()
		st.plotly_chart(
			px.imshow(
				corr,
				text_auto=".2f",
				color_continuous_scale="Blues",
				aspect="auto",
				title="Student Subject Correlation",
			),
			use_container_width=True,
		)

	with right:
		st.subheader("Revenue by Year")
		revenue_by_year = filtered.groupby("Year", as_index=False)["Revenue"].mean()
		st.plotly_chart(
			px.line(
				revenue_by_year,
				x="Year",
				y="Revenue",
				markers=True,
				title="Average Revenue Trend",
			),
			use_container_width=True,
		)

	st.subheader("Model Insights")
	col_a, col_b = st.columns(2)

	with col_a:
		x = filtered[["Age", "Cholesterol", "BP"]]
		y = filtered["HeartDisease"]
		x_train, x_test, y_train, y_test = train_test_split(
			x, y, test_size=0.2, random_state=42
		)
		model = LogisticRegression(max_iter=200)
		model.fit(x_train, y_train)
		prediction = model.predict(x_test)
		accuracy = accuracy_score(y_test, prediction)
		st.metric("Heart Disease Classifier Accuracy", f"{accuracy:.2%}")

	with col_b:
		lr = LinearRegression()
		lr.fit(filtered[["Year"]], filtered["CancerDeaths"])
		projected_deaths = float(lr.predict(np.array([[2025]]))[0])
		st.metric("Predicted Cancer Deaths (2025)", f"{projected_deaths:,.0f}")

	st.subheader("Statistical Checks")
	z_stat, p_val = stats.ttest_1samp(filtered["Height"], 168)
	stat_col1, stat_col2, stat_col3 = st.columns(3)
	stat_col1.metric("Return Mean", f"{avg_return:.2%}")
	stat_col2.metric("Height t-stat", f"{z_stat:.3f}")
	stat_col3.metric("Height p-value", f"{p_val:.4f}")

	st.subheader("Data Sample")
	sample = filtered.sample(frac=sampled_fraction, random_state=42)
	st.dataframe(sample, use_container_width=True)


if __name__ == "__main__":
	main()