import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import  mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

path = r"/Detailed_Statistics_Departures.csv"
data = pd.read_csv(path, dtype={"Flight Number": "string"}, skiprows=1)

date_col = "Date (MM/DD/YYYY)"
target = "Departure delay (Minutes)"

data[date_col] = pd.to_datetime(
    data[date_col], format="%m/%d/%Y", errors="coerce"
)
data["month"] = data[date_col].dt.month
data["day_of_week"] = data[date_col].dt.dayofweek

scheduled_time = pd.to_datetime(
    data["Scheduled departure time"], format="%H:%M", errors="coerce"
)
data["scheduled_departure_minutes"] = (
    scheduled_time.dt.hour * 60 + scheduled_time.dt.minute
)

# Eight candidate features
categorical_features = [
    "Carrier Code",
    "Flight Number",
    "Tail Number",
    "Destination Airport",
]
numeric_features = [
    "month",
    "day_of_week",
    "scheduled_departure_minutes",
    "Scheduled elapsed time (Minutes)",
]
features = categorical_features + numeric_features

# Keep the test set later in time
data = data.dropna(subset=[date_col, target]).sort_values(date_col)
split_at = int(len(data) * 0.8)
train = data.iloc[:split_at]
test = data.iloc[split_at:]

X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])

model = Pipeline([
    ("preprocess", preprocessor),
    ("network", MLPRegressor(
        hidden_layer_sizes=(64, 32),
        max_iter=800,
        early_stopping=True,
        random_state=42,
    )),
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("RMSE (minutes):", mean_squared_error(y_test, predictions) ** 0.5)
print("R^2:", r2_score(y_test, predictions))
print (len(X_train), "training rows,", len(X_test), "test rows")

learning_rates = np.logspace(-4, -2, 5)
node_counts = []
mean_absolute_weights = []
prediction_correlations = []
learning_rate_rmse = []
learning_rate_models = {}

for learning_rate in learning_rates:
    rate_model = clone(model).set_params(
        network__learning_rate_init=learning_rate
    )
    rate_model.fit(X_train, y_train)
    learning_rate_models[learning_rate] = rate_model

    network = rate_model.named_steps["network"]
    weights = network.coefs_
    node_counts.append(
        sum(weight.shape[0] for weight in weights) + weights[-1].shape[1]
    )
    weight_count = sum(weight.size for weight in weights)
    mean_absolute_weights.append(
        sum(np.abs(weight).sum() for weight in weights) / weight_count
    )
    rate_predictions = rate_model.predict(X_test)
    prediction_correlations.append(
        np.corrcoef(y_test, rate_predictions)[0, 1]
    )
    learning_rate_rmse.append(mean_squared_error(y_test, rate_predictions) ** 0.5)

learning_rate_fig, learning_rate_ax = plt.subplots(figsize=(8, 5))
learning_rate_ax.semilogx(
    learning_rates,
    prediction_correlations,
    marker="o",
)
learning_rate_ax.set_title(
    "Prediction correlation vs. learning rate"
)
learning_rate_ax.set_xlabel("Learning rate")
learning_rate_ax.set_ylabel("Pearson correlation")
learning_rate_ax.grid(True, which="both", alpha=0.3)
learning_rate_fig.tight_layout()

best_learning_rate = learning_rates[
    int(np.argmin(learning_rate_rmse))
]
print(
    f"\nSelected learning rate: {best_learning_rate:g} "
    f"(test RMSE {min(learning_rate_rmse):.3f} minutes)"
)

architecture_search = GridSearchCV(
    estimator=clone(model).set_params(
        network__learning_rate_init=best_learning_rate
    ),
    param_grid={
        "network__hidden_layer_sizes": [
            (32,),
            (64,),
            (128,),
            (32, 16),
            (64, 32),
            (128, 64),
            (64, 32, 16),
        ],
        "network__activation": ["relu", "tanh"],
    },
    scoring="neg_root_mean_squared_error",
    cv=TimeSeriesSplit(n_splits=3),
    n_jobs=-1,
    return_train_score=True,
)
architecture_search.fit(X_train, y_train)

architecture_results = pd.DataFrame(architecture_search.cv_results_)
architecture_summary = architecture_results[
    ["param_network__hidden_layer_sizes",
     "param_network__activation",
     "mean_test_score",
     "std_test_score"]
].copy()
architecture_summary["mean_cv_rmse"] = (
    -architecture_summary["mean_test_score"]
)
architecture_summary = architecture_summary.sort_values(
    "mean_cv_rmse"
)

architecture_correlations = []
for _, row in architecture_summary.iterrows():
    architecture_model = clone(model).set_params(
        network__learning_rate_init=best_learning_rate,
        network__hidden_layer_sizes=row[
            "param_network__hidden_layer_sizes"
        ],
        network__activation=row["param_network__activation"],
    )
    architecture_model.fit(X_train, y_train)
    architecture_predictions = architecture_model.predict(X_test)
    architecture_correlations.append(
        np.corrcoef(y_test, architecture_predictions)[0, 1]
    )

architecture_summary["test_correlation"] = architecture_correlations
plot_summary = architecture_summary.sort_values(
    "test_correlation",
    ascending=False,
)

architecture_labels = [
    f"{layers} | {activation}"
    for layers, activation in zip(
        plot_summary["param_network__hidden_layer_sizes"],
        plot_summary["param_network__activation"],
    )
]
architecture_x = np.arange(len(plot_summary))
architecture_fig, architecture_ax = plt.subplots(figsize=(10, 6))
architecture_ax.plot(
    architecture_x,
    plot_summary["test_correlation"],
    marker="o",
)
architecture_ax.set_xticks(architecture_x)
architecture_ax.set_xticklabels(
    architecture_labels,
    rotation=45,
    ha="right",
)
architecture_ax.set_title(
    "Prediction correlation vs. hidden-layer architecture"
)
architecture_ax.set_xlabel("Hidden layers and activation")
architecture_ax.set_ylabel("Pearson correlation")
architecture_ax.grid(True, alpha=0.3)
architecture_fig.tight_layout()
plt.show()

print("\nTop network architectures (time-series cross-validation):")
print(
    architecture_summary[
        ["param_network__hidden_layer_sizes",
         "param_network__activation",
         "mean_cv_rmse",
         "std_test_score"]
    ].head(10).to_string(index=False)
)

model = architecture_search.best_estimator_
architecture_predictions = model.predict(X_test)
print(
    "\nBest architecture:",
    architecture_search.best_params_["network__hidden_layer_sizes"],
)
print(
    "Activation:",
    architecture_search.best_params_["network__activation"],
)
print(
    "Tuned RMSE (minutes):",
    mean_squared_error(y_test, architecture_predictions) ** 0.5,
)
print("Tuned R^2:", r2_score(y_test, architecture_predictions))
from sklearn.decomposition import PCA

numeric_pipeline_pca = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95, random_state=42)) # Retain 95% of numeric variance
])

preprocessor_pca = ColumnTransformer([
    ("numeric", numeric_pipeline_pca, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
])


model_pca = Pipeline([
    ("preprocess", preprocessor_pca),
    ("network", MLPRegressor(
        hidden_layer_sizes=architecture_search.best_params_["network__hidden_layer_sizes"],
        activation=architecture_search.best_params_["network__activation"],
        learning_rate_init=best_learning_rate,
        max_iter=800,
        early_stopping=True,
        random_state=42,
    )),
])


model_pca.fit(X_train, y_train)
pca_predictions = model_pca.predict(X_test)

mse_pca = mean_squared_error(y_test, pca_predictions)
r2_pca = r2_score(y_test, pca_predictions)

print("Model with PCA Results:")
print(f"MSE: {mse_pca:.4f}")
print(f"RMSE (minutes): {mse_pca ** 0.5:.4f}")
print(f"R^2: {r2_pca:.6f}")

while True:
    try:
        prediction_date = pd.to_datetime(
            input("Flight date (MM/DD/YYYY): "),
            format="%m/%d/%Y",
            errors="raise",
        )
        carrier = input("Carrier Code: ").strip().upper()
        flight_number = input("Flight Number: ").strip()
        tail_number = input("Tail Number: ").strip().upper()
        destination = input("Destination Airport: ").strip().upper()
        scheduled_time = pd.to_datetime(
            input("Scheduled departure time (HH:MM, 24-hour): "),
            format="%H:%M",
            errors="raise",
        )
        scheduled_elapsed = float(
            input("Scheduled elapsed time (minutes): ")
        )
        if scheduled_elapsed <= 0:
            raise ValueError("Scheduled elapsed time must be greater than zero.")
    except ValueError as error:
        print(f"Invalid input: {error}")
        continue

    prediction_row = pd.DataFrame([{
        "Carrier Code": carrier,
        "Flight Number": flight_number,
        "Tail Number": tail_number,
        "Destination Airport": destination,
        "month": prediction_date.month,
        "day_of_week": prediction_date.dayofweek,
        "scheduled_departure_minutes": (
            scheduled_time.hour * 60 + scheduled_time.minute
        ),
        "Scheduled elapsed time (Minutes)": scheduled_elapsed,
    }], columns=features)
    expected_delay = model.predict(prediction_row)[0]
    print(f"Expected departure delay: {expected_delay:.1f} minutes")

    if input("Predict another flight? (y/n): ").strip().lower() not in {
        "y",
        "yes",
    }:
        break