import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import os

# ── Keras import: works with TF 2.x AND standalone keras 3.x ─────────────────
try:
    import keras                        # standalone keras 3.x  (pip install keras)
    from keras import layers, callbacks
except ImportError:
    from tensorflow import keras        # keras bundled inside older TF (< 2.16)
    from tensorflow.keras import layers, callbacks

# ── Feature names & descriptions ────────────────────────────────────────────
FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

FEATURE_DESCRIPTIONS = {
    "MedInc":      "Median income in block group (in $10k)",
    "HouseAge":    "Median house age in block group (years)",
    "AveRooms":    "Average number of rooms per household",
    "AveBedrms":   "Average number of bedrooms per household",
    "Population":  "Block group population",
    "AveOccup":    "Average number of household members",
    "Latitude":    "Block group latitude",
    "Longitude":   "Block group longitude",
}

FEATURE_RANGES = {
    "MedInc":      (0.5, 15.0, 3.87),
    "HouseAge":    (1.0, 52.0, 28.6),
    "AveRooms":    (1.0, 10.0, 5.43),
    "AveBedrms":   (1.0, 5.0,  1.10),
    "Population":  (3.0, 3000.0, 1425.0),
    "AveOccup":    (1.0, 6.0,  2.82),
    "Latitude":    (32.0, 42.0, 35.63),
    "Longitude":   (-124.0, -114.0, -119.57),
}


# ── Data loading ─────────────────────────────────────────────────────────────
def load_data():
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()
    df.rename(columns={"MedHouseVal": "Price"}, inplace=True)
    return df


def preprocess_data(df, test_size=0.2, random_state=42):
    X = df[FEATURE_NAMES]
    y = df["Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return X_train_sc, X_test_sc, y_train.values, y_test.values, scaler


# ── Model building ────────────────────────────────────────────────────────────
def build_model(input_dim, hidden_layers, neurons, dropout_rate, learning_rate, activation):
    model = keras.Sequential()
    model.add(layers.InputLayer(shape=(input_dim,)))

    for i in range(hidden_layers):
        model.add(layers.Dense(neurons, activation=activation,
                               kernel_initializer="he_normal"))
        model.add(layers.BatchNormalization())
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))

    model.add(layers.Dense(1))   # regression output

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"]
    )
    return model


# ── Training ──────────────────────────────────────────────────────────────────
def train_model(model, X_train, y_train, epochs, batch_size, validation_split):
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=15, restore_best_weights=True
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6
    )

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )
    return history


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, scaler=None):
    y_pred = model.predict(X_test, verbose=0).flatten()
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2, "y_pred": y_pred}


# ── Persistence ───────────────────────────────────────────────────────────────
MODEL_PATH  = "models/ann_model.keras"
SCALER_PATH = "models/scaler.pkl"

def save_artifacts(model, scaler):
    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

def load_artifacts():
    model  = keras.saving.load_model(MODEL_PATH) if hasattr(keras, "saving") else keras.models.load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

def artifacts_exist():
    return os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)
