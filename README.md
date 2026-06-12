# 🏠 ANN House Price Predictor

A full-stack **Artificial Neural Network** app built with TensorFlow + Streamlit  
to predict California housing prices.

---

## 📁 Project Structure

```
ann_boston/
├── app.py                   # Main Streamlit application
├── requirements.txt         # Python dependencies
├── .streamlit/
│   └── config.toml          # Streamlit theme configuration
├── utils/
│   ├── __init__.py
│   ├── model_utils.py       # ANN model, data loading, preprocessing
│   └── plot_utils.py        # Plotly visualizations
└── models/                  # Auto-created after first training
    ├── ann_model.keras
    └── scaler.pkl
```

---

## ⚡ Local Setup & Execution

### 1. Prerequisites
- Python 3.9 – 3.11 (recommended: 3.10)
- pip

### 2. Clone / Copy the project
```bash
cd ann_boston
```

### 3. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

---

## 🚀 Deploy to Streamlit Cloud

1. Push this folder to a **GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → connect your repo
4. Set:
   - **Repository**: your GitHub repo
   - **Branch**: main
   - **Main file path**: `app.py`
5. Click **Deploy** — done! 🎉

> Streamlit Cloud automatically installs `requirements.txt`.  
> The `models/` folder is ephemeral on the cloud — users must retrain each session.

---

## 🧠 App Features

| Tab | Description |
|-----|-------------|
| 📊 Dataset | Explore raw data, stats, distributions, correlations |
| 🏋️ Train & Evaluate | Configure & train the ANN, view live progress |
| 🔮 Predict | Interactive sliders for single prediction + CSV batch upload |
| 📈 Insights | Feature importance, error analysis, config summary |

### Configurable Hyperparameters (sidebar)
- Hidden layers (1–6), neurons per layer, activation function
- Dropout rate, learning rate, batch size
- Max epochs, test/validation split

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| streamlit | 1.35.0 | Web UI |
| tensorflow | 2.16.1 | ANN model |
| scikit-learn | 1.4.2 | Preprocessing, metrics |
| pandas | 2.2.2 | Data handling |
| numpy | 1.26.4 | Numerics |
| plotly | 5.22.0 | Interactive charts |
| matplotlib | 3.8.4 | Supplementary plots |
| seaborn | 0.13.2 | Supplementary plots |
