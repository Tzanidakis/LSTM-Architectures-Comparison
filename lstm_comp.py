import os, time, warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
from tensorflow import keras
from tensorflow.keras import layers, Model, Input, backend as K
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Configure GPU / CUDA
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"  CUDA enabled — using {len(gpus)} GPU(s): {[g.name for g in gpus]}")
else:
    print("  No GPU found — running on CPU")

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Settings
DATA_PATH    = "powerconsumptiondata.csv"
SEQ_LEN      = 144    # 144 steps × 10 min = 24 hours
EPOCHS       = 1
BATCH        = 64
UNITS        = 64
LR           = 1e-3
PATIENCE     = 10
DROPOUT      = 0.20
CONV_FILTERS = 64
CONV_KERNEL  = 5
OUTDIR       = "results"

os.makedirs(OUTDIR, exist_ok=True)

if not os.path.exists(DATA_PATH):
    DATA_PATH = "/mnt/user-data/uploads/powerconsumptiondata.csv"

INPUT_COLS = [
    "Temperature", "Humidity", "WindSpeed",
    "GeneralDiffuseFlows", "DiffuseFlows",
    "PowerConsumption_Zone1", "PowerConsumption_Zone2", "PowerConsumption_Zone3",
]
TARGET_COLS = [
    "PowerConsumption_Zone1",
    "PowerConsumption_Zone2",
    "PowerConsumption_Zone3",
]

# Data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").reset_index(drop=True)

    for col, period in [("hour", 24), ("dayofweek", 7), ("month", 12)]:
        val = getattr(df["Datetime"].dt, col)
        df[f"{col}_sin"] = np.sin(2 * np.pi * val / period)
        df[f"{col}_cos"] = np.cos(2 * np.pi * val / period)

    all_cols = INPUT_COLS + [
        "hour_sin", "hour_cos",
        "dayofweek_sin", "dayofweek_cos",
        "month_sin", "month_cos",
    ]

    data = df[all_cols].values.astype(np.float32)

    n     = len(data)
    n_tr  = int(n * 0.90)   

    scaler = MinMaxScaler()
    train  = scaler.fit_transform(data[:n_tr])
    test   = scaler.transform(data[n_tr:])

    tgt_idx    = [all_cols.index(c) for c in TARGET_COLS]
    tgt_scaler = MinMaxScaler()
    tgt_scaler.fit(data[:n_tr][:, tgt_idx])

    return train, test, tgt_scaler, tgt_idx, len(all_cols)


def make_windows(data, tgt_idx, SEQ_LEN):
    X, y = [], []
    N = len(data)
    max_i = N - 2*SEQ_LEN  
    for i in range(max_i):
        X.append(data[i : i + SEQ_LEN])
        y.append(data[i + SEQ_LEN : i + 2*SEQ_LEN][:, tgt_idx])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


print("Loading data ...")
train_s, test_s, tgt_scaler, tgt_idx, N_FEAT = load_data()
N_OUT = len(TARGET_COLS)

X_train, y_train = make_windows(train_s, tgt_idx, SEQ_LEN)
X_test, y_test   = make_windows(test_s, tgt_idx, SEQ_LEN)

print(f"  Train {X_train.shape}  Test {X_test.shape}")

# Attention layer 
class BahdanauAttention(layers.Layer):
    def __init__(self, units, **kw):
        super().__init__(**kw)
        self.units = units
        self.Wq = layers.Dense(units, use_bias=False)
        self.Wk = layers.Dense(units, use_bias=False)
        self.V  = layers.Dense(1,     use_bias=False)

    def call(self, H):
        scores = self.V(tf.nn.tanh(
            tf.expand_dims(self.Wq(H), 2) +
            tf.expand_dims(self.Wk(H), 1)
        ))
        alpha = tf.nn.softmax(tf.squeeze(scores, -1), axis=-1)
        return tf.matmul(alpha, H)

    def get_config(self):
        return {**super().get_config(), "units": self.units}



# Model definitions, many to many
# Input:  (batch, SEQ_LEN, N_FEAT)
# Output: (batch, SEQ_LEN, N_OUT) 
def out_head(x):
    return layers.TimeDistributed(
        layers.Dense(N_OUT, name="linear_projection"), name="output"
    )(x)


def build_lstm():
    inp = Input((SEQ_LEN, N_FEAT), name="sequence_input")
    x   = layers.LSTM(
              UNITS,
              return_sequences=True,
              dropout=DROPOUT,
              name="long_short_term_memory"
          )(inp)
    return Model(inp, out_head(x), name="1_LSTM")


def build_bilstm():
    inp = Input((SEQ_LEN, N_FEAT), name="sequence_input")
    x   = layers.Bidirectional(
              layers.LSTM(UNITS, return_sequences=True, dropout=DROPOUT),
              merge_mode="concat",
              name="bidirectional_lstm"
          )(inp)
    x   = layers.Dropout(DROPOUT, name="regularisation_dropout")(x)
    return Model(inp, out_head(x), name="2_BiLSTM")


def build_gru():
    inp = Input((SEQ_LEN, N_FEAT), name="sequence_input")
    x   = layers.GRU(
              UNITS,
              return_sequences=True,
              dropout=DROPOUT,
              name="gated_recurrent_unit"
          )(inp)
    return Model(inp, out_head(x), name="3_GRU")


def build_convlstm():
    inp = Input((SEQ_LEN, N_FEAT), name="sequence_input")
    x   = layers.Conv1D(
              CONV_FILTERS, CONV_KERNEL,
              padding="causal",
              activation="relu",
              name="causal_convolution_1"
          )(inp)
    x   = layers.Conv1D(
              CONV_FILTERS, CONV_KERNEL,
              padding="causal",
              activation="relu",
              name="causal_convolution_2"
          )(x)
    x   = layers.BatchNormalization(name="batch_normalisation")(x)
    x   = layers.Dropout(DROPOUT, name="regularisation_dropout")(x)
    x   = layers.LSTM(
              UNITS,
              return_sequences=True,
              name="long_short_term_memory"
          )(x)
    x   = layers.Dropout(DROPOUT, name="recurrent_dropout")(x)
    return Model(inp, out_head(x), name="4_ConvLSTM")


def build_lstm_attention():
    inp     = Input((SEQ_LEN, N_FEAT), name="sequence_input")
    hidden  = layers.LSTM(
                  UNITS,
                  return_sequences=True,
                  dropout=DROPOUT,
                  name="long_short_term_memory"
              )(inp)
    context = BahdanauAttention(UNITS, name="additive_attention")(hidden)
    x       = layers.Concatenate(name="hidden_context_concat")([hidden, context])
    x       = layers.TimeDistributed(
                  layers.Dense(UNITS, activation="relu", name="relu_dense"),
                  name="time_distributed_dense"
              )(x)
    x       = layers.Dropout(DROPOUT, name="regularisation_dropout")(x)
    return Model(inp, out_head(x), name="5_LSTM_Attention")


MODELS = [
    build_lstm,
    build_bilstm,
    build_gru,
    build_convlstm,
    build_lstm_attention,
]

# Training and evaluation
def get_callbacks():
    return [
        EarlyStopping(
            monitor="val_mean_squared_error",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_mean_squared_error",
            factor=0.5,
            patience=PATIENCE // 3,
            min_lr=1e-6,
            verbose=0,
        ),
    ]


def score(y_true_s, y_pred_s):
    def inv(arr):
        N, T, C = arr.shape
        return tgt_scaler.inverse_transform(arr.reshape(-1, C)).reshape(N, T, C)

    yt = inv(y_true_s).reshape(-1, N_OUT)
    yp = inv(y_pred_s).reshape(-1, N_OUT)

    mse = mean_squared_error(yt, yp)

    # Overall metrics across all 3 zones combined
    metrics = {
        "Mean Squared Error":           round(mse, 4),
        "Root Mean Squared Error (W)":  round(np.sqrt(mse), 4),
        "Mean Absolute Error (W)":      round(mean_absolute_error(yt, yp), 4),
        "R-Squared Score":              round(r2_score(yt, yp), 4),
        "Mean Abs Percentage Error (%)":round(float(np.mean(np.abs((yt - yp) / (np.abs(yt) + 1e-8))) * 100), 4),
    }

    # Per-zone breakdown
    for i, zone in enumerate(["Zone 1", "Zone 2", "Zone 3"]):
        z_mse = mean_squared_error(yt[:, i], yp[:, i])
        metrics[f"{zone} — Mean Squared Error"]            = round(z_mse, 4)
        metrics[f"{zone} — Root Mean Squared Error (W)"]   = round(np.sqrt(z_mse), 4)
        metrics[f"{zone} — Mean Absolute Error (W)"]       = round(mean_absolute_error(yt[:, i], yp[:, i]), 4)
        metrics[f"{zone} — R-Squared Score"]               = round(r2_score(yt[:, i], yp[:, i]), 4)
        metrics[f"{zone} — Mean Abs Percentage Error (%)"] = round(
            float(np.mean(np.abs((yt[:, i] - yp[:, i]) / (np.abs(yt[:, i]) + 1e-8))) * 100), 4
        )

    return metrics


results     = []
histories   = {}
predictions = {}

print("\nTraining ...\n")

for build in MODELS:
    K.clear_session()
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    model = build()
    name  = model.name
    print(f"  {name}  ({model.count_params():,} params)")

    model.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss="mean_squared_error",
        metrics=["mean_squared_error", "mean_absolute_error"],
    )

    t0 = time.time()
    hist = model.fit(
        X_train, y_train,
        validation_split=0.10,   
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=get_callbacks(),
        verbose=0,
        shuffle=False,
    )
    elapsed = time.time() - t0

    y_pred = model.predict(X_test, batch_size=BATCH, verbose=0)
    m      = score(y_test, y_pred)

    print(f"    epochs={len(hist.history['loss'])}  "
          f"RMSE={m['Root Mean Squared Error (W)']:,.0f} W  "
          f"MAE={m['Mean Absolute Error (W)']:,.0f} W  "
          f"R²={m['R-Squared Score']:.4f}  "
          f"MAPE={m['Mean Abs Percentage Error (%)']:.1f}%  ({elapsed:.0f}s)\n")

    results.append({
        "Model":            name,
        "Parameters":       model.count_params(),
        "Epochs Trained":   len(hist.history["mean_squared_error"]),
        "Training Time (s)":round(elapsed, 1),
        **m
    })
    histories[name]   = hist.history
    predictions[name] = y_pred


# Results table
df = pd.DataFrame(results).sort_values("Root Mean Squared Error (W)").reset_index(drop=True)
df.insert(0, "Rank", range(1, len(df) + 1))

print("\n" + "=" * 72)
print("  RESULTS  (sorted by Root Mean Squared Error)")
print("=" * 72)
print(df[["Rank", "Model", "Parameters", "Epochs Trained", "Training Time (s)",
          "Root Mean Squared Error (W)", "Mean Absolute Error (W)",
          "R-Squared Score", "Mean Abs Percentage Error (%)"]].to_string(index=False))
print("=" * 72)
print(f"\n  Best: {df.iloc[0]['Model']}  "
      f"RMSE={df.iloc[0]['Root Mean Squared Error (W)']:,.0f} W  "
      f"R²={df.iloc[0]['R-Squared Score']:.4f}\n")

# CSV 1: summary one row per model, overall metrics only 
summary_cols = [
    "Rank", "Model", "Parameters", "Epochs Trained", "Training Time (s)",
    "Mean Squared Error", "Root Mean Squared Error (W)",
    "Mean Absolute Error (W)", "R-Squared Score", "Mean Abs Percentage Error (%)",
]
df[summary_cols].to_csv(os.path.join(OUTDIR, "results_summary.csv"), index=False)

# CSV 2: detailed overall + per-zone metrics in one wide table 
df.to_csv(os.path.join(OUTDIR, "results_detailed.csv"), index=False)

# CSV 3: per-zone long format, easier for charts in Excel / Sheets 
long_rows = []
for _, row in df.iterrows():
    for zone in ["Zone 1", "Zone 2", "Zone 3"]:
        long_rows.append({
            "Model":                          row["Model"],
            "Zone":                           zone,
            "Mean Squared Error":             row[f"{zone} — Mean Squared Error"],
            "Root Mean Squared Error (W)":    row[f"{zone} — Root Mean Squared Error (W)"],
            "Mean Absolute Error (W)":        row[f"{zone} — Mean Absolute Error (W)"],
            "R-Squared Score":                row[f"{zone} — R-Squared Score"],
            "Mean Abs Percentage Error (%)":  row[f"{zone} — Mean Abs Percentage Error (%)"],
        })
pd.DataFrame(long_rows).to_csv(os.path.join(OUTDIR, "results_per_zone.csv"), index=False)

#Plots
DARK  = "#0f1117"
SURF  = "#1a1d2e"
CARD  = "#222537"
GRID  = "#2e3150"
WHITE = "#e2e8f0"
MUTED = "#8892a4"

COLORS = ["#7c6af7", "#50c8f0", "#f97b6b", "#ffd166", "#c084fc"]

plt.rcParams.update({
    "figure.facecolor": DARK,  "axes.facecolor": SURF,
    "axes.edgecolor":   GRID,  "axes.labelcolor": MUTED,
    "xtick.color":      MUTED, "ytick.color":     MUTED,
    "text.color":       WHITE, "grid.color":       GRID,
    "grid.linestyle":   "--",  "grid.alpha":       0.5,
    "legend.facecolor": CARD,  "legend.edgecolor": GRID,
    "font.size": 9,
})

orig_order    = [b().name for b in MODELS]
K.clear_session()

ranked_names  = df["Model"].tolist()
ranked_short  = [n[2:] for n in ranked_names]
ranked_colors = [COLORS[int(n.split("_")[0]) - 1] for n in ranked_names]

#  Plot 1: Training curves 
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
fig.suptitle("Training & Validation Loss", color=WHITE, fontsize=13, fontweight="bold")

for i, name in enumerate(orig_order):
    h  = histories[name]
    ep = range(1, len(h["mean_squared_error"]) + 1)
    ax1.plot(ep, h["mean_squared_error"],     color=COLORS[i], lw=1.8, label=name[2:])
    ax2.plot(ep, h["val_mean_squared_error"], color=COLORS[i], lw=1.8, linestyle="--")

for ax, title in zip([ax1, ax2], ["Training Loss (MSE)", "Validation Loss (MSE)"]):
    ax.set_title(title, color=WHITE, fontsize=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (scaled)")
    ax.grid(True)

ax1.legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "training_curves.png"),
            dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()

#  Plot 2: Metric comparison bars 
metric_list = [
    ("Root Mean Squared Error (W)",      "Root Mean Squared Error (W) ↓",  False),
    ("Mean Absolute Error (W)",          "Mean Absolute Error (W) ↓",      False),
    ("R-Squared Score",                  "R-Squared Score ↑",               True),
    ("Mean Abs Percentage Error (%)",    "Mean Abs % Error ↓",              False),
    ("Training Time (s)",                "Training Time (seconds)",         False),
    ("Parameters",                       "Number of Parameters",            False),
]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
fig.suptitle("Metric Comparison", color=WHITE, fontsize=13, fontweight="bold")
axes = axes.flatten()

for ax, (col, label, higher_better) in zip(axes, metric_list):
    vals   = df[col].values
    bars   = ax.barh(ranked_short, vals, color=ranked_colors,
                     edgecolor="none", height=0.55)
    best_i = int(np.argmax(vals)) if higher_better else int(np.argmin(vals))
    bars[best_i].set_edgecolor("#4ade80")
    bars[best_i].set_linewidth(2)
    for bar, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:,.1f}", va="center", fontsize=8, color=WHITE)
    ax.set_title(label, color=WHITE, fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, axis="x")
    ax.tick_params(labelsize=8)

fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "metrics_comparison.png"),
            dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()

#  Plot 3: Predictions vs ground truth (Zone 1) 
STEPS = 500

fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle(f"Predictions vs Ground Truth — Zone 1  (first {STEPS} steps)",
             color=WHITE, fontsize=12, fontweight="bold")
axes = axes.flatten()

def inv_zone(arr_3d, zone_idx):
    N, T, _ = arr_3d.shape
    tmp = np.zeros((N * T, N_OUT), np.float32)
    tmp[:, zone_idx] = arr_3d[:, :, zone_idx].reshape(-1)
    return tgt_scaler.inverse_transform(tmp)[:, zone_idx].reshape(N * T)

for ax, name in zip(axes[:5], orig_order):
    ci = int(name.split("_")[0]) - 1
    yt = inv_zone(y_test[:STEPS], 0)
    yp = inv_zone(predictions[name][:STEPS], 0)
    t  = np.arange(len(yt))
    ax.plot(t, yt, color="#94a3b8", lw=0.9, label="Actual",    alpha=0.9)
    ax.plot(t, yp, color=COLORS[ci], lw=1.2, label="Predicted", alpha=0.9)
    r2_val = df.loc[df["Model"] == name, "R-Squared Score"].values[0]
    ax.set_title(f"{name[2:]}  (R²={r2_val:.3f})", color=WHITE, fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True)
    ax.tick_params(labelsize=7)
    ax.set_ylabel("Watts", fontsize=7)
    ax.set_xlabel("Step",  fontsize=7)

axes[5].axis("off")   
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "predictions.png"),
            dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()

#  Plot 4: Radar chart 
radar_cols   = ["Root Mean Squared Error (W)", "Mean Absolute Error (W)",
                "R-Squared Score", "Mean Abs Percentage Error (%)",
                "Training Time (s)", "Parameters"]
radar_labels = ["RMSE↓", "MAE↓", "R²↑", "MAPE↓", "Time↓", "Params↓"]
n_ax = len(radar_cols)

def norm_radar(dataframe, cols):
    out = {}
    for c in cols:
        lo, hi = dataframe[c].min(), dataframe[c].max()
        n = (dataframe[c] - lo) / (hi - lo + 1e-9)
        out[c] = n if c == "R-Squared Score" else (1 - n)
    return pd.DataFrame(out)

ndf    = norm_radar(df, radar_cols)
angles = [i / n_ax * 2 * np.pi for i in range(n_ax)] + [0]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True}, facecolor=DARK)
ax.set_facecolor(SURF)
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_labels, size=9, color=WHITE)
ax.set_yticks([0.25, 0.5, 0.75, 1.0])
ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], size=7, color=MUTED)
ax.grid(color=GRID)
ax.spines["polar"].set_edgecolor(GRID)
ax.set_title("Performance Radar  (outer = better)",
             color=WHITE, fontsize=11, fontweight="bold", pad=18)

for i, (_, row) in enumerate(df.iterrows()):
    c    = COLORS[int(row["Model"].split("_")[0]) - 1]
    vals = ndf.iloc[i].values.tolist() + [ndf.iloc[i].values[0]]
    ax.plot(angles, vals, color=c, lw=2, label=row["Model"][2:])
    ax.fill(angles, vals, color=c, alpha=0.08)

ax.legend(bbox_to_anchor=(1.3, 1.1), fontsize=9, labelcolor=WHITE)
fig.savefig(os.path.join(OUTDIR, "radar.png"),
            dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()

# Plot 5: RMSE per power zone 
zone_rmse = {z: [] for z in TARGET_COLS}

for name in ranked_names:
    yp = predictions[name]
    for zi, zone in enumerate(TARGET_COLS):
        yt_real = inv_zone(y_test, zi)
        yp_real = inv_zone(yp, zi)
        zone_rmse[zone].append(np.sqrt(mean_squared_error(yt_real, yp_real)))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("RMSE by Power Zone", color=WHITE, fontsize=12, fontweight="bold")

for ax, zone in zip(axes, TARGET_COLS):
    vals = zone_rmse[zone]
    bars = ax.barh(ranked_short, vals, color=ranked_colors,
                   edgecolor="none", height=0.55)
    bars[0].set_edgecolor("#4ade80")
    bars[0].set_linewidth(2)
    for bar, v in zip(bars, vals):
        ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:,.0f}", va="center", fontsize=8, color=WHITE)
    ax.set_title(zone.replace("PowerConsumption_", "Zone "), color=WHITE, fontsize=9)
    ax.invert_yaxis()
    ax.grid(True, axis="x")
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Root Mean Squared Error (W)", fontsize=8)

fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "per_zone_rmse.png"),
            dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()

print("Saved to results/:")
for f in ["results_summary.csv", "results_detailed.csv", "results_per_zone.csv",
          "training_curves.png", "metrics_comparison.png",
          "predictions.png", "radar.png", "per_zone_rmse.png"]:
    print(f"  {f}")