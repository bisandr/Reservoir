"""
Reservoir Computing (Echo State Network) for 5D time series forecasting.
Input : T x 5 array of sorted 5D vectors, values in [1, 50]
Output: 5 future time steps (5 x 5 array)
"""

import argparse
import sys
import numpy as np
from numpy.linalg import lstsq

# ── 0. CLI ───────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Reservoir Computing forecaster")
parser.add_argument(
    "-i", "--input",
    metavar="FILE",
    default=None,
    help="Path to input data file (.npy or .csv). "
         "Expected shape: (T, 5), values in [1, 50]. "
         "Defaults to synthetic data.",
)
args = parser.parse_args()

# ── 1. Reproducibility ────────────────────────────────────────────────────────
RNG_SEED = 42
rng = np.random.default_rng(RNG_SEED)

# ── 2. Synthetic data (replace with your real data) ───────────────────────────
def generate_data(T: int = 420, D: int = 5) -> np.ndarray:
    """Generate T sorted 5-D vectors with values in [1, 50]."""
    raw = rng.integers(1, 51, size=(T, D)).astype(float)
    return np.sort(raw, axis=1)          # each row is sorted ascending

if args.input is not None:
    path = args.input
    if path.endswith(".npy"):
        data = np.load(path)
    else:  # assume CSV
        data = np.loadtxt(path, delimiter=",")
    if data.ndim != 2 or data.shape[1] != 5:
        sys.exit(f"Error: expected shape (T, 5), got {data.shape}")
    data = data.astype(float)
else:
    data = generate_data()               # shape: (420, 5)
print(f"Data shape: {data.shape}  |  min={data.min():.0f}  max={data.max():.0f}")

# ── 3. Normalise to [-1, 1] (tanh reservoir works best here) ──────────────────
DATA_MIN, DATA_MAX = 1.0, 50.0
def normalise(x):   return 2 * (x - DATA_MIN) / (DATA_MAX - DATA_MIN) - 1
def denormalise(x): return (x + 1) / 2 * (DATA_MAX - DATA_MIN) + DATA_MIN

data_norm = normalise(data)

# ── 4. ESN hyper-parameters ───────────────────────────────────────────────────
N_RES       = 300     # reservoir neurons
SPECTRAL_R  = 0.9     # spectral radius  (< 1 → echo state property)
INPUT_SCALE = 0.1     # scales W_in
LEAK        = 0.3     # leaking rate α ∈ (0, 1]; 1 = no leaking
REG         = 1e-6    # Tikhonov / ridge regularisation
WASHOUT     = 50      # discard first N states (transient)
D_IN = D_OUT = 5

# ── 5. Build the reservoir ────────────────────────────────────────────────────
# Input weights  (N_RES × D_IN)
W_in = rng.uniform(-INPUT_SCALE, INPUT_SCALE, (N_RES, D_IN))

# Sparse random recurrent weights (N_RES × N_RES), ~10 % connectivity
W_res = rng.standard_normal((N_RES, N_RES))
mask  = rng.random((N_RES, N_RES)) > 0.9     # keep ~10 %
W_res *= mask

# Rescale to desired spectral radius
eigvals = np.linalg.eigvals(W_res)
W_res   = W_res / np.max(np.abs(eigvals)) * SPECTRAL_R

# ── 6. Run the reservoir (teacher-forced) ────────────────────────────────────
def run_reservoir(inputs: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
    """
    inputs : (T, D_IN)
    returns: (T, N_RES)  — one state vector per time step
    """
    T_run = len(inputs)
    states = np.zeros((T_run, N_RES))
    x = np.zeros(N_RES) if x0 is None else x0.copy()
    for t, u in enumerate(inputs):
        x = (1 - LEAK) * x + LEAK * np.tanh(W_in @ u + W_res @ x)
        states[t] = x
    return states

# ── 7. Train / test split ─────────────────────────────────────────────────────
HORIZON   = 5                          # steps to predict into the future
TRAIN_END = len(data_norm) - HORIZON   # last training index

# Teacher-forced states over the training window
states_all = run_reservoir(data_norm[:TRAIN_END])   # (TRAIN_END, N_RES)

# Design matrix: drop washout, append bias
X_train = np.hstack([
    states_all[WASHOUT:],
    np.ones((TRAIN_END - WASHOUT, 1))
])                                                   # (TRAIN_END-WASHOUT, N_RES+1)

# Targets: each state at time t predicts the INPUT at t+1
# → multi-step: we solve one readout per horizon step
readouts = []
for h in range(1, HORIZON + 1):
    target_start = WASHOUT + h
    target_end   = TRAIN_END + h
    # Align: predict data_norm[target_start : target_end]
    Y_h = data_norm[target_start:target_end]         # (TRAIN_END-WASHOUT, 5)
    W_out, _, _, _ = lstsq(
        X_train.T @ X_train + REG * np.eye(X_train.shape[1]),
        X_train.T @ Y_h,
        rcond=None
    )
    readouts.append(W_out)                           # (N_RES+1, 5)

print(f"Trained {HORIZON} readout matrices  |  shape each: {readouts[0].shape}")

# ── 8. Predict the next HORIZON steps ────────────────────────────────────────
# Drive the reservoir with the full known sequence to warm it up
states_full = run_reservoir(data_norm)
last_state  = states_full[-1]                        # reservoir state at t=T

predictions_norm = np.zeros((HORIZON, D_OUT))
for h, W_out in enumerate(readouts):
    feat = np.append(last_state, 1.0)                # add bias
    predictions_norm[h] = feat @ W_out

# Decode & sort each predicted vector (enforce the sorted + unique constraint)
def make_unique(row, lo=int(DATA_MIN), hi=int(DATA_MAX)):
    """Ensure all values in a sorted integer row are distinct and within [lo, hi]."""
    row = row.copy()
    # Forward pass: push duplicates up
    for i in range(1, len(row)):
        if row[i] <= row[i - 1]:
            row[i] = row[i - 1] + 1
    # Backward pass: if ceiling exceeded, pull back from the top
    if row[-1] > hi:
        row[-1] = hi
        for i in range(len(row) - 2, -1, -1):
            if row[i] >= row[i + 1]:
                row[i] = row[i + 1] - 1
    return row

predictions = np.array([
    make_unique(row)
    for row in np.sort(
        np.clip(denormalise(predictions_norm), DATA_MIN, DATA_MAX),
        axis=1
    ).round().astype(int)
])

# ── 9. Results ────────────────────────────────────────────────────────────────
print("\n── Last 5 known vectors ──────────────────────────────")
print(denormalise(data_norm[-5:]).round().astype(int))

print("\n── Predicted next 5 vectors ─────────────────────────")
for i, row in enumerate(predictions, 1):
    print(f"  t+{i}: {row}")