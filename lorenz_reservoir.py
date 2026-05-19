import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.sparse import random as sparse_random
from scipy.sparse.linalg import eigs


class ReservoirComputer:
    def __init__(self, n_input, n_reservoir, spectral_radius=0.95,
                 sparsity=0.1, input_scaling=1.0, seed=42):
        rng = np.random.default_rng(seed)
        self.n_reservoir = n_reservoir

        # Input weight matrix
        self.W_in = rng.uniform(-input_scaling, input_scaling, (n_reservoir, n_input))

        # Sparse random reservoir weight matrix, scaled to desired spectral radius
        W = sparse_random(n_reservoir, n_reservoir, density=sparsity,
                          random_state=seed, data_rvs=rng.standard_normal).toarray()
        eigenvalues, _ = eigs(W, k=1, which='LM')
        self.W = W * (spectral_radius / np.abs(eigenvalues[0]))

        self.W_out = None

    def _run_reservoir(self, inputs):
        states = np.zeros((len(inputs), self.n_reservoir))
        x = np.zeros(self.n_reservoir)
        for t, u in enumerate(inputs):
            x = np.tanh(self.W_in @ u + self.W @ x)
            states[t] = x
        return states

    def fit(self, X, y, ridge_alpha=1e-4):
        states = self._run_reservoir(X)
        # Ridge regression: W_out = (S^T S + alpha I)^-1 S^T y
        S = states
        self.W_out = np.linalg.solve(
            S.T @ S + ridge_alpha * np.eye(self.n_reservoir),
            S.T @ y
        )

    def predict(self, X):
        states = self._run_reservoir(X)
        return states @ self.W_out

# 1. Generate Chaotic Lorenz Data
def lorenz(t, state, s=10, r=28, b=8/3):
    x, y, z = state
    return [s*(y - x), x*(r - z) - y, x*y - b*z]

# Solve the differential equation
t_span = (0, 50)
t_eval = np.linspace(0, 50, 5000)
initial_state = [1.0, 1.0, 1.0]
solution = solve_ivp(lorenz, t_span, initial_state, t_eval=t_eval)
data = solution.y.T  # Shape: (5000, 3) for X, Y, Z coordinates

# Normalize data
data = (data - np.mean(data, axis=0)) / np.std(data, axis=0)

# 2. Split into Train and Test (One-step-ahead prediction)
train_len = 4000
X_train = data[:train_len-1]
y_train = data[1:train_len]  # Next step in time

X_test = data[train_len:-1]
y_test = data[train_len+1:]

# 3. Initialize and Train RC
# Chaotic systems require a larger reservoir and high spectral radius
rc_lorenz = ReservoirComputer(n_input=3, n_reservoir=600, spectral_radius=0.99)
rc_lorenz.fit(X_train, y_train, ridge_alpha=1e-5)

# 4. Evaluate
predictions = rc_lorenz.predict(X_test)

# Plotting the true vs predicted trajectory for the 'X' coordinate
plt.figure(figsize=(12, 4))
plt.plot(y_test[:, 0], label="True Lorenz (X)", color="black")
plt.plot(predictions[:, 0], label="RC Prediction", color="crimson", linestyle="--")
plt.title("Reservoir Computing: Tracking Chaotic Dynamics")
plt.legend()
plt.show()