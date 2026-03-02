import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Linear Regression Visualizer", layout="centered")

st.title("📈 Linear Regression From Scratch (Gradient Descent)")
st.write("Enter data points, choose hyperparameters, and watch the model learn.")

# -----------------------------
# Helpers
# -----------------------------
def parse_points(text: str):
    """
    Parse points from lines like:
    1,2
    2,3
    3,3.5
    Returns x, y as float arrays.
    """
    xs, ys = [], []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) != 2:
            raise ValueError(f"Bad line: '{line}'. Use 'x,y'")
        x, y = float(parts[0].strip()), float(parts[1].strip())
        xs.append(x)
        ys.append(y)
    if len(xs) < 2:
        raise ValueError("Please provide at least 2 points.")
    return np.array(xs, dtype=float), np.array(ys, dtype=float)

def compute_loss(x, y, m, b):
    y_pred = m * x + b
    return np.mean((y - y_pred) ** 2)

def train_gd(x, y, lr, epochs, m0=0.0, b0=0.0):
    """
    Batch gradient descent for y = m x + b
    Returns m, b, losses, snapshots (for visualization).
    """
    n = len(x)
    m, b = m0, b0
    losses = []
    snapshots = []  # store (epoch, m, b, loss)

    # Decide snapshot frequency (about 10 snapshots max)
    snap_every = max(1, epochs // 10)

    for epoch in range(1, epochs + 1):
        y_pred = m * x + b
        error = y_pred - y

        # Gradients
        dm = (2 / n) * np.sum(error * x)
        db = (2 / n) * np.sum(error)

        # Update
        m -= lr * dm
        b -= lr * db

        loss = np.mean((y - (m * x + b)) ** 2)
        losses.append(loss)

        if epoch % snap_every == 0 or epoch == 1 or epoch == epochs:
            snapshots.append((epoch, m, b, loss))

    return m, b, np.array(losses), snapshots

# -----------------------------
# UI
# -----------------------------
default_points = """1,2
2,2.7
3,3.4
4,4.1
5,5.0
"""

points_text = st.text_area("Enter points (one per line as x,y):", value=default_points, height=160)

col1, col2 = st.columns(2)
with col1:
    lr = st.number_input("Learning rate (α)", min_value=0.000001, max_value=10.0, value=0.05, step=0.01, format="%.6f")
with col2:
    epochs = st.number_input("Epochs", min_value=10, max_value=50000, value=1000, step=50)

run = st.button("🚀 Train Model")

if run:
    try:
        x, y = parse_points(points_text)

        # Normalize x for better stability (optional but helpful)
        x_mean, x_std = np.mean(x), np.std(x)
        if x_std == 0:
            st.error("All x values are the same. Please provide varied x values.")
            st.stop()
        x_n = (x - x_mean) / x_std

        m, b, losses, snapshots = train_gd(x_n, y, lr=float(lr), epochs=int(epochs))

        # Convert back to original scale: y = m*(x-x_mean)/x_std + b
        # => y = (m/x_std) x + (b - m*x_mean/x_std)
        m_real = m / x_std
        b_real = b - (m * x_mean / x_std)

        st.success(f"✅ Trained! Final model: **y = {m_real:.4f}x + {b_real:.4f}**")
        st.write(f"Final loss (MSE): **{losses[-1]:.6f}**")

        # -----------------------------
        # Plot 1: Data + final line
        # -----------------------------
        fig1, ax1 = plt.subplots()
        ax1.scatter(x, y)
        x_line = np.linspace(np.min(x), np.max(x), 100)
        y_line = m_real * x_line + b_real
        ax1.plot(x_line, y_line)
        ax1.set_title("Data Points + Fitted Line")
        ax1.set_xlabel("x")
        ax1.set_ylabel("y")
        st.pyplot(fig1)

        # -----------------------------
        # Plot 2: Loss curve
        # -----------------------------
        fig2, ax2 = plt.subplots()
        ax2.plot(np.arange(1, len(losses) + 1), losses)
        ax2.set_title("Loss vs Epochs")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MSE Loss")
        st.pyplot(fig2)

        # -----------------------------
        # Snapshots table
        # -----------------------------
        st.subheader("📌 Training Snapshots")
        snap_rows = []
        for (ep, m_s, b_s, l_s) in snapshots:
            m_s_real = m_s / x_std
            b_s_real = b_s - (m_s * x_mean / x_std)
            snap_rows.append({"epoch": ep, "m": m_s_real, "b": b_s_real, "loss": l_s})
        st.dataframe(snap_rows, use_container_width=True)

    except Exception as e:
        st.error(str(e))

st.caption("Built by Avinash • Linear Regression from Scratch • Streamlit")
