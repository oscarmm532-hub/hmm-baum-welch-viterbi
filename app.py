import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from hmm_core import DiscreteHMM
from sequence_sim import (
    align_states_best_permutation,
    build_ground_truth_hmm,
    sample_hmm_sequence,
)

st.set_page_config(
    page_title="HMM: Baum-Welch (EM) & Viterbi Lab",
    page_icon="🔮",
    layout="wide",
)

st.title("🔮 Hidden Markov Model: Baum-Welch (EM) & Viterbi Decoding")
st.markdown(
    "From-scratch discrete **HMM** built with **Python**, **NumPy**, **Matplotlib**, and"
    " **Streamlit**, featuring **scaled Forward-Backward**, **Baum-Welch (EM)** unsupervised"
    " parameter learning ($A, B, \\pi$), and **log-domain Viterbi** state decoding."
)

with st.sidebar:
  st.header("HMM Simulation Controls")
  n_states = st.selectbox("Hidden States (K)", [2, 3], index=1)
  seq_len = st.slider("Sequence Length (T)", 120, 800, 360, 40)
  ambiguity = st.slider("Emission Ambiguity", 0.00, 0.65, 0.15, 0.05)
  n_iter = st.slider("Max Baum-Welch (EM) Iterations", 10, 80, 40, 5)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

pi_true, A_true, B_true, state_names, obs_names = build_ground_truth_hmm(
    n_states=n_states,
    ambiguity=ambiguity,
)
z_true, obs = sample_hmm_sequence(pi_true, A_true, B_true, length=seq_len, seed=int(seed))

hmm = DiscreteHMM(n_states=n_states, n_obs=B_true.shape[1], seed=int(seed) + 7)
fit_res = hmm.fit_baum_welch(obs, n_iter=n_iter)
z_raw = hmm.viterbi_decode(obs)

z_aligned, best_perm, acc = align_states_best_permutation(z_true, z_raw, n_states=n_states)
inv_perm = np.argsort(best_perm)
A_est = hmm.A[np.ix_(inv_perm, inv_perm)]
B_est = hmm.B[inv_perm, :]
a_err = float(np.linalg.norm(A_est - A_true, ord="fro"))
b_err = float(np.linalg.norm(B_est - B_true, ord="fro"))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Viterbi State Accuracy", f"{acc * 100:.1f}%")
m2.metric("Final Log-Likelihood", f"{fit_res['ll_history'][-1]:.1f}", delta=f"{fit_res['iters']} EM iters")
m3.metric("Transition Error ‖Â - A‖F", f"{a_err:.3f}")
m4.metric("Emission Error ‖B̂ - B‖F", f"{b_err:.3f}", delta=f"{fit_res['runtime_ms']:.1f} ms")

col_ll, col_mats = st.columns([1.0, 1.25])

with col_ll:
  st.subheader("1. Baum-Welch (EM) Log-Likelihood Convergence")
  fig1, ax1 = plt.subplots(figsize=(5.8, 3.8), dpi=120)
  iters = np.arange(1, len(fit_res["ll_history"]) + 1)
  ax1.plot(iters, fit_res["ll_history"], marker="o", markersize=3.5, linewidth=2.2, color="#2563eb")
  ax1.set_xlabel("EM Iteration")
  ax1.set_ylabel("log P(x₁:ₜ | θ)")
  ax1.set_title("Monotonic Log-Likelihood Growth", fontsize=10.1, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.14, right=0.96, top=0.89, bottom=0.15)
  st.pyplot(fig1)
  plt.close(fig1)

with col_mats:
  st.subheader("2. Transition Matrix A (Ground Truth vs. Learned)")
  fig2, (ax_t, ax_e) = plt.subplots(1, 2, figsize=(7.0, 3.8), dpi=120)

  im1 = ax_t.imshow(A_true, cmap="Blues", vmin=0.0, vmax=1.0)
  ax_t.set_title("True A", fontsize=9.8, fontweight="bold")
  im2 = ax_e.imshow(A_est, cmap="Blues", vmin=0.0, vmax=1.0)
  ax_e.set_title("Learned Â (Aligned)", fontsize=9.8, fontweight="bold")

  for ax_m, mat in [(ax_t, A_true), (ax_e, A_est)]:
    ax_m.set_xticks(range(n_states))
    ax_m.set_yticks(range(n_states))
    ax_m.set_xticklabels([s[:4] for s in state_names], fontsize=8)
    ax_m.set_yticklabels([s[:4] for s in state_names], fontsize=8)
    for i in range(n_states):
      for j in range(n_states):
        val = mat[i, j]
        ax_m.text(
            j, i, f"{val:.2f}",
            ha="center", va="center",
            color="white" if val > 0.55 else "#111827",
            fontsize=8.5, fontweight="bold",
        )

  fig2.colorbar(im2, ax=[ax_t, ax_e], fraction=0.04, pad=0.04)
  fig2.subplots_adjust(left=0.08, right=0.86, top=0.87, bottom=0.16, wspace=0.28)
  st.pyplot(fig2)
  plt.close(fig2)

st.subheader("3. Hidden State Decoding: True Regime vs. Viterbi Path (First 120 Steps)")
view_len = min(120, seq_len)
t_idx = np.arange(view_len)
fig3, ax3 = plt.subplots(figsize=(11.6, 3.1), dpi=120)
ax3.step(t_idx, z_true[:view_len], where="post", color="#111827", linewidth=2.2, label="True Hidden State")
ax3.step(t_idx, z_aligned[:view_len], where="post", color="#dc2626", linestyle="--", linewidth=1.8, alpha=0.9, label="Viterbi Decoded (Aligned)")
ax3.set_yticks(range(n_states))
ax3.set_yticklabels(state_names)
ax3.set_xlabel("Time Step t")
ax3.set_title(f"Regime Tracking (Accuracy = {acc * 100:.1f}%)", fontsize=10.1, fontweight="bold")
ax3.legend(fontsize=8.2, loc="upper right")
ax3.grid(True, linestyle="--", alpha=0.35)
fig3.subplots_adjust(left=0.09, right=0.98, top=0.87, bottom=0.18)
st.pyplot(fig3)
plt.close(fig3)
