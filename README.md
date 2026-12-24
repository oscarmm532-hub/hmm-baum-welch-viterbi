# Hidden Markov Model: Baum-Welch (EM) & Viterbi Decoding

A from-scratch discrete **Hidden Markov Model (HMM)** workstation built with **Python**, **NumPy**, **Matplotlib**, and **Streamlit**, implementing **scaled Forward-Backward**, **Baum-Welch (EM)** unsupervised parameter learning ($A, B, \pi$), and **log-domain Viterbi** decoding against synthetic ground-truth hidden regimes.

🚀 **Live Demo:** [Try the HMM Baum-Welch & Viterbi Lab Here](https://oscar-hmm-baum-welch-viterbi.streamlit.app/)

## Modular HMM Architecture
```mermaid
flowchart LR
    A["Synthetic Regime Generator<br/>Hidden States & Noisy Emissions"] --> B["Scaled Forward-Backward<br/>Numerical Underflow Prevention"]
    B --> C["Baum-Welch (EM) Learning<br/>Unsupervised π, A, B Estimation"]
    C --> D["Log-Domain Viterbi Decoding<br/>Optimal MAP State Path"]
    D --> E["Permutation Alignment & Eval<br/>Accuracy • ‖Â-A‖F • ‖B̂-B‖F"]
```

## Project Structure
* `src/hmm_core.py` — Implements the `DiscreteHMM` class with step-wise scaled **Forward-Backward**, **Baum-Welch (EM)** maximum-likelihood updates with smoothing, and **log-domain Viterbi** dynamic programming.
* `src/sequence_sim.py` — Builds 2-state and 3-state synthetic regime HMMs with controllable emission ambiguity, samples observation sequences, and aligns learned latent labels to ground truth via optimal permutation matching.
* `app.py` — Interactive Streamlit workstation with controls for hidden states ($K$), sequence length ($T$), emission ambiguity, and EM iteration budget, plotting monotonic log-likelihood convergence, true vs. learned transition matrices, and Viterbi regime tracking.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Numerical Underflow Prevention:** Uses per-timestep probability scaling inside Forward-Backward and log-space dynamic programming inside Viterbi for stable inference on long sequences.
* **Unsupervised Parameter Recovery:** Tracks Frobenius norm errors ($\|\hat{A}-A\|_F$, $\|\hat{B}-B\|_F$) alongside monotonic log-likelihood growth across EM iterations.
* **Label-Switching Resolution:** Aligns unsupervised latent state indices with ground-truth regimes using exact permutation search before computing decoding accuracy.
<img width="925" height="347" alt="image" src="https://github.com/user-attachments/assets/22942425-1eeb-48e8-bb87-b4a7eaf8cefd" />

