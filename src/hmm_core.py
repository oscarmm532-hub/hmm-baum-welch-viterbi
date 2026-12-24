import time
import numpy as np


class DiscreteHMM:
  """Hidden Markov Model discreto con Forward-Backward escalado, Baum-Welch y Viterbi."""

  def __init__(self, n_states: int, n_obs: int, seed: int = 42):
    self.n_states = n_states
    self.n_obs = n_obs
    rng = np.random.default_rng(seed)
    self.pi = rng.dirichlet(np.ones(n_states) * 2.0)
    self.A = rng.dirichlet(np.ones(n_states) * 2.0, size=n_states)
    self.B = rng.dirichlet(np.ones(n_obs) * 2.0, size=n_states)

  def forward_scaled(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Algoritmo Forward con escalado en cada paso t para evitar underflow numérico."""
    T = len(obs)
    alpha = np.zeros((T, self.n_states), dtype=float)
    scales = np.zeros(T, dtype=float)

    alpha[0] = self.pi * self.B[:, obs[0]]
    scales[0] = max(float(np.sum(alpha[0])), 1e-300)
    alpha[0] /= scales[0]

    for t in range(1, T):
      alpha[t] = (alpha[t - 1] @ self.A) * self.B[:, obs[t]]
      scales[t] = max(float(np.sum(alpha[t])), 1e-300)
      alpha[t] /= scales[t]

    log_likelihood = float(np.sum(np.log(scales)))
    return alpha, scales, log_likelihood

  def backward_scaled(self, obs: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Algoritmo Backward usando los mismos factores de escala de Forward."""
    T = len(obs)
    beta = np.zeros((T, self.n_states), dtype=float)
    beta[T - 1] = 1.0

    for t in range(T - 2, -1, -1):
      beta[t] = (self.A @ (self.B[:, obs[t + 1]] * beta[t + 1])) / scales[t + 1]

    return beta

  def fit_baum_welch(
      self,
      obs: np.ndarray,
      n_iter: int = 40,
      tol: float = 1e-5,
      smooth: float = 1e-6,
  ) -> dict:
    """Estimación de máxima verosimilitud mediante Baum-Welch (EM)."""
    t0 = time.perf_counter()
    T = len(obs)
    ll_history = []

    for _ in range(n_iter):
      alpha, scales, log_lik = self.forward_scaled(obs)
      beta = self.backward_scaled(obs, scales)
      ll_history.append(log_lik)

      # Posteriores de estado gamma[t, i] = P(z_t = i | x_{1:T})
      gamma = alpha * beta
      gamma /= np.maximum(np.sum(gamma, axis=1, keepdims=True), 1e-300)

      # Esperanzas de transición xi sumadas sobre t
      xi_sum = np.zeros((self.n_states, self.n_states), dtype=float)
      for t in range(T - 1):
        num = (
            alpha[t, :, None]
            * self.A
            * (self.B[:, obs[t + 1]] * beta[t + 1])[None, :]
        )
        denom = max(float(np.sum(num)), 1e-300)
        xi_sum += num / denom

      # Paso M: actualización de pi, A y B con suavizado mínimo
      self.pi = gamma[0] + smooth
      self.pi /= np.sum(self.pi)

      self.A = xi_sum + smooth
      self.A /= np.sum(self.A, axis=1, keepdims=True)

      new_B = np.full((self.n_states, self.n_obs), smooth, dtype=float)
      for k in range(self.n_obs):
        mask = obs == k
        if np.any(mask):
          new_B[:, k] += np.sum(gamma[mask], axis=0)
      self.B = new_B / np.sum(new_B, axis=1, keepdims=True)

      if len(ll_history) > 1 and abs(ll_history[-1] - ll_history[-2]) < tol:
        break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ll_history": np.array(ll_history, dtype=float),
        "iters": len(ll_history),
        "runtime_ms": float(elapsed_ms),
    }

  def viterbi_decode(self, obs: np.ndarray) -> np.ndarray:
    """Decodificación óptima MAP en log-dominio mediante el algoritmo de Viterbi."""
    T = len(obs)
    log_pi = np.log(np.maximum(self.pi, 1e-12))
    log_A = np.log(np.maximum(self.A, 1e-12))
    log_B = np.log(np.maximum(self.B, 1e-12))

    dp = np.zeros((T, self.n_states), dtype=float)
    ptr = np.zeros((T, self.n_states), dtype=int)

    dp[0] = log_pi + log_B[:, obs[0]]
    for t in range(1, T):
      scores = dp[t - 1, :, None] + log_A
      ptr[t] = np.argmax(scores, axis=0)
      dp[t] = np.max(scores, axis=0) + log_B[:, obs[t]]

    path = np.zeros(T, dtype=int)
    path[T - 1] = int(np.argmax(dp[T - 1]))
    for t in range(T - 2, -1, -1):
      path[t] = ptr[t + 1, path[t + 1]]

    return path
