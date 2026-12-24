from itertools import permutations
import numpy as np


def build_ground_truth_hmm(
    n_states: int = 3,
    ambiguity: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str]]:
  """Construye un HMM sintético de regímenes ocultos (e.g. clima / mercado)."""
  if n_states == 2:
    pi = np.array([0.6, 0.4], dtype=float)
    A = np.array([
        [0.86, 0.14],
        [0.20, 0.80],
    ], dtype=float)
    B = np.array([
        [0.75, 0.20, 0.05],
        [0.10, 0.25, 0.65],
    ], dtype=float)
    state_names = ["Bull / Calm", "Bear / Volatile"]
    obs_names = ["Up", "Flat", "Down"]
  else:
    pi = np.array([0.5, 0.3, 0.2], dtype=float)
    A = np.array([
        [0.82, 0.13, 0.05],
        [0.15, 0.72, 0.13],
        [0.06, 0.16, 0.78],
    ], dtype=float)
    B = np.array([
        [0.72, 0.20, 0.08],
        [0.18, 0.64, 0.18],
        [0.08, 0.22, 0.70],
    ], dtype=float)
    state_names = ["Bull", "Sideways", "Bear"]
    obs_names = ["Up", "Flat", "Down"]

  # Mezclar B con distribución uniforme para controlar ambigüedad de emisión
  uniform_B = np.full_like(B, 1.0 / B.shape[1])
  B_noisy = (1.0 - ambiguity) * B + ambiguity * uniform_B
  B_noisy /= np.sum(B_noisy, axis=1, keepdims=True)
  return pi, A, B_noisy, state_names, obs_names


def sample_hmm_sequence(
    pi: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    length: int = 350,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
  """Genera una trayectoria de estados ocultos y observaciones discretas."""
  rng = np.random.default_rng(seed)
  n_states = len(pi)
  n_obs = B.shape[1]

  states = np.zeros(length, dtype=int)
  obs = np.zeros(length, dtype=int)

  states[0] = int(rng.choice(n_states, p=pi))
  obs[0] = int(rng.choice(n_obs, p=B[states[0]]))

  for t in range(1, length):
    states[t] = int(rng.choice(n_states, p=A[states[t - 1]]))
    obs[t] = int(rng.choice(n_obs, p=B[states[t]]))

  return states, obs


def align_states_best_permutation(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_states: int,
) -> tuple[np.ndarray, tuple[int, ...], float]:
  """Alinea las etiquetas latentes aprendidas con los estados reales vía mejor permutación."""
  best_acc = -1.0
  best_perm = tuple(range(n_states))
  best_aligned = y_pred.copy()

  for perm in permutations(range(n_states)):
    mapping = np.array(perm, dtype=int)
    aligned = mapping[y_pred]
    acc = float(np.mean(aligned == y_true))
    if acc > best_acc:
      best_acc = acc
      best_perm = perm
      best_aligned = aligned

  return best_aligned, best_perm, best_acc
