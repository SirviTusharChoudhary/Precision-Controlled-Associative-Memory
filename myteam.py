"""
Geometry-Aware Dual-Mode PCAM Precision Agent
==============================================

Design overview
---------------
The agent separates every corrupted query into one of two operating regimes,
determined by its maximum cosine similarity to the stored patterns:

  • Anisotropy mode  (cosine ≥ 0.75) — light corruption, pattern identity is
    clear.  Return the precomputed Hessian-isotropising precision vector for
    the nearest pattern.  This minimises the condition number of Π^½HΠ^½ and
    maximises uniformity of convergence rates.

  • Retrieval mode   (cosine < 0.75) — heavy corruption, pattern identity is
    ambiguous.  Build a precision vector from four complementary signals:
      1. Partial Forgetting Unit  (PFU) — suppress below-median patterns
      2. Variance-based noise suppression over the 5 nearest neighbours
      3. Cluster-disambiguation boost along the top-2 separating hyperplane
      4. PFU-direction amplification for the most reliably activated patterns
    Then blend 85 / 15 with the geometric prior for the predicted pattern.


Computational profile
---------------------
Initialisation: 3 inits × 150 Adam steps per stored pattern  (~5 s / seed).
Inference:      O(KN) cosine + O(N) arithmetic per query (< 1 ms).
"""

from __future__ import annotations

import numpy as np

from adapter import Adapter
from pcam_model import PCAMModel


# ---------------------------------------------------------------------------
# Constants — separating the dual-mode threshold from the body of the code
# makes it trivial to tune and keeps predict_precision free of magic numbers.
# ---------------------------------------------------------------------------
_DUAL_MODE_THRESHOLD: float = 0.75   # cosine similarity above which we trust the pattern identity
_ADAM_N_ITER:         int   = 150    # Adam steps per initialisation in the isotropisation loop
_ADAM_LR:             float = 0.05   # Adam learning rate
_LOG_PI_CLIP:         float = 2.3    # log-space clip radius → π ∈ (e^-2.3, e^2.3) ≈ (0.10, 9.97)
_N_NEIGHBOURS:        int   = 5      # nearest patterns used for variance-based noise estimation
_RETRIEVAL_BLEND:     float = 0.85   # weight on the retrieval signal in the final blend (1 - this → geometry)
_DISAMBIG_WEIGHT:     float = 6.0    # strength of the cluster-disambiguation boost
_PFU_WEIGHT:          float = 1.5    # strength of the PFU-direction amplification


class Engine(Adapter):
    """
    Geometry-aware dual-mode precision agent for PCAM.

    The heavy lifting happens in ``__init__``:  for each stored pattern we
    locate its true attractor equilibrium, evaluate the Hessian there, and
    run a three-candidate Adam tournament to find the diagonal π that best
    isotropises the local curvature.  At inference time, ``predict_precision``
    is a fast O(KN) routing step that either returns a cached geometric π or
    assembles a retrieval π from statistical signals.

    Parameters
    ----------
    stored_patterns : array-like, shape (K, N)
        The K unit-norm patterns already loaded into the PCAM network.
    model_params : dict
        Frozen system parameters forwarded by the evaluation harness.
        Relevant keys: ``beta`` (inverse temperature), ``eta`` (retrieval gain),
        ``R`` (structured operator).  All others are passed directly to PCAMModel.
    """

    def __init__(self, stored_patterns, model_params: dict) -> None:
        # ── Store patterns and extract key hyperparameters ──────────────────
        self.X = np.asarray(stored_patterns, dtype=float)   # (K, N) pattern matrix
        self.K, self.N = self.X.shape
        self.beta = float(model_params.get("beta", 8.0))    # softmax inverse temperature
        self.eta  = float(model_params.get("eta",  0.5))    # retrieval gain (η)

        # ── Instantiate the frozen PCAM model ───────────────────────────────
        # PCAMModel provides: energy, gradient, Hessian, dynamics, equilibrium-finding.
        self.model = PCAMModel(
            self.X,
            model_params.get("R", None),
            eta=self.eta,
            beta=self.beta,
        )

        # ── Precompute true attractor equilibria for all K patterns ─────────
        # Equilibria satisfy ∇E(a*) = 0; they sit near η·R⁻¹·xᵢ, not at xᵢ
        # itself (paper Lemma E3).  We need a* rather than xᵢ because the
        # Hessian must be evaluated at the fixed-point that the dynamics converge to.
        self.equilibria = [self.model.find_equilibrium(self.X[i]) for i in range(self.K)]

        # ── Precompute isotropising precision vectors ────────────────────────
        # One π per stored pattern; shape (K, N).  These are used directly in
        # anisotropy mode and as a geometric prior blended into retrieval mode.
        self.pi_geom = self._precompute_pis()

        # ── Dual-mode cosine threshold ───────────────────────────────────────
        self.threshold = _DUAL_MODE_THRESHOLD

    # ==========================================================================
    #   GEOMETRY — ANISOTROPY-MODE HELPERS
    # ==========================================================================

    def _ruiz(self, H: np.ndarray, n_iter: int = 40) -> np.ndarray:
        """
        Ruiz (2001) symmetric row/column L₂-norm equilibration.

        Iteratively rescales rows and columns of H so that all row norms equal 1.
        The accumulated diagonal scaling ``d`` satisfies:

            D H D  ≈  A  with  ||row_i(A)||₂ = 1  ∀ i

        Returning ``d²`` as a precision initialisation balances the gradient
        magnitudes across dimensions and provides a near-optimal starting point
        for the Adam isotropisation loop.

        Parameters
        ----------
        H       : (N, N) symmetric positive-definite Hessian at a*.
        n_iter  : maximum equilibration iterations (converges in < 10 in practice).

        Returns
        -------
        pi : (N,) precision vector with mean = 1, clipped to [0.1, 10.0].
        """
        N = H.shape[0]
        d = np.ones(N)       # accumulated diagonal scaling factors
        A = H.copy()

        for _ in range(n_iter):
            # Row L₂-norms of the current scaled matrix
            row_norms = np.sqrt(np.sum(A**2, axis=1))
            # Scale factor: s_i = 1 / sqrt(||row_i||₂)
            s = 1.0 / np.sqrt(np.maximum(row_norms, 1e-12))
            # Apply symmetric rescaling: A ← D_s A D_s, symmetrised for stability
            A = (s[:, None] * A) * s[None, :]
            A = 0.5 * (A + A.T)
            d *= s   # accumulate the total scaling

            # Convergence: all row norms are within 1e-9 of 1.0
            if np.max(np.abs(np.sqrt(np.sum(A**2, axis=1)) - 1.0)) < 1e-9:
                break

        # d² is a positive diagonal precision; mean-normalise so the harness
        # constraint mean(π) = 1 is satisfied before clipping.
        pi = d**2
        pi /= pi.mean()
        return np.clip(pi, 0.1, 10.0)

    def _make_inits(
        self, H: np.ndarray, evals: np.ndarray, evecs: np.ndarray
    ) -> list[np.ndarray]:
        """
        Generate three candidate initialisations for the Adam isotropisation loop.

        All three are expressed in log-π space and mean-centred (so exp(log_pi)
        already satisfies mean(π) ≈ 1 before the Adam update).

        Init 1 — diag(H⁻¹)
            The exact Jacobi preconditioner.  Dimensions with small curvature
            (small Hessian diagonal) get boosted; stiff dimensions are damped.
            This is the theoretically optimal diagonal preconditioner.

        Init 2 — bottom-k eigenvector boost  (LwPF-inspired)
            Weight the bottom 25% of eigenvectors (weakest modes, smallest λ)
            by 1/λ.  Each dimension k receives   Σⱼ∈weak  Qkj² / λⱼ   as its
            precision, amplifying directions that converge slowest.

        Init 3 — Ruiz equilibration
            Near-optimal row-norm balance (see ``_ruiz``).  Provides an
            independently motivated starting point and guards against degenerate
            cases where the eigenstructure is uninformative.

        Parameters
        ----------
        H      : (N, N) symmetrised Hessian.
        evals  : (N,) eigenvalues from np.linalg.eigh(H), ascending.
        evecs  : (N, N) corresponding eigenvectors (columns).

        Returns
        -------
        List of three (N,) log-π vectors, each mean-centred.
        """
        # Guard against numerically negative eigenvalues due to floating point
        safe = np.maximum(evals, 1e-10)
        # Indices of genuine positive eigenvalues
        pos = np.where(evals > 1e-10)[0]

        # ── Init 1: diag(H⁻¹) via eigendecomposition ────────────────────────
        # diag(H⁻¹)_k = Σⱼ  Qkj² / λⱼ   (standard matrix-inverse formula)
        dHinv = np.sum(evecs**2 / safe[None, :], axis=1)
        log1  = np.log(np.maximum(dHinv, 1e-12))
        log1 -= log1.mean()   # mean-centre in log-space

        # ── Init 2: bottom-k eigenvector boost ──────────────────────────────
        # Focus on the bottom 25% of eigenvectors (hardest modes to converge)
        n_weak     = max(1, len(pos) // 4)
        weak_evals = safe[pos[:n_weak]]                       # (n_weak,) smallest eigenvalues
        weak_evecs = evecs[:, pos[:n_weak]]                   # (N, n_weak) corresponding eigenvectors
        # Each dimension k contributes:  p2_k = Σⱼ  Qkj² / λⱼ  over weak modes
        p2 = np.sum(weak_evecs**2 / weak_evals[None, :], axis=1)
        p2 = np.maximum(p2, 1e-8)
        p2 /= p2.mean()
        log2  = np.log(p2)
        log2 -= log2.mean()

        # ── Init 3: Ruiz equilibration ───────────────────────────────────────
        log3  = np.log(np.clip(self._ruiz(H), 1e-12, None))
        log3 -= log3.mean()

        return [log1, log2, log3]

    def _adam_refine(
        self,
        H: np.ndarray,
        log_pi_init: np.ndarray,
        n_iter: int = _ADAM_N_ITER,
        lr: float = _ADAM_LR,
    ) -> tuple[float, np.ndarray]:
        """
        Minimise log(cond(Π^½ H Π^½)) over diagonal π using Adam.

        Objective
        ---------
        We want Π^½ H Π^½ to have eigenvalues as equal as possible.
        Equivalently we minimise log(λ_max / λ_min) of S = Π^½ H Π^½.

        Gradient (in log-π space)
        -------------------------
        The gradient of log(cond(S)) w.r.t. log(πₖ) is:
            ∂ log(cond) / ∂ log(πₖ)  =  v_max,k² − v_min,k²
        where v_max, v_min are the eigenvectors of S for the largest and
        smallest eigenvalues.  This is the Stein identity for diagonal scaling.
        The gradient is mean-centred to preserve the constraint Σ log(πₖ) = const.

        Adam hyper-parameters follow the defaults from Kingma & Ba (2015):
            β₁ = 0.9, β₂ = 0.999, ε = 1e-8.

        Parameters
        ----------
        H            : (N, N) symmetric PSD Hessian.
        log_pi_init  : (N,) starting point in log-π space.
        n_iter       : maximum Adam iterations.
        lr           : learning rate.

        Returns
        -------
        best_cond : float — lowest condition number achieved during the run.
        best_log  : (N,) log-π vector that achieved best_cond.
        """
        log_pi    = log_pi_init.copy()
        best_cond = np.inf
        best_log  = log_pi.copy()

        # Adam first and second moment estimates
        m = np.zeros(self.N)
        v = np.zeros(self.N)
        b1, b2, eps = 0.9, 0.999, 1e-8   # standard Adam hyper-parameters

        for it in range(1, n_iter + 1):
            # ── Forward: compute S = Π^½ H Π^½ and its spectrum ─────────────
            pi = np.exp(np.clip(log_pi, -_LOG_PI_CLIP, _LOG_PI_CLIP))
            pi /= pi.mean()                # enforce mean(π) = 1
            ps = np.sqrt(pi)               # element-wise square root of π
            S  = (ps[:, None] * H) * ps[None, :]
            S  = 0.5 * (S + S.T)          # symmetrise to suppress floating-point drift
            ev, evec = np.linalg.eigh(S)  # ascending eigenvalues + eigenvectors

            # Only consider strictly positive eigenvalues (numerical PD guard)
            pos_mask = ev > 1e-10
            if pos_mask.sum() < 2:
                break   # degenerate Hessian; keep best result so far
            idx  = np.where(pos_mask)[0]
            cond = ev[idx[-1]] / ev[idx[0]]   # condition number = λ_max / λ_min

            # Track the best-seen solution across all iterations
            if cond < best_cond:
                best_cond = cond
                best_log  = log_pi.copy()

            # Early-stop if the precision matrix already isotropises the Hessian well
            if cond < 1.02:
                break

            # ── Gradient: ∂log(cond)/∂log(π) = v_max² − v_min² ─────────────
            grad  = evec[:, idx[-1]]**2 - evec[:, idx[0]]**2
            grad -= grad.mean()   # mean-centre to stay on the constraint manifold

            # ── Adam update ──────────────────────────────────────────────────
            m  = b1 * m + (1 - b1) * grad
            v  = b2 * v + (1 - b2) * grad**2
            mh = m / (1 - b1**it)   # bias-corrected first moment
            vh = v / (1 - b2**it)   # bias-corrected second moment

            log_pi -= lr * mh / (np.sqrt(vh) + eps)
            log_pi -= log_pi.mean()                           # re-centre after each step
            log_pi  = np.clip(log_pi, -_LOG_PI_CLIP, _LOG_PI_CLIP)

        return best_cond, best_log

    def _isotropise(self, H: np.ndarray) -> np.ndarray:
        """
        Tournament: find the π that best isotropises H using 3 inits × Adam.

        For each of the three candidate initialisations produced by
        ``_make_inits``, we run Adam and track the best condition number.
        The π corresponding to the winning run is returned.

        Returning ones (π = I, identity) is a safe fallback for degenerate
        Hessians where fewer than two positive eigenvalues exist.

        Parameters
        ----------
        H : (N, N) Hessian, will be symmetrised internally.

        Returns
        -------
        pi : (N,) precision vector, clipped to [0.1, 10.0] with mean = 1.
        """
        # Symmetrise to guard against floating-point asymmetry in the Hessian
        H = 0.5 * (H + H.T)
        evals, evecs = np.linalg.eigh(H)

        # Safety: need at least 2 positive eigenvalues to define a condition number
        if (evals > 1e-10).sum() < 2:
            return np.ones(self.N)

        best_cond = np.inf
        best_pi   = np.ones(self.N)   # fallback: identity precision

        # Run Adam from each of the three candidate initialisations
        for init in self._make_inits(H, evals, evecs):
            cond, log_pi = self._adam_refine(H, init)
            if cond < best_cond:
                best_cond = cond
                # Convert from log-space; clip and re-normalise to [0.1, 10] with mean = 1
                pi      = np.exp(log_pi)
                pi      = np.clip(pi, 0.1, 10.0)
                pi     /= pi.mean()
                best_pi = pi

        return best_pi

    def _precompute_pis(self) -> np.ndarray:
        """
        Precompute one isotropising π per stored pattern.

        For each pattern xᵢ, we evaluate H at its true attractor equilibrium
        a*ᵢ (already stored in ``self.equilibria``) and call ``_isotropise``.

        This runs once during ``__init__`` and caches the result in
        ``self.pi_geom`` of shape (K, N).  Inference-time access is O(1).
        """
        pis = []
        for i in range(self.K):
            # Symmetrise the Hessian before passing to avoid any minor asymmetry
            H = self.model.hessian(self.equilibria[i])
            H = 0.5 * (H + H.T)
            pis.append(self._isotropise(H))
        return np.array(pis)   # (K, N)

    # ==========================================================================
    #   INFERENCE — DUAL-MODE PRECISION PREDICTION
    # ==========================================================================

    def predict_precision(self, corrupted_query: np.ndarray) -> np.ndarray:
        """
        Predict the optimal diagonal precision vector π for a corrupted query.

        Routing decision
        ----------------
        max_i cos(q, xᵢ) ≥ threshold  →  Anisotropy mode
        max_i cos(q, xᵢ) <  threshold  →  Retrieval mode

        Anisotropy mode
        ---------------
        The query is lightly corrupted; we know with high confidence which
        stored pattern it belongs to.  Return the precomputed isotropising π
        for that pattern.  This minimises cond(Π^½ H Π^½) at the true
        attractor and maximises uniformity of convergence rates.

        Retrieval mode
        --------------
        The query is heavily corrupted; we must infer the target from
        statistical signals.  Four signals are combined:
          1. PFU weighted direction (Ota et al. 2023): suppresses below-median
             pattern activations, giving a centroid of the reliably activated set.
          2. Variance-based noise suppression: down-weights dimensions that show
             high variance or deviation across the 5 nearest patterns.
          3. Cluster-disambiguation boost: boosts precision along the hyperplane
             separating the top-2 candidate patterns, proportional to ambiguity.
          4. PFU-direction amplification: further boosts precision along the
             PFU-selected effective pattern direction.
        Finally, an 85 / 15 blend with the geometric prior of the nearest
        pattern ensures the retrieval π stays geometrically grounded.

        Output
        ------
        The returned vector is clipped to (0.1, ∞) and mean-normalised.
        The evaluation system additionally clips to [pi_min, pi_max] and
        projects onto { π : mean(π) = 1 } via fixed-point iteration.

        Parameters
        ----------
        corrupted_query : (N,) noisy input vector.

        Returns
        -------
        pi : (N,) positive precision weights, mean ≈ 1.
        """
        q = np.asarray(corrupted_query, dtype=float)

        # ── Routing: compute cosine similarity to all stored patterns ─────────
        # X @ q gives dot products; patterns are unit-norm so this equals cos(q, xᵢ).
        cosines  = self.X @ q
        best_idx = int(np.argmax(cosines))

        # ── ANISOTROPY MODE ───────────────────────────────────────────────────
        if cosines[best_idx] >= self.threshold:
            # High cosine → light corruption → return cached isotropising π.
            pi = self.pi_geom[best_idx].copy()

        # ── RETRIEVAL MODE ────────────────────────────────────────────────────
        else:
            # ── Step 1: Partial Forgetting Unit (Ota et al. 2023) ────────────
            # Scale cosines by β to mirror the network's softmax temperature,
            # then apply the PFU median threshold: zero out patterns whose
            # activation falls below the median ("forgotten" patterns).
            raw_scores = self.beta * cosines
            median     = np.median(raw_scores)
            chi        = (raw_scores >= median).astype(float)   # binary above-median mask

            # Stable softmax over all K patterns (subtract max to prevent overflow)
            s_all  = np.exp(raw_scores - raw_scores.max())
            s_all /= s_all.sum()

            # PFU-masked softmax: zero out below-median, renormalise the rest
            s_pfu  = chi * s_all
            s_norm = s_pfu.sum()
            if s_norm > 1e-8:
                s_pfu /= s_norm          # renormalise surviving activations
            else:
                s_pfu = s_all            # fallback: use full softmax if all are zeroed

            # PFU direction: softmax-weighted centroid of the surviving patterns
            pfu_dir  = s_pfu @ self.X   # (N,) — points toward the "average surviving pattern"
            pfu_norm = np.linalg.norm(pfu_dir)
            if pfu_norm > 1e-8:
                pfu_dir /= pfu_norm     # unit-normalise for stable weighting below

            # ── Step 2: Variance-based noise suppression ──────────────────────
            # Identify the 5 nearest patterns to the corrupted query by L2 distance.
            # Dimensions that vary widely across neighbours are likely corrupted or
            # masked; we down-weight them by giving them lower precision.
            dists  = np.linalg.norm(self.X - q, axis=1)   # (K,) L2 distances
            nn_idx = np.argpartition(dists, _N_NEIGHBOURS)[:_N_NEIGHBOURS]
            nb     = self.X[nn_idx]                        # (5, N) neighbour patterns

            # Per-dimension noise proxy: variance + half the mean deviation from query
            score = np.var(nb, axis=0) + 0.5 * np.abs(q - nb.mean(axis=0))
            # Z-score to normalise across dimensions; add small ε to prevent division by zero
            z     = (score - score.mean()) / (score.std() + 1e-6)
            # Linear mapping: noisy dims (high z) → lower π; clean dims → higher π
            pi    = 1.0 - 0.25 * z

            # ── Step 3: Cluster disambiguation boost ──────────────────────────
            # When the top-2 candidates are competitive, the dynamics risk
            # converging to the wrong attractor.  Boost precision along the unit
            # vector d pointing from the second-best to the best pattern, scaled
            # by the softmax confusion ratio (how competitive the second-best is).
            s_idx = np.argsort(cosines)[::-1]    # descending order of similarity
            sec   = int(s_idx[1])                # index of the second-best pattern
            d     = self.X[best_idx] - self.X[sec]
            d_norm = np.linalg.norm(d)
            if d_norm > 1e-8:
                d  /= d_norm                                        # unit separating direction
                confusion = s_all[sec] / (s_all[best_idx] + 1e-12) # ∈ (0, 1]; higher → more ambiguous
                pi += _DISAMBIG_WEIGHT * confusion * d**2           # boost precision along d per-dim

            # ── Step 4: PFU-direction amplification ───────────────────────────
            # Boost precision along the PFU-selected effective pattern direction.
            # This reinforces convergence toward the set of reliably activated patterns.
            pi += _PFU_WEIGHT * pfu_dir**2

            # ── Step 5: Geometry nudge — blend with the isotropising prior ────
            # An 85 / 15 mix brings in the Hessian-based geometric signal even in
            # retrieval mode, improving anisotropy without compromising retrieval.
            pi = _RETRIEVAL_BLEND * pi + (1.0 - _RETRIEVAL_BLEND) * self.pi_geom[best_idx]

        # ── Final normalisation (both modes) ─────────────────────────────────
        # Clip to the harness lower bound and mean-normalise so the evaluation
        # system's fixed-point projection starts from a feasible point.
        pi = np.maximum(pi, 0.1)
        pi /= pi.mean()
        return pi