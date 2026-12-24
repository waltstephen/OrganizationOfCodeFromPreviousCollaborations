"""Label causal-graph utilities.

Convention: matrices are indexed [i, j] = strength of the edge l_j -> l_i (parent j, child i),
matching the causal strength w_ij ("influence of label l_j on label l_i").
"""
import numpy as np
import torch


def label_frequencies(Y):
    """Relative training frequency of each label. Y: (n, L) {0,1}."""
    return Y.mean(0)


def rare_label_mask(freq, frac):
    """L_rare: the bottom `frac` of labels by training frequency (stable tie-break by label index)."""
    L = len(freq)
    k = int(np.ceil(frac * L))
    order = np.argsort(freq, kind="stable")
    rare = np.zeros(L, bool)
    rare[order[:k]] = True
    return rare


def cooccurrence_prior(Y):
    """f_co-occur(i, j) = P(l_i | l_j) estimated on the training labels (diagonal zeroed)."""
    Y = Y.astype(np.float64)
    C = Y.T @ Y
    cnt = np.diag(C).copy()
    f = C / np.maximum(cnt[None, :], 1.0)
    np.fill_diagonal(f, 0.0)
    return f


def semantic_prior(descriptions, model_name="sentence-transformers/all-mpnet-base-v2", device="cpu"):
    """f_semantic(i, j) = max(0, cos(e_i, e_j)) of sentence embeddings of the label descriptions."""
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(model_name, device=device)
    E = enc.encode(list(descriptions), normalize_embeddings=True, convert_to_numpy=True)
    S = np.clip(E @ E.T, 0.0, 1.0)
    np.fill_diagonal(S, 0.0)
    return S


def ideal_weights(f_co, f_sem, gamma):
    """w~_ij = gamma * f_co-occur(i, j) + (1 - gamma) * f_semantic(i, j)."""
    w = gamma * f_co + (1.0 - gamma) * f_sem
    np.fill_diagonal(w, 0.0)
    return w


def psi_matrix(rare, eta):
    """Psi(eta) = eta ** I_rare(i, j), I_rare(i, j) = 1(l_i in L_rare or l_j in L_rare)."""
    I = rare[:, None] | rare[None, :]
    return np.where(I, eta, 1.0)


def build_edges(w_eff, top_k, percentile):
    """Edge set E: l_j -> l_i if w_ij is among the top-K outgoing strengths of l_j,
    or if w_ij exceeds the given percentile of all positive off-diagonal weights."""
    L = w_eff.shape[0]
    w = w_eff.copy()
    np.fill_diagonal(w, -np.inf)
    E = np.zeros((L, L), bool)
    for j in range(L):
        col = w[:, j]
        for i in np.argsort(-col)[:top_k]:
            if col[i] > 0:
                E[i, j] = True
    pos = w[np.isfinite(w) & (w > 0)]
    if len(pos):
        E |= w > np.quantile(pos, percentile)
    np.fill_diagonal(E, False)
    return E


def partition_labels(E, w_eff, n_players, seed=0):
    """Causal subgraph partitioning: split L into N disjoint causal subgraphs.

    The undirected causal graph (edge weight = strongest of the two directed edges in E) is partitioned by
    normalised-cut spectral clustering, i.e. into N subgraphs that keep as much causal edge mass inside and
    cut as little as possible. (Cutting a maximum spanning forest at its N-1 weakest edges peels off only
    singleton labels -- e.g. 15/2/1/1/1 on 20NG -- which is why the partition is done spectrally.)
    Returns owner: (L,) int, owner[i] = player of label i (players sorted by size).
    """
    from sklearn.cluster import SpectralClustering
    L = E.shape[0]
    n_players = min(n_players, L)
    U = np.maximum(np.where(E, w_eff, 0.0), np.where(E.T, w_eff.T, 0.0))
    if n_players == 1:
        return np.zeros(L, int)
    lab = SpectralClustering(n_clusters=n_players, affinity="precomputed", assign_labels="cluster_qr",
                             random_state=seed).fit_predict(U + 1e-6 * (1 - np.eye(L)))
    comps = sorted((np.where(lab == c)[0].tolist() for c in np.unique(lab)), key=lambda c: (-len(c), c[0]))
    owner = np.zeros(L, int)
    for k, c in enumerate(comps):
        owner[c] = k
    return owner


def connected_within(E, owner):
    """Number of weakly connected components of each player's causal subgraph G_k = (L_k, E_k)."""
    from scipy.sparse.csgraph import connected_components
    out = []
    for k in range(owner.max() + 1):
        idx = np.where(owner == k)[0]
        sub = E[np.ix_(idx, idx)]
        out.append(int(connected_components(sub | sub.T, directed=False)[0]))
    return out


def player_masks(E, owner, n_players):
    """Causal masks M_k: m_ij^(k) = 1 iff (l_j -> l_i) in E and {l_i, l_j} subset of L_k."""
    M = np.zeros((n_players, *E.shape), np.float32)
    for k in range(n_players):
        inside = owner == k
        M[k] = E & inside[:, None] & inside[None, :]
    return torch.from_numpy(M)
