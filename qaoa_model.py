import numpy as np
import pennylane as qml


# =============================================================================
# Graph generation utilities
# =============================================================================


def _cycle_edges(n):
    """Return edges of a cycle graph on n vertices."""
    return [(i, (i + 1) % n) for i in range(n)]


def _grid_edges(nx, ny):
    """Return edges of an nx x ny grid graph."""
    edges = []
    for y in range(ny):
        for x in range(nx):
            idx = y * nx + x
            if x + 1 < nx:
                edges.append((idx, idx + 1))
            if y + 1 < ny:
                edges.append((idx, idx + nx))
    return edges


def _random_regular_edges(n, d, seed=42):
    """Return edges of a random d-regular graph on n vertices.

    Uses the pairing model: create d*n half-edges, shuffle, pair up.
    Retries on self-loops or multi-edges.  Requires n*d to be even.
    """
    rng = np.random.default_rng(seed)
    if (n * d) % 2 != 0:
        raise ValueError(f"n*d must be even, got n={n}, d={d}")

    for _ in range(1000):
        stubs = []
        for v in range(n):
            stubs.extend([v] * d)
        rng.shuffle(stubs)

        edges = set()
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v:
                ok = False
                break
            edge = (min(u, v), max(u, v))
            if edge in edges:
                ok = False
                break
            edges.add(edge)
        if ok:
            return sorted(edges)

    raise RuntimeError(
        f"Failed to generate {d}-regular graph on {n} vertices after 1000 attempts"
    )


# =============================================================================
# QAOA MaxCut model
# =============================================================================


class QAOAMaxCutModel:
    """
    QAOA for MaxCut on an arbitrary graph.

    Cost Hamiltonian:  C = Σ_{(i,j)∈E} (I - Z_i Z_j) / 2
    Mixer Hamiltonian: B = Σ_i X_i

    Circuit (p layers):
        1. H on all qubits
        2. For k = 1..p:
           a. Problem unitary exp(-i γ_k C):  CNOT-Rz-CNOT per edge
           b. Mixer unitary  exp(-i β_k B):   Rx per qubit
    """

    def __init__(self, n_qubits, edges, gammas, betas, graph_label="custom"):
        self.n_qubits = n_qubits
        self.edges = edges
        self.gammas = list(gammas)
        self.betas = list(betas)
        self.p = len(self.gammas)
        self.graph_label = graph_label
        assert len(self.gammas) == len(self.betas), "gammas and betas must have same length"

    def hamiltonian(self):
        """MaxCut cost Hamiltonian: C = Σ (I - Z_i Z_j) / 2."""
        coeffs = []
        ops = []
        coeffs.append(len(self.edges) / 2)
        ops.append(qml.Identity(0))
        for i, j in self.edges:
            coeffs.append(-0.5)
            ops.append(qml.Z(i) @ qml.Z(j))
        return qml.Hamiltonian(coeffs, ops)

    def domain_wall_bitstring(self):
        """All-zeros (QAOA starts from |+>^n; Hadamards are in circuit ops)."""
        return "0" * self.n_qubits

    def build_circuit_ops(self):
        """Return PennyLane ops for the full QAOA circuit."""
        ops = []
        # Register all wires
        for w in range(self.n_qubits):
            ops.append(qml.Identity(w))
        # |+>^n
        for q in range(self.n_qubits):
            ops.append(qml.Hadamard(q))
        # QAOA layers
        for k in range(self.p):
            # Problem unitary: exp(-i γ C)
            # Per edge: exp(+i γ/2 ZZ) = CNOT Rz(-γ) CNOT
            for i, j in self.edges:
                ops.append(qml.CNOT(wires=[i, j]))
                ops.append(qml.RZ(-self.gammas[k], wires=j))
                ops.append(qml.CNOT(wires=[i, j]))
            # Mixer: exp(-i β B) = Π Rx(2β)
            for q in range(self.n_qubits):
                ops.append(qml.RX(2 * self.betas[k], wires=q))
        return ops

    def build_observables(self, obs_type):
        """Build labelled observables.

        Args:
            obs_type: 'z' per-qubit, 'zz' per-edge ZZ, 'cost' total MaxCut.
        """
        if obs_type == "z":
            return [(f"Z_{i}", qml.Z(i)) for i in range(self.n_qubits)]
        elif obs_type == "zz":
            return [
                (f"ZZ_{i}_{j}", qml.Z(i) @ qml.Z(j))
                for i, j in self.edges
            ]
        elif obs_type == "cost":
            return [("MaxCut", self.hamiltonian())]
        raise ValueError(f"Unknown obs_type: {obs_type}")

    def exact_maxcut_value(self):
        """Brute-force exact MaxCut (feasible up to ~20 qubits)."""
        if self.n_qubits > 20:
            return None
        best = 0
        for bits in range(2 ** self.n_qubits):
            cut = sum(
                1 for i, j in self.edges
                if ((bits >> i) & 1) != ((bits >> j) & 1)
            )
            best = max(best, cut)
        return best

    def description(self):
        return (f"QAOA MaxCut p={self.p}, {self.n_qubits} qubits, "
                f"{len(self.edges)} edges ({self.graph_label})")
