# SPDX-FileCopyrightText: 2025-2026 Qoro Quantum Ltd <divi@qoroquantum.de>
#
# SPDX-License-Identifier: Apache-2.0

"""
QAOA MaxCut with QuEPP Error Mitigation
========================================

Demonstrates Divi's QuEPP error mitigation on QAOA MaxCut circuits —
a shallow-circuit use case where QuEPP can effectively mitigate errors.

Unlike Trotterized Fermi-Hubbard evolution (deep circuits), QAOA at p=1-5
layers produces O(p·|E|) two-qubit gates, well within QuEPP's reach.

Pipeline:
    1. Classical reference — ``MaestroSimulator`` provides exact expectation values.
    2. QPU (raw) — ``CircuitPipeline`` with ``QoroService`` sends QAOA circuits
       to the target backend.
    3. QPU + QuEPP — Same backend, but pipeline includes ``QEMStage``
       with ``QuEPP`` for error mitigation.

Usage:
    python qaoa_maxcut_quepp.py                                          # 12-qubit cycle, p=1
    python qaoa_maxcut_quepp.py --graph cycle --n-qubits 16 --p-layers 2 # cycle, p=2
    python qaoa_maxcut_quepp.py --graph random-regular --n-qubits 20     # 3-regular, p=1
    python qaoa_maxcut_quepp.py --graph grid --nx 4 --ny 3               # 4x3 grid
    python qaoa_maxcut_quepp.py --obs cost                               # total MaxCut cost
    python qaoa_maxcut_quepp.py --backend maestro                        # local simulator
    python qaoa_maxcut_quepp.py --dry-run                                # show circuit stats
"""

import argparse
import time

import numpy as np
import pennylane as qml
from rich.console import Console
from rich.table import Table

from divi.backends import JobConfig, MaestroSimulator, QoroService
from divi.circuits import MetaCircuit
from divi.circuits.quepp import QuEPP
from divi.pipeline import CircuitPipeline, PipelineEnv
from divi.pipeline.stages import (
    CircuitSpecStage,
    MeasurementStage,
    PauliTwirlStage,
    QEMStage,
)
from qaoa_model import (
    QAOAMaxCutModel,
    _cycle_edges,
    _grid_edges,
    _random_regular_edges,
)

console = Console()

# Known-good QAOA parameters for 3-regular graphs (Farhi et al. 2014)
DEFAULT_PARAMS = {
    1: {"gammas": [0.6155], "betas": [0.3927]},
    2: {"gammas": [0.4116, 0.7483], "betas": [0.5253, 0.2627]},
    3: {"gammas": [0.3590, 0.5837, 0.8150], "betas": [0.5890, 0.3947, 0.1974]},
}


# =============================================================================
# GRAPH & MODEL FACTORY
# =============================================================================


def create_graph(args):
    """Build graph edges and metadata from CLI arguments."""
    match args.graph:
        case "cycle":
            n = args.n_qubits
            edges = _cycle_edges(n)
            label = f"cycle-{n}"
        case "grid":
            n = args.nx * args.ny
            edges = _grid_edges(args.nx, args.ny)
            label = f"grid-{args.nx}x{args.ny}"
        case "random-regular":
            n = args.n_qubits
            edges = _random_regular_edges(n, args.degree, seed=args.seed)
            label = f"random-{args.degree}reg-{n}-s{args.seed}"
    return n, edges, label


def create_model(args):
    """Instantiate a QAOAMaxCutModel from CLI arguments."""
    n_qubits, edges, label = create_graph(args)

    p = args.p_layers
    if args.gamma is not None:
        gammas = args.gamma
    elif p in DEFAULT_PARAMS:
        gammas = DEFAULT_PARAMS[p]["gammas"]
    else:
        gammas = [0.6] * p

    if args.beta is not None:
        betas = args.beta
    elif p in DEFAULT_PARAMS:
        betas = DEFAULT_PARAMS[p]["betas"]
    else:
        betas = [0.4] * p

    assert len(gammas) == p, f"Expected {p} gamma values, got {len(gammas)}"
    assert len(betas) == p, f"Expected {p} beta values, got {len(betas)}"

    return QAOAMaxCutModel(n_qubits, edges, gammas, betas, graph_label=label)


# =============================================================================
# BACKEND FACTORY
# =============================================================================


def make_backend(backend_mode: str, shots: int):
    """Create a backend for the chosen target."""
    match backend_mode:
        case "hardware":
            return QoroService(job_config=JobConfig(qpu_system="superconducting_qpus", shots=shots, use_circuit_packing=False))
        case "sim":
            return QoroService(job_config=JobConfig(simulator_cluster="qoro_maestro", shots=shots))
        case "maestro":
            return MaestroSimulator(shots=shots)


# =============================================================================
# CIRCUIT CONSTRUCTION
# =============================================================================


def build_metas(model, observables) -> list[MetaCircuit]:
    """Build one MetaCircuit per observable from QAOA circuit ops.

    Unlike the Fermi-Hubbard pipeline, this builds PennyLane tapes directly
    without TimeEvolution — QAOA has a fixed structure that doesn't need
    Hamiltonian trotterization.
    """
    circuit_ops = model.build_circuit_ops()
    metas = []
    for label, obs in observables:
        tape = qml.tape.QuantumScript(
            ops=list(circuit_ops),
            measurements=[qml.expval(obs)],
        )
        metas.append(MetaCircuit(
            source_circuit=tape, symbols=np.array([], dtype=object)
        ))
    return metas


# =============================================================================
# MAIN
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="QAOA MaxCut + QuEPP Error Mitigation"
    )
    parser.add_argument(
        "--graph", choices=["cycle", "grid", "random-regular"], default="cycle",
        help="Graph type (default: cycle)",
    )
    parser.add_argument("--n-qubits", type=int, default=12, help="Number of qubits / graph vertices")
    parser.add_argument("--nx", type=int, default=4, help="Grid width (for --graph grid)")
    parser.add_argument("--ny", type=int, default=3, help="Grid height (for --graph grid)")
    parser.add_argument("--degree", type=int, default=3, help="Degree for random-regular graph")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for graph generation")
    parser.add_argument("--p-layers", type=int, default=1, help="Number of QAOA layers (p)")
    parser.add_argument("--gamma", type=float, nargs="+", default=None, help="Gamma parameters (one per layer)")
    parser.add_argument("--beta", type=float, nargs="+", default=None, help="Beta parameters (one per layer)")
    parser.add_argument("--shots", type=int, default=20_000, help="Shots per circuit")
    parser.add_argument(
        "--obs", choices=["z", "zz", "cost"], default="zz",
        help="Observable type: 'z' per-qubit, 'zz' per-edge ZZ, 'cost' total MaxCut cost",
    )
    parser.add_argument(
        "--backend", choices=["hardware", "sim", "maestro"], default="sim",
        help="'hardware' for QPU, 'sim' for Qoro simulator cluster, 'maestro' for local MaestroSimulator",
    )
    parser.add_argument("--no-quepp", action="store_true", help="Skip QuEPP phase")
    parser.add_argument("--dry-run", action="store_true", help="Show circuit stats without executing")
    args = parser.parse_args()

    model = create_model(args)
    observables = model.build_observables(args.obs)
    n_obs = len(observables)

    backend_labels = {"hardware": "QPU", "sim": "Qoro Sim Cluster", "maestro": "MaestroSimulator (local)"}
    backend_label = backend_labels[args.backend]
    obs_labels = {"z": "Z_i", "zz": "Z_i Z_j", "cost": "MaxCut cost"}
    obs_label = obs_labels[args.obs]

    console.print(f"\n[bold cyan]{'=' * 65}[/bold cyan]")
    console.print("[bold cyan]  QAOA MaxCut + QuEPP Error Mitigation[/bold cyan]")
    console.print(f"[bold cyan]{'=' * 65}[/bold cyan]")
    console.print(
        f"  Model: {model.description()}\n"
        f"  Graph: {model.graph_label} ({len(model.edges)} edges)\n"
        f"  Params: gamma={model.gammas}, beta={model.betas}\n"
        f"  Observables: {n_obs} x {obs_label}\n"
        f"  Backend: {backend_label}"
    )

    exact_maxcut = model.exact_maxcut_value()
    if exact_maxcut is not None:
        console.print(f"  Exact MaxCut value: {exact_maxcut}")

    n_cnots = 2 * model.p * len(model.edges)
    console.print(f"  Circuit: {n_cnots} CNOTs ({model.p} layers x {len(model.edges)} edges x 2)")

    # -----------------------------------------------------------------
    # Dry run: show circuit stats and exit
    # -----------------------------------------------------------------
    if args.dry_run:
        metas = build_metas(model, observables)
        tape = metas[0].source_circuit
        n_gates = len([op for op in tape.operations if not isinstance(op, qml.Identity)])
        console.print(f"\n[bold]Dry run — circuit analysis:[/bold]")
        console.print(f"  Total gates (excl. Identity): {n_gates}")
        console.print(f"  CNOT gates: {n_cnots}")
        console.print(f"  Observables: {n_obs}")
        console.print(
            f"\n[dim]x {n_obs} observables = "
            f"{n_obs} x (circuits per observable) total QPU circuits[/dim]"
        )
        return

    # -----------------------------------------------------------------
    # Build MetaCircuits
    # -----------------------------------------------------------------
    metas = build_metas(model, observables)

    # Pipeline definitions
    base_pipeline = CircuitPipeline(
        stages=[CircuitSpecStage(), MeasurementStage()]
    )
    quepp_pipeline = CircuitPipeline(
        stages=[
            CircuitSpecStage(),
            MeasurementStage(),
            QEMStage(
                protocol=QuEPP(
                    sampling="exhaustive", truncation_order=3, n_twirls=10
                )
            ),
            PauliTwirlStage(n_twirls=10),
        ]
    )

    def run_batch(pipeline, backend, label):
        """Run all observables as a single batched pipeline call."""
        t0 = time.time()
        console.print(f"\n[bold]{label}...[/bold]")
        result = pipeline.run(metas, PipelineEnv(backend=backend))
        elapsed = time.time() - t0
        raw = next(iter(result.values()))
        vals = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        for i, (lbl, _) in enumerate(observables):
            console.print(f"  {lbl:>8s}: {float(vals[i]):+.4f}")
        console.print(f"  [dim]Completed in {elapsed:.1f}s[/dim]")
        return [float(v) for v in vals], elapsed

    # -----------------------------------------------------------------
    # Phase 1: Classical reference (MaestroSimulator)
    # -----------------------------------------------------------------
    exact_vals, exact_time = run_batch(
        base_pipeline,
        MaestroSimulator(shots=args.shots),
        "Phase 1: Classical reference (MaestroSimulator)",
    )

    # -----------------------------------------------------------------
    # Phase 2: QPU / Sim (raw, no error mitigation)
    # -----------------------------------------------------------------
    noisy_vals, noisy_time = run_batch(
        base_pipeline,
        make_backend(args.backend, args.shots),
        f"Phase 2: {backend_label} (raw)",
    )

    # -----------------------------------------------------------------
    # Phase 3: QPU / Sim + QuEPP error mitigation
    # -----------------------------------------------------------------
    if not args.no_quepp:
        quepp_vals, quepp_time = run_batch(
            quepp_pipeline,
            make_backend(args.backend, args.shots),
            f"Phase 3: {backend_label} + QuEPP",
        )

    # -----------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------
    exact_arr = np.array(exact_vals)
    noisy_arr = np.array(noisy_vals)

    noisy_mse = float(np.mean((noisy_arr - exact_arr) ** 2))
    noisy_mae = float(np.mean(np.abs(noisy_arr - exact_arr)))

    # Per-observable profile
    console.print(f"\n[bold]Observable Profile ({obs_label}):[/bold]")
    profile = Table(show_header=True)
    profile.add_column("Observable", justify="center")
    profile.add_column("Exact", justify="right")
    profile.add_column("Raw", justify="right")
    profile.add_column("Raw Err", justify="right")
    if not args.no_quepp:
        profile.add_column("QuEPP", justify="right")
        profile.add_column("QuEPP Err", justify="right")

    for i, (lbl, _) in enumerate(observables):
        n_err = abs(noisy_vals[i] - exact_vals[i])
        row = [lbl, f"{exact_vals[i]:+.4f}", f"{noisy_vals[i]:+.4f}", f"{n_err:.4f}"]
        if not args.no_quepp:
            q_err = abs(quepp_vals[i] - exact_vals[i])
            style = "green" if q_err < n_err else ("yellow" if q_err == n_err else "red")
            row.extend([f"{quepp_vals[i]:+.4f}", f"[{style}]{q_err:.4f}[/{style}]"])
        profile.add_row(*row)
    console.print(profile)

    # Aggregate metrics
    summary = Table(title=f"{model.description()} — {backend_label}")
    summary.add_column("Metric", style="bold")
    summary.add_column("Raw", justify="right")

    if not args.no_quepp:
        quepp_arr = np.array(quepp_vals)
        quepp_mse = float(np.mean((quepp_arr - exact_arr) ** 2))
        quepp_mae = float(np.mean(np.abs(quepp_arr - exact_arr)))
        mse_pct = (1 - quepp_mse / noisy_mse) * 100 if noisy_mse > 1e-12 else 0
        mae_pct = (1 - quepp_mae / noisy_mae) * 100 if noisy_mae > 1e-12 else 0

        summary.add_column("QuEPP", justify="right")
        summary.add_column("Improvement", justify="right")

        mse_s = "green" if quepp_mse < noisy_mse else "red"
        mae_s = "green" if quepp_mae < noisy_mae else "red"
        summary.add_row(
            "MSE", f"{noisy_mse:.6f}",
            f"[{mse_s}]{quepp_mse:.6f}[/{mse_s}]",
            f"[{mse_s}]{mse_pct:.0f}%[/{mse_s}]",
        )
        summary.add_row(
            "MAE", f"{noisy_mae:.6f}",
            f"[{mae_s}]{quepp_mae:.6f}[/{mae_s}]",
            f"[{mae_s}]{mae_pct:.0f}%[/{mae_s}]",
        )
    else:
        summary.add_row("MSE", f"{noisy_mse:.6f}")
        summary.add_row("MAE", f"{noisy_mae:.6f}")
    console.print(summary)

    # Approximation ratio (for cost observable with known MaxCut)
    if args.obs == "cost" and exact_maxcut is not None:
        console.print(f"\n[bold]Approximation Ratios:[/bold]")
        console.print(f"  Exact QAOA:  {exact_vals[0] / exact_maxcut:.4f}")
        console.print(f"  Raw:         {noisy_vals[0] / exact_maxcut:.4f}")
        if not args.no_quepp:
            console.print(f"  QuEPP:       {quepp_vals[0] / exact_maxcut:.4f}")

    timing = (
        f"\n[dim]Observables: {n_obs} | "
        f"Shots: {args.shots:,} | "
        f"Timing: exact {exact_time:.0f}s, raw {noisy_time:.0f}s"
    )
    if not args.no_quepp:
        timing += f", QuEPP {quepp_time:.0f}s"
    timing += "[/dim]"
    console.print(timing)


if __name__ == "__main__":
    main()
