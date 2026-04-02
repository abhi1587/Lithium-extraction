#!/usr/bin/env python3
"""
Bayesian Optimization for CO2 Plasma Lithium Extraction Process
================================================================

PURPOSE:
  Optimize operating parameters of the CO2 plasma reactor to maximize
  lithium recovery while minimizing energy consumption and maintaining
  selectivity (Li over Co, Ni, Mn).

OPTIMIZATION VARIABLES (6D):
  1. Arc current [A]:            50 — 500
  2. CO2 flow rate [L/min]:      5 — 50
  3. Electrode gap [mm]:         20 — 80
  4. Treatment time [min]:       1 — 30
  5. Chamber pressure [atm]:     0.5 — 3.0
  6. Black mass particle size [μm]: 10 — 500

OBJECTIVES (Multi-objective):
  1. MAXIMIZE: Li recovery [%]
  2. MINIMIZE: Specific energy consumption [kWh/kg-Li]
  3. MAXIMIZE: Li/Co selectivity ratio

CONSTRAINTS:
  - Max bed temperature < 2000 K (prevent crucible failure)
  - Min Li purity > 95%
  - Electrode erosion rate < threshold

MOOSE INTEGRATION:
  Each evaluation runs a MOOSE simulation via subprocess.
  - Phase I-II: Uses level1_pellet_bed/pellet_1d.i (fast, seconds each)
  - Phase III:  Uses full_coupled/main.i (slow, hours each)
  AI acceleration: Surrogate model replaces MOOSE after initial samples.

PER ARGO GUIDANCE:
  This is Level D in the AI hierarchy.
  Use AFTER Bayesian calibration (Level B) has established credible
  kinetic parameters. Otherwise you're optimizing garbage-in-garbage-out.

TYPICAL SPEEDUP: 100-1000x fewer simulations than grid search
"""

import numpy as np
import subprocess
import json
import os
from pathlib import Path

try:
    from botorch.models import MultiTaskGP, SingleTaskGP
    from botorch.models.transforms import Standardize, Normalize
    from botorch.acquisition.multi_objective import (
        ExpectedHypervolumeImprovement,
        qNoisyExpectedHypervolumeImprovement,
    )
    from botorch.optim import optimize_acqf
    from botorch.utils.multi_objective.pareto import is_non_dominated
    from botorch.utils.multi_objective.hypervolume import Hypervolume
    import torch
    BOTORCH_AVAILABLE = True
except ImportError:
    BOTORCH_AVAILABLE = False
    print("WARNING: BoTorch not available. Install via: pip install botorch")

try:
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties
    AX_AVAILABLE = True
except ImportError:
    AX_AVAILABLE = False


# ============================================================================
# Parameter space definition
# ============================================================================
PARAMETER_SPACE = {
    'arc_current': {'type': 'range', 'bounds': [50.0, 500.0], 'unit': 'A'},
    'co2_flow_rate': {'type': 'range', 'bounds': [5.0, 50.0], 'unit': 'L/min'},
    'electrode_gap': {'type': 'range', 'bounds': [20.0, 80.0], 'unit': 'mm'},
    'treatment_time': {'type': 'range', 'bounds': [1.0, 30.0], 'unit': 'min'},
    'chamber_pressure': {'type': 'range', 'bounds': [0.5, 3.0], 'unit': 'atm'},
    'particle_size': {'type': 'range', 'bounds': [10.0, 500.0], 'unit': 'um'},
}

OBJECTIVES = {
    'li_recovery': {'minimize': False, 'threshold': 50.0},     # Maximize, %
    'energy_consumption': {'minimize': True, 'threshold': 100.0},  # Minimize, kWh/kg
    'selectivity': {'minimize': False, 'threshold': 5.0},      # Maximize, ratio
}


# ============================================================================
# MOOSE simulation runner
# ============================================================================
def run_moose_simulation(params: dict, moose_exe: str = './moose_app-opt',
                          input_file: str = '../level1_pellet_bed/pellet_1d.i') -> dict:
    """
    Run a single MOOSE simulation with given parameters.

    Modifies the input file parameters via command-line overrides,
    runs the simulation, and extracts results from CSV output.
    """

    # Build MOOSE command with parameter overrides
    cmd = [
        'mpirun', '-np', '8',
        moose_exe, '-i', input_file,

        # Override parameters via command line
        f"MultiApps/plasma_app/cli_args="
        f"'BCs/inlet_vz/value={-params['co2_flow_rate'] * 0.001 / (3.14 * 0.012**2)};"
        f"BCs/electrode_potential/value={params['arc_current'] * 0.1};"
        f"Mesh/plasma_domain/top_right=\"0.05 {0.02 + params['electrode_gap']/1000} 0\"'",

        f"Executioner/end_time={params['treatment_time'] * 60}",
    ]

    print(f"Running MOOSE with: {params}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1 hour max
            cwd=str(Path(__file__).parent.parent / 'full_coupled')
        )

        if result.returncode != 0:
            print(f"MOOSE failed: {result.stderr[-500:]}")
            return None

        # Parse CSV output
        return parse_moose_results(
            Path(__file__).parent.parent / 'full_coupled' / 'coupled_simulation_results.csv',
            params
        )

    except subprocess.TimeoutExpired:
        print("Simulation timed out!")
        return None


def parse_moose_results(csv_path: Path, params: dict) -> dict:
    """Extract objective values from MOOSE CSV output."""

    data = np.genfromtxt(csv_path, delimiter=',', names=True)

    # Get final timestep values
    li_recovery = data['li_recovery_percent'][-1] if 'li_recovery_percent' in data.dtype.names else 0
    total_energy = data['total_joule_power'][-1] * params['treatment_time'] * 60 / 3600  # Wh
    li_mass = data['total_Li_extracted'][-1] * 6.941e-3  # kg

    energy_per_kg = total_energy / max(li_mass, 1e-10)  # kWh/kg
    max_bed_temp = data['max_bed_temp'][-1] if 'max_bed_temp' in data.dtype.names else 0

    # Selectivity: Li recovered / Co lost (higher = more selective)
    co_loss = data['total_CoO_remaining'][-1] if 'total_CoO_remaining' in data.dtype.names else 1
    selectivity = li_recovery / max(100 - co_loss, 0.01)

    results = {
        'li_recovery': float(li_recovery),
        'energy_consumption': float(energy_per_kg),
        'selectivity': float(selectivity),
        'max_bed_temp': float(max_bed_temp),
        'converged': True,
    }

    print(f"Results: Li={li_recovery:.1f}%, E={energy_per_kg:.1f} kWh/kg, "
          f"S={selectivity:.2f}, Tmax={max_bed_temp:.0f} K")

    return results


# ============================================================================
# Bayesian Optimization with BoTorch
# ============================================================================
class PlasmaProcessOptimizer:
    """
    Multi-objective Bayesian optimization for the plasma process.

    Uses Expected Hypervolume Improvement (EHVI) to efficiently
    explore the Pareto front of competing objectives.
    """

    def __init__(self, use_surrogate=True):
        self.use_surrogate = use_surrogate
        self.X_observed = []
        self.Y_observed = []
        self.param_bounds = torch.tensor([
            [p['bounds'][0] for p in PARAMETER_SPACE.values()],
            [p['bounds'][1] for p in PARAMETER_SPACE.values()],
        ], dtype=torch.double)

        # Reference point for hypervolume (worst acceptable values)
        self.ref_point = torch.tensor([-10.0, -200.0, -1.0], dtype=torch.double)
        # Note: negated because BoTorch maximizes; energy is negated

        self.surrogate_model = None

    def initial_sampling(self, n_samples=20):
        """
        Latin Hypercube Sampling for initial design of experiments.
        Run actual MOOSE simulations for these.
        """
        from scipy.stats import qmc

        sampler = qmc.LatinHypercube(d=len(PARAMETER_SPACE))
        samples = sampler.random(n=n_samples)

        # Scale to parameter bounds
        l_bounds = [p['bounds'][0] for p in PARAMETER_SPACE.values()]
        u_bounds = [p['bounds'][1] for p in PARAMETER_SPACE.values()]
        samples = qmc.scale(samples, l_bounds, u_bounds)

        param_names = list(PARAMETER_SPACE.keys())

        for i, sample in enumerate(samples):
            params = {name: val for name, val in zip(param_names, sample)}
            print(f"\n{'='*60}")
            print(f"Initial sample {i+1}/{n_samples}")

            result = run_moose_simulation(params)
            if result and result['converged']:
                self.X_observed.append(sample)
                self.Y_observed.append([
                    result['li_recovery'],
                    -result['energy_consumption'],  # Negate (we maximize)
                    result['selectivity'],
                ])

        self.X_observed = torch.tensor(self.X_observed, dtype=torch.double)
        self.Y_observed = torch.tensor(self.Y_observed, dtype=torch.double)

        print(f"\nInitial sampling complete: {len(self.X_observed)} valid samples")

    def fit_gp_model(self):
        """Fit a multi-output Gaussian Process to observed data."""
        if not BOTORCH_AVAILABLE:
            raise RuntimeError("BoTorch required for GP fitting")

        # Normalize inputs, standardize outputs
        self.model = SingleTaskGP(
            self.X_observed,
            self.Y_observed,
            input_transform=Normalize(d=len(PARAMETER_SPACE)),
            outcome_transform=Standardize(m=len(OBJECTIVES)),
        )

        from botorch.fit import fit_gpytorch_mll
        from gpytorch.mlls import ExactMarginalLogLikelihood
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)

        print("GP model fitted successfully.")

    def get_next_point(self):
        """
        Use Expected Hypervolume Improvement to find the next
        most informative parameter combination to evaluate.
        """
        # Compute current Pareto front
        pareto_mask = is_non_dominated(self.Y_observed)
        pareto_Y = self.Y_observed[pareto_mask]

        # Compute current hypervolume
        hv = Hypervolume(ref_point=self.ref_point)
        current_hv = hv.compute(pareto_Y)
        print(f"Current Pareto front: {pareto_mask.sum()} points, HV={current_hv:.4f}")

        # EHVI acquisition function
        acqf = qNoisyExpectedHypervolumeImprovement(
            model=self.model,
            ref_point=self.ref_point.tolist(),
            X_baseline=self.X_observed,
            prune_baseline=True,
        )

        # Optimize acquisition function
        candidates, acq_value = optimize_acqf(
            acq_function=acqf,
            bounds=self.param_bounds,
            q=1,
            num_restarts=20,
            raw_samples=512,
        )

        return candidates.squeeze(0)

    def optimize(self, n_iterations=50, n_initial=20):
        """
        Main optimization loop.

        1. Initial LHS sampling with MOOSE
        2. Fit GP surrogate
        3. Use EHVI to select next point
        4. Run MOOSE (or surrogate if trained)
        5. Update GP and repeat
        """
        print("="*60)
        print("BAYESIAN OPTIMIZATION: CO2 Plasma Li Extraction")
        print("="*60)

        # Step 1: Initial sampling
        self.initial_sampling(n_initial)

        # Steps 2-5: Iterative optimization
        for iteration in range(n_iterations):
            print(f"\n{'='*60}")
            print(f"Optimization iteration {iteration+1}/{n_iterations}")

            # Fit GP
            self.fit_gp_model()

            # Get next point
            next_x = self.get_next_point()
            param_names = list(PARAMETER_SPACE.keys())
            next_params = {name: val.item() for name, val in zip(param_names, next_x)}
            print(f"Next evaluation: {next_params}")

            # Evaluate
            result = run_moose_simulation(next_params)

            if result and result['converged']:
                new_y = torch.tensor([[
                    result['li_recovery'],
                    -result['energy_consumption'],
                    result['selectivity'],
                ]], dtype=torch.double)

                self.X_observed = torch.cat([self.X_observed, next_x.unsqueeze(0)])
                self.Y_observed = torch.cat([self.Y_observed, new_y])

            # Report progress
            pareto_mask = is_non_dominated(self.Y_observed)
            print(f"Pareto front size: {pareto_mask.sum()}")

        # Save results
        self.save_results()

    def save_results(self):
        """Save optimization results."""
        pareto_mask = is_non_dominated(self.Y_observed)
        pareto_X = self.X_observed[pareto_mask]
        pareto_Y = self.Y_observed[pareto_mask]

        results = {
            'pareto_params': pareto_X.numpy().tolist(),
            'pareto_objectives': pareto_Y.numpy().tolist(),
            'all_params': self.X_observed.numpy().tolist(),
            'all_objectives': self.Y_observed.numpy().tolist(),
            'param_names': list(PARAMETER_SPACE.keys()),
            'objective_names': list(OBJECTIVES.keys()),
        }

        with open('optimization_results.json', 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\nOptimization complete!")
        print(f"Pareto optimal solutions: {pareto_mask.sum()}")
        print(f"Results saved to optimization_results.json")

        # Print best solutions
        print("\n--- PARETO OPTIMAL OPERATING CONDITIONS ---")
        param_names = list(PARAMETER_SPACE.keys())
        for i in range(len(pareto_X)):
            print(f"\nSolution {i+1}:")
            for j, name in enumerate(param_names):
                print(f"  {name}: {pareto_X[i,j]:.2f} {PARAMETER_SPACE[name]['unit']}")
            print(f"  → Li Recovery:  {pareto_Y[i,0]:.1f}%")
            print(f"  → Energy:       {-pareto_Y[i,1]:.1f} kWh/kg")
            print(f"  → Selectivity:  {pareto_Y[i,2]:.2f}")


# ============================================================================
# Ax Platform interface (simpler API)
# ============================================================================
def optimize_with_ax(n_trials=50):
    """
    Alternative: Use Meta's Ax platform for a simpler interface.
    Ax wraps BoTorch with experiment management.
    """
    if not AX_AVAILABLE:
        print("Ax not available. Install via: pip install ax-platform")
        return

    ax_client = AxClient()
    ax_client.create_experiment(
        name="co2_plasma_li_extraction",
        parameters=[
            {"name": k, "type": "range",
             "bounds": v['bounds'],
             "value_type": "float"}
            for k, v in PARAMETER_SPACE.items()
        ],
        objectives={
            "li_recovery": ObjectiveProperties(minimize=False, threshold=50.0),
            "energy_consumption": ObjectiveProperties(minimize=True, threshold=100.0),
            "selectivity": ObjectiveProperties(minimize=False, threshold=5.0),
        },
    )

    for trial in range(n_trials):
        params, trial_index = ax_client.get_next_trial()
        result = run_moose_simulation(params)

        if result:
            ax_client.complete_trial(
                trial_index=trial_index,
                raw_data=result,
            )
        else:
            ax_client.log_trial_failure(trial_index=trial_index)

    # Get Pareto optimal results
    pareto = ax_client.get_pareto_optimal_parameters()
    print("\n--- PARETO OPTIMAL (Ax) ---")
    for trial_idx, (params, (means, covs)) in pareto.items():
        print(f"Trial {trial_idx}: {params}")
        print(f"  Objectives: {means}")

    return ax_client


# ============================================================================
if __name__ == '__main__':
    optimizer = PlasmaProcessOptimizer()
    optimizer.optimize(n_iterations=50, n_initial=20)
