#!/usr/bin/env python3
"""
Active Learning for Intelligent Experiment + Simulation Campaign
=================================================================
(Level C in AI hierarchy — Use from Phase I onward)

PURPOSE (per Argo guidance):
  AI can tell you which EXPERIMENTS to run next, not just simulations.
  Instead of trying all combinations of:
    - power, pressure, time, temperature, gas ratio,
      particle size, cathode chemistry
  use active learning to choose the next most informative point.
  This can cut experimental burden by 5-10x.

DUAL USE:
  1. EXPERIMENT DESIGN: Select next lab experiment (highest value)
  2. SIMULATION CAMPAIGN: Select next MOOSE run (highest info gain)

STRATEGY:
  1. Train a GP/NN ensemble on existing results (experiment or MOOSE)
  2. Identify regions of high uncertainty (epistemic)
  3. Identify regions of high expected improvement (for optimization)
  4. Identify regions near phase boundaries / bifurcations
  5. Select next batch of experiments/simulations to run

MOOSE INTEGRATION:
  Uses MOOSE StochasticTools module for:
  - Parameter sampling (Sampler objects)
  - Surrogate training (PolynomialChaos, NearestPoint, GaussianProcess)
  - Statistical analysis (SobolStatistics, MorrisStatistics)
"""

import numpy as np
from typing import List, Tuple
import json

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class ActiveLearningCampaign:
    """
    Manages an intelligent simulation campaign using active learning.
    """

    def __init__(self, param_bounds: dict, n_initial: int = 10):
        self.param_bounds = param_bounds
        self.param_names = list(param_bounds.keys())
        self.n_params = len(self.param_names)

        self.X_train = []
        self.y_train = {}  # Multiple outputs

        self.scaler_X = StandardScaler()
        self.models = {}

    def generate_initial_design(self, n_samples: int) -> np.ndarray:
        """Latin Hypercube Sampling for initial design."""
        from scipy.stats import qmc

        sampler = qmc.LatinHypercube(d=self.n_params)
        samples = sampler.random(n=n_samples)

        bounds_low = [b[0] for b in self.param_bounds.values()]
        bounds_high = [b[1] for b in self.param_bounds.values()]

        return qmc.scale(samples, bounds_low, bounds_high)

    def fit_surrogates(self):
        """Fit GP surrogates for each output quantity."""
        X = self.scaler_X.fit_transform(np.array(self.X_train))

        for output_name, y_values in self.y_train.items():
            kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-3)
            gp = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=10,
                normalize_y=True,
            )
            gp.fit(X, np.array(y_values))
            self.models[output_name] = gp

    def acquisition_uncertainty(self, X_candidates: np.ndarray) -> np.ndarray:
        """
        Query-by-Committee: Use uncertainty across outputs
        to find most uncertain regions.
        """
        X_scaled = self.scaler_X.transform(X_candidates)
        total_uncertainty = np.zeros(len(X_candidates))

        for name, model in self.models.items():
            _, std = model.predict(X_scaled, return_std=True)
            total_uncertainty += std / (np.std(self.y_train[name]) + 1e-10)

        return total_uncertainty

    def acquisition_expected_improvement(self, X_candidates: np.ndarray,
                                          target: str = 'li_recovery') -> np.ndarray:
        """Expected Improvement for optimization."""
        X_scaled = self.scaler_X.transform(X_candidates)
        model = self.models[target]
        mu, sigma = model.predict(X_scaled, return_std=True)

        best = np.max(self.y_train[target])
        from scipy.stats import norm
        z = (mu - best) / (sigma + 1e-10)
        ei = sigma * (z * norm.cdf(z) + norm.pdf(z))

        return ei

    def acquisition_boundary(self, X_candidates: np.ndarray,
                              threshold: float = 0.5) -> np.ndarray:
        """
        Identify regions near phase/regime boundaries.

        For Li extraction: boundary between "no extraction" and "extraction"
        is defined by whether bed surface temperature exceeds Li volatilization T.
        """
        X_scaled = self.scaler_X.transform(X_candidates)
        model = self.models.get('li_recovery', None)
        if model is None:
            return np.zeros(len(X_candidates))

        mu, sigma = model.predict(X_scaled, return_std=True)

        # Points near the boundary (recovery ≈ threshold) are most informative
        boundary_score = np.exp(-((mu - threshold * 100) ** 2) / (2 * sigma ** 2 + 1e-10))
        return boundary_score * sigma  # Weighted by uncertainty

    def select_next_batch(self, n_batch: int = 5, strategy: str = 'balanced') -> np.ndarray:
        """
        Select next batch of simulations to run.

        Strategy options:
        - 'explore': Maximize uncertainty (space-filling)
        - 'exploit': Maximize expected improvement
        - 'balanced': Mix of explore + exploit + boundary
        - 'diverse': Ensure batch diversity via DPP
        """
        # Generate candidate pool
        n_candidates = 10000
        candidates = np.random.uniform(
            low=[b[0] for b in self.param_bounds.values()],
            high=[b[1] for b in self.param_bounds.values()],
            size=(n_candidates, self.n_params)
        )

        self.fit_surrogates()

        if strategy == 'explore':
            scores = self.acquisition_uncertainty(candidates)
        elif strategy == 'exploit':
            scores = self.acquisition_expected_improvement(candidates)
        elif strategy == 'balanced':
            unc = self.acquisition_uncertainty(candidates)
            ei = self.acquisition_expected_improvement(candidates)
            bnd = self.acquisition_boundary(candidates)

            # Normalize each to [0, 1]
            unc = (unc - unc.min()) / (unc.max() - unc.min() + 1e-10)
            ei = (ei - ei.min()) / (ei.max() - ei.min() + 1e-10)
            bnd = (bnd - bnd.min()) / (bnd.max() - bnd.min() + 1e-10)

            scores = 0.4 * unc + 0.4 * ei + 0.2 * bnd
        else:
            scores = self.acquisition_uncertainty(candidates)

        # Greedy diverse selection (k-DPP approximation)
        selected = []
        remaining = np.arange(len(candidates))

        for _ in range(n_batch):
            # Pick highest scoring
            best_idx = remaining[np.argmax(scores[remaining])]
            selected.append(best_idx)

            # Penalize nearby points (diversity)
            dists = np.linalg.norm(
                candidates[remaining] - candidates[best_idx], axis=1
            )
            diversity_penalty = np.exp(-dists ** 2 / (0.1 ** 2))
            scores[remaining] *= (1 - 0.5 * diversity_penalty)

        return candidates[selected]

    def generate_moose_stochastic_input(self) -> str:
        """
        Generate MOOSE StochasticTools input file for the active learning campaign.

        This uses MOOSE's built-in sampling and surrogate training capabilities.
        """
        moose_input = """
# ============================================================================
# MOOSE StochasticTools — Active Learning Campaign
# ============================================================================
[StochasticTools]
[]

[Samplers]
  [active_sampler]
    type = ActiveLearningGPDecision
    # Custom sampler that uses GP uncertainty for next-point selection
    n_samples = 5
    num_batch = 5
    # GP model is updated after each batch
  []

  [lhs_initial]
    type = LatinHypercube
    num_rows = 20
    distributions = 'dist_current dist_flow dist_gap dist_pressure dist_particle dist_porosity'
  []
[]

[Distributions]
  [dist_current]
    type = Uniform
    lower_bound = 50
    upper_bound = 500
  []
  [dist_flow]
    type = Uniform
    lower_bound = 5
    upper_bound = 50
  []
  [dist_gap]
    type = Uniform
    lower_bound = 20
    upper_bound = 80
  []
  [dist_pressure]
    type = Uniform
    lower_bound = 0.5
    upper_bound = 3.0
  []
  [dist_particle]
    type = Uniform
    lower_bound = 10
    upper_bound = 500
  []
  [dist_porosity]
    type = Uniform
    lower_bound = 0.3
    upper_bound = 0.6
  []
[]

[MultiApps]
  [runner]
    type = SamplerFullSolveMultiApp
    input_files = '../full_coupled/main.i'
    sampler = lhs_initial
    mode = batch-restore
  []
[]

[Transfers]
  [params_to_sub]
    type = SamplerParameterTransfer
    to_multi_app = runner
    sampler = lhs_initial
    parameters = 'BCs/electrode_potential/value
                  BCs/inlet_vz/value
                  Mesh/plasma_domain/top_right
                  GlobalParams/pressure
                  GlobalParams/particle_size
                  GlobalParams/porosity'
  []
  [results_from_sub]
    type = SamplerReporterTransfer
    from_multi_app = runner
    sampler = lhs_initial
    stochastic_reporter = results
    from_reporter = 'postprocessors/li_recovery_percent
                     postprocessors/max_bed_temp
                     postprocessors/total_joule_power'
  []
[]

[Reporters]
  [results]
    type = StochasticReporter
    outputs = csv
  []
[]

[Surrogates]
  [gp_li_recovery]
    type = GaussianProcess
    trainer = gp_trainer_li
  []
  [poly_chaos]
    type = PolynomialChaos
    trainer = pc_trainer
  []
[]

[Trainers]
  [gp_trainer_li]
    type = GaussianProcessTrainer
    sampler = lhs_initial
    response = results/results:li_recovery_percent
    covariance_function = 'SquaredExponential'
    tune_parameters = 'signal_variance length_factor'
    tuning_min = '1e-3 1e-3'
    tuning_max = '1e3  1e3'
  []
  [pc_trainer]
    type = PolynomialChaosTrainer
    sampler = lhs_initial
    response = results/results:li_recovery_percent
    order = 3
    distributions = 'dist_current dist_flow dist_gap dist_pressure dist_particle dist_porosity'
  []
[]

# Sensitivity Analysis
[VectorPostprocessors]
  [sobol]
    type = SobolStatistics
    sampler = lhs_initial
    response = results/results:li_recovery_percent
    # Provides first-order and total Sobol indices
    # Tells you which parameters matter most
  []
[]

[Outputs]
  csv = true
  json = true
[]
"""
        return moose_input


def main():
    """Run the active learning campaign."""

    param_bounds = {
        'arc_current': (50, 500),
        'co2_flow_rate': (5, 50),
        'electrode_gap': (20, 80),
        'chamber_pressure': (0.5, 3.0),
        'particle_size': (10, 500),
        'bed_porosity': (0.3, 0.6),
    }

    campaign = ActiveLearningCampaign(param_bounds)

    # Phase 1: Initial Design
    initial_points = campaign.generate_initial_design(20)
    print(f"Initial design: {len(initial_points)} simulations")
    print("Run these in MOOSE, then feed results back.\n")

    # Save initial design
    np.savetxt('initial_design.csv', initial_points,
               header=','.join(param_bounds.keys()), delimiter=',')

    # Generate MOOSE input
    moose_input = campaign.generate_moose_stochastic_input()
    with open('stochastic_campaign.i', 'w') as f:
        f.write(moose_input)
    print("MOOSE StochasticTools input written: stochastic_campaign.i")

    # Phase 2: After initial simulations complete, do active learning
    # (Simulated here with synthetic data)
    print("\n--- Simulating active learning iterations ---")
    for iteration in range(5):
        # Fake results (replace with actual MOOSE outputs)
        for pt in initial_points:
            campaign.X_train.append(pt)
            if 'li_recovery' not in campaign.y_train:
                campaign.y_train['li_recovery'] = []
                campaign.y_train['energy'] = []
            campaign.y_train['li_recovery'].append(
                50 + 40 * np.random.random()
            )
            campaign.y_train['energy'].append(
                20 + 80 * np.random.random()
            )

        next_batch = campaign.select_next_batch(n_batch=5, strategy='balanced')
        print(f"\nIteration {iteration+1}: Next {len(next_batch)} simulations:")
        for i, pt in enumerate(next_batch):
            param_str = ', '.join(f"{n}={v:.1f}" for n, v in
                                   zip(param_bounds.keys(), pt))
            print(f"  {i+1}. {param_str}")

        initial_points = next_batch  # Next iteration uses these


if __name__ == '__main__':
    main()
