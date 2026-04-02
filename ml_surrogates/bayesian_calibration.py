#!/usr/bin/env python3
"""
Bayesian Parameter Estimation for CO2 Plasma Li Extraction
============================================================

PURPOSE (per Argo guidance):
  Reaction constants for plasma-assisted Li extraction are UNCERTAIN.
  Literature values may not apply under plasma conditions.

  This uses Bayesian calibration to infer:
    - Activation energies (Ea)
    - Pre-exponential factors (k0)
    - Effective sticking coefficients
    - Effective species fluxes from plasma
    - Diffusivities in porous bed
    - Porosity evolution parameters

  from experimental data, rather than guessing or manual fitting.

APPROACH:
  1. Define prior distributions on uncertain parameters
  2. Run MOOSE simulations at candidate parameter values
  3. Compare MOOSE predictions to experimental observables
  4. Update posterior using MCMC / variational inference
  5. Report calibrated parameters with uncertainty bounds

EXPERIMENTAL OBSERVABLES (what you can measure):
  - Li recovery % vs treatment time (ICP-OES after leaching)
  - Bed temperature vs time (thermocouples at known depths)
  - Phase composition vs time (XRD, synchrotron)
  - Weight loss vs time (TGA)
  - Off-gas composition vs time (mass spectrometry)
  - Surface morphology (SEM — qualitative)

MOOSE INTEGRATION:
  Uses MOOSE StochasticTools for sampling + surrogate,
  or Python-driven MOOSE execution.

KEY INSIGHT FROM ARGO:
  "This is much better than manual fitting."
"""

import numpy as np
import subprocess
import json
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import emcee
    EMCEE_AVAILABLE = True
except ImportError:
    EMCEE_AVAILABLE = False
    print("Install emcee: pip install emcee")

try:
    from scipy.stats import norm, lognorm, uniform
    from scipy.optimize import differential_evolution
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


# ============================================================================
# Parameter definitions with priors
# ============================================================================
CALIBRATION_PARAMETERS = {
    'k0_delithiation': {
        'prior': 'lognormal',
        'prior_params': {'mean': np.log(2.1e8), 'sigma': 2.0},
        'bounds': [1e4, 1e14],
        'unit': '1/s',
        'description': 'Pre-exponential factor for delithiation reaction',
        'moose_path': 'Materials/kinetic_constants/prop_values',
        'moose_index': 0,
    },
    'Ea_delithiation': {
        'prior': 'normal',
        'prior_params': {'mean': 200000, 'sigma': 50000},
        'bounds': [50000, 400000],
        'unit': 'J/mol',
        'description': 'Activation energy for delithiation',
        'moose_path': 'Materials/kinetic_constants/prop_values',
        'moose_index': 1,
    },
    'plasma_enhancement': {
        'prior': 'uniform',
        'prior_params': {'low': 0.3, 'high': 1.0},
        'bounds': [0.3, 1.0],
        'unit': '-',
        'description': 'Plasma enhancement factor (1=no effect, 0.3=Ea reduced 70%)',
    },
    'D_CO_eff': {
        'prior': 'lognormal',
        'prior_params': {'mean': np.log(5e-6), 'sigma': 1.5},
        'bounds': [1e-8, 1e-3],
        'unit': 'm²/s',
        'description': 'Effective CO diffusivity in porous bed',
    },
    'D_Li_solid': {
        'prior': 'lognormal',
        'prior_params': {'mean': np.log(1e-12), 'sigma': 2.0},
        'bounds': [1e-16, 1e-9],
        'unit': 'm²/s',
        'description': 'Li solid-state diffusion in cathode',
    },
    'heat_flux': {
        'prior': 'lognormal',
        'prior_params': {'mean': np.log(5e5), 'sigma': 1.0},
        'bounds': [1e4, 1e7],
        'unit': 'W/m²',
        'description': 'Effective plasma heat flux at bed surface',
    },
    'co_flux': {
        'prior': 'lognormal',
        'prior_params': {'mean': np.log(50), 'sigma': 1.5},
        'bounds': [0.1, 1000],
        'unit': 'mol/(m²·s)',
        'description': 'CO species flux from plasma to bed surface',
    },
    'porosity_factor': {
        'prior': 'uniform',
        'prior_params': {'low': 1e-6, 'high': 1e-4},
        'bounds': [1e-7, 1e-3],
        'unit': '-',
        'description': 'Rate of porosity increase per mol Li removed',
    },
}


# ============================================================================
# Experimental data (replace with your measurements)
# ============================================================================
def load_experimental_data() -> Dict:
    """
    Load experimental data for calibration.

    Replace this with actual experimental measurements.
    Format: arrays of (time, value, uncertainty).
    """

    # EXAMPLE DATA — replace with real experiments
    experimental_data = {
        # Li recovery vs time [%, measured by ICP-OES after leaching]
        'li_recovery': {
            'time':  np.array([0, 60, 120, 180, 300, 600]),      # seconds
            'value': np.array([0, 5,  18,  35,  55,  72]),       # %
            'sigma': np.array([0, 2,  3,   5,   5,   5]),        # uncertainty (1σ)
        },

        # Bed surface temperature vs time [K, from thermocouple]
        'temperature': {
            'time':  np.array([0,  10, 30,  60,  120, 300, 600]),
            'value': np.array([300, 500, 800, 1100, 1400, 1600, 1650]),
            'sigma': np.array([5,   10,  20,  30,   40,   50,   50]),
        },

        # Weight loss vs time [%, from TGA-like measurement]
        'weight_loss': {
            'time':  np.array([0, 60, 120, 300, 600]),
            'value': np.array([0, 2,  5,   12,  18]),
            'sigma': np.array([0, 0.5, 1,  2,   2]),
        },
    }

    return experimental_data


# ============================================================================
# MOOSE simulation wrapper
# ============================================================================
def run_moose_with_params(params: Dict[str, float],
                           moose_exe: str = '../moose_app-opt',
                           input_file: str = '../level1_pellet_bed/pellet_1d.i',
                           ) -> Dict[str, np.ndarray]:
    """
    Run MOOSE with given parameter values and extract time series.

    Parameters are passed via command-line overrides to avoid
    modifying the input file.
    """

    cmd = [
        'mpirun', '-np', '4',
        moose_exe, '-i', input_file,
        # Override parameters via CLI
        f"Kernels/li_solid_reaction/pre_exponential={params['k0_delithiation']}",
        f"Kernels/li_solid_reaction/activation_energy={params['Ea_delithiation']}",
        f"Kernels/li_solid_reaction/plasma_enhancement={params['plasma_enhancement']}",
        f"Materials/species_diffusion/prop_values='{params['D_CO_eff']} 3e-6 {params['D_Li_solid']} 1e-5'",
        f"BCs/surface_heat_flux/value={params['heat_flux']}",
        f"BCs/surface_co_flux/value={params['co_flux']}",
        f"Kernels/porosity_source/coef={params['porosity_factor']}",
        "--no-color",
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=1800,
            cwd=str(Path(__file__).parent)
        )

        if result.returncode != 0:
            return None

        return parse_csv_output(
            Path(__file__).parent / '../level1_pellet_bed/pellet_1d_results.csv'
        )

    except (subprocess.TimeoutExpired, Exception) as e:
        print(f"Simulation failed: {e}")
        return None


def parse_csv_output(csv_path: Path) -> Dict[str, np.ndarray]:
    """Parse MOOSE CSV output into time series."""
    try:
        data = np.genfromtxt(csv_path, delimiter=',', names=True)
        return {
            'time': data['time'],
            'li_recovery': data['li_recovery_percent'],
            'temperature': data['T_surface'],
            'weight_loss': (1 - data['li_remaining_total'] /
                           (data['li_remaining_total'][0] + 1e-10)) * 100,
        }
    except Exception:
        return None


# ============================================================================
# Log-likelihood function
# ============================================================================
def log_likelihood(theta: np.ndarray,
                    param_names: List[str],
                    exp_data: Dict) -> float:
    """
    Compute log-likelihood: how well do MOOSE predictions match experiments?

    Uses Gaussian likelihood for each observable:
      ln L = -0.5 * Σ [(y_obs - y_model)² / σ²]
    """
    # Convert parameter array to dict
    params = {name: val for name, val in zip(param_names, theta)}

    # Run MOOSE simulation
    model_output = run_moose_with_params(params)

    if model_output is None:
        return -np.inf  # Simulation failed → reject

    total_ll = 0.0

    for obs_name, obs_data in exp_data.items():
        if obs_name not in model_output:
            continue

        # Interpolate model output to experimental time points
        model_at_exp_times = np.interp(
            obs_data['time'],
            model_output['time'],
            model_output[obs_name]
        )

        # Gaussian log-likelihood
        residuals = obs_data['value'] - model_at_exp_times
        sigma = obs_data['sigma']
        ll = -0.5 * np.sum((residuals / sigma) ** 2 + np.log(2 * np.pi * sigma ** 2))
        total_ll += ll

    return total_ll


def log_prior(theta: np.ndarray, param_names: List[str]) -> float:
    """Compute log-prior probability."""
    total_lp = 0.0

    for val, name in zip(theta, param_names):
        pinfo = CALIBRATION_PARAMETERS[name]

        # Check bounds
        if val < pinfo['bounds'][0] or val > pinfo['bounds'][1]:
            return -np.inf

        if pinfo['prior'] == 'lognormal':
            mu = pinfo['prior_params']['mean']
            sigma = pinfo['prior_params']['sigma']
            total_lp += norm.logpdf(np.log(val), loc=mu, scale=sigma)

        elif pinfo['prior'] == 'normal':
            mu = pinfo['prior_params']['mean']
            sigma = pinfo['prior_params']['sigma']
            total_lp += norm.logpdf(val, loc=mu, scale=sigma)

        elif pinfo['prior'] == 'uniform':
            lo = pinfo['prior_params']['low']
            hi = pinfo['prior_params']['high']
            total_lp += uniform.logpdf(val, loc=lo, scale=hi - lo)

    return total_lp


def log_posterior(theta: np.ndarray,
                   param_names: List[str],
                   exp_data: Dict) -> float:
    """Log-posterior = log-prior + log-likelihood."""
    lp = log_prior(theta, param_names)
    if not np.isfinite(lp):
        return -np.inf

    ll = log_likelihood(theta, param_names, exp_data)
    return lp + ll


# ============================================================================
# MCMC Calibration with emcee
# ============================================================================
def run_mcmc_calibration(n_walkers=32, n_steps=1000, n_burn=200):
    """
    Run MCMC sampling to estimate posterior distribution of parameters.

    Returns: chains, parameter estimates with uncertainty.
    """
    if not EMCEE_AVAILABLE:
        raise RuntimeError("Install emcee: pip install emcee")

    param_names = list(CALIBRATION_PARAMETERS.keys())
    n_dim = len(param_names)
    exp_data = load_experimental_data()

    print(f"Bayesian calibration of {n_dim} parameters:")
    for name in param_names:
        info = CALIBRATION_PARAMETERS[name]
        print(f"  {name}: {info['description']} [{info['unit']}]")
        print(f"    Prior: {info['prior']}, Bounds: {info['bounds']}")

    # Initialize walkers near prior means
    initial_positions = np.zeros((n_walkers, n_dim))
    for j, name in enumerate(param_names):
        info = CALIBRATION_PARAMETERS[name]
        if info['prior'] == 'lognormal':
            center = np.exp(info['prior_params']['mean'])
            initial_positions[:, j] = center * np.exp(
                0.1 * np.random.randn(n_walkers))
        elif info['prior'] == 'normal':
            center = info['prior_params']['mean']
            sigma = info['prior_params']['sigma']
            initial_positions[:, j] = center + 0.1 * sigma * np.random.randn(n_walkers)
        elif info['prior'] == 'uniform':
            lo = info['prior_params']['low']
            hi = info['prior_params']['high']
            initial_positions[:, j] = np.random.uniform(lo, hi, n_walkers)

    # Clip to bounds
    for j, name in enumerate(param_names):
        lo, hi = CALIBRATION_PARAMETERS[name]['bounds']
        initial_positions[:, j] = np.clip(initial_positions[:, j], lo, hi)

    # Run MCMC
    print(f"\nRunning MCMC: {n_walkers} walkers × {n_steps} steps")
    print("Each step requires a MOOSE simulation — this will take time!")
    print("Consider using a GP surrogate to accelerate (see below).\n")

    sampler = emcee.EnsembleSampler(
        n_walkers, n_dim, log_posterior,
        args=(param_names, exp_data),
    )

    # Run with progress bar
    sampler.run_mcmc(initial_positions, n_steps, progress=True)

    # Discard burn-in
    chains = sampler.get_chain(discard=n_burn, flat=True)

    # Report results
    print("\n" + "=" * 70)
    print("CALIBRATION RESULTS")
    print("=" * 70)

    results = {}
    for j, name in enumerate(param_names):
        median = np.median(chains[:, j])
        q16 = np.percentile(chains[:, j], 16)
        q84 = np.percentile(chains[:, j], 84)
        info = CALIBRATION_PARAMETERS[name]

        results[name] = {
            'median': median,
            'lower_68': q16,
            'upper_68': q84,
            'unit': info['unit'],
        }

        print(f"\n  {name} [{info['unit']}]:")
        print(f"    {info['description']}")
        print(f"    Median: {median:.4e}")
        print(f"    68% CI: [{q16:.4e}, {q84:.4e}]")

    # Save results
    with open('calibration_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    np.save('mcmc_chains.npy', chains)

    print(f"\nResults saved to calibration_results.json")
    print(f"Chains saved to mcmc_chains.npy")

    # Print MOOSE input file snippet with calibrated values
    print("\n" + "=" * 70)
    print("MOOSE INPUT FILE UPDATE (paste into pellet_1d.i):")
    print("=" * 70)
    print(f"""
  [Materials]
    [kinetic_constants]
      type = GenericConstantMaterial
      prop_names  = 'k0_Li Ea_Li k_O k_CO Ea_CO'
      prop_values = '{results['k0_delithiation']['median']:.4e} """
          f"""{results['Ea_delithiation']['median']:.0f} 1.0e3 5.0e5 200000'
      # Calibrated via Bayesian inference
      # k0_Li 68% CI: [{results['k0_delithiation']['lower_68']:.2e}, """
          f"""{results['k0_delithiation']['upper_68']:.2e}]
      # Ea_Li 68% CI: [{results['Ea_delithiation']['lower_68']:.0f}, """
          f"""{results['Ea_delithiation']['upper_68']:.0f}] J/mol
    []
  []
""")

    return results, chains


# ============================================================================
# Surrogate-accelerated MCMC
# ============================================================================
def run_surrogate_accelerated_mcmc(n_initial=50, n_mcmc_steps=5000):
    """
    Two-stage calibration:
    1. Run n_initial MOOSE simulations
    2. Train GP surrogate on results
    3. Run MCMC using surrogate (fast) instead of MOOSE (slow)
    4. Validate a few posterior samples with actual MOOSE

    This reduces compute from ~32,000 MOOSE runs to ~100.
    """
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    param_names = list(CALIBRATION_PARAMETERS.keys())
    n_dim = len(param_names)
    exp_data = load_experimental_data()

    # Stage 1: Initial MOOSE evaluations (Latin Hypercube)
    print("Stage 1: Running initial MOOSE simulations for surrogate training...")
    from scipy.stats import qmc
    sampler = qmc.LatinHypercube(d=n_dim)
    samples = sampler.random(n=n_initial)

    bounds_low = [CALIBRATION_PARAMETERS[n]['bounds'][0] for n in param_names]
    bounds_high = [CALIBRATION_PARAMETERS[n]['bounds'][1] for n in param_names]
    X_train = qmc.scale(samples, bounds_low, bounds_high)

    # Use log-scale for parameters spanning many orders of magnitude
    X_train_log = np.copy(X_train)
    for j, name in enumerate(param_names):
        if CALIBRATION_PARAMETERS[name]['prior'] == 'lognormal':
            X_train_log[:, j] = np.log10(X_train[:, j])

    y_train = []
    for i, x in enumerate(X_train):
        params = {name: val for name, val in zip(param_names, x)}
        ll = log_likelihood(x, param_names, exp_data)
        y_train.append(ll)
        print(f"  Sample {i+1}/{n_initial}: LL = {ll:.2f}")

    y_train = np.array(y_train)

    # Stage 2: Train GP surrogate on log-likelihood surface
    print("\nStage 2: Training GP surrogate...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train_log)

    kernel = Matern(nu=2.5, length_scale=np.ones(n_dim)) + WhiteKernel()
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10,
                                    normalize_y=True)
    gp.fit(X_scaled, y_train)
    print(f"  GP score: {gp.score(X_scaled, y_train):.4f}")

    # Stage 3: Run MCMC on surrogate (fast!)
    print("\nStage 3: Running MCMC on GP surrogate (fast)...")

    def surrogate_log_posterior(theta):
        lp = log_prior(theta, param_names)
        if not np.isfinite(lp):
            return -np.inf

        # GP prediction instead of MOOSE
        theta_log = np.copy(theta)
        for j, name in enumerate(param_names):
            if CALIBRATION_PARAMETERS[name]['prior'] == 'lognormal':
                theta_log[j] = np.log10(theta[j])
        theta_scaled = scaler.transform(theta_log.reshape(1, -1))
        ll_pred, ll_std = gp.predict(theta_scaled, return_std=True)

        return lp + ll_pred[0]

    # Initialize walkers
    n_walkers = 32
    pos = X_train[np.random.choice(len(X_train), n_walkers)]
    pos += 0.01 * np.random.randn(*pos.shape) * pos  # Small perturbation

    sampler_mcmc = emcee.EnsembleSampler(n_walkers, n_dim, surrogate_log_posterior)
    sampler_mcmc.run_mcmc(pos, n_mcmc_steps, progress=True)

    chains = sampler_mcmc.get_chain(discard=500, flat=True)

    # Stage 4: Validate posterior samples with actual MOOSE
    print("\nStage 4: Validating posterior samples with MOOSE...")
    n_validate = 10
    validation_indices = np.random.choice(len(chains), n_validate, replace=False)

    for idx in validation_indices:
        theta = chains[idx]
        ll_surrogate = surrogate_log_posterior(theta)
        ll_true = log_likelihood(theta, param_names, exp_data) + \
                  log_prior(theta, param_names)
        print(f"  Surrogate: {ll_surrogate:.2f}, MOOSE: {ll_true:.2f}, "
              f"Error: {abs(ll_surrogate - ll_true):.2f}")

    # Report
    print("\n" + "=" * 70)
    print("SURROGATE-ACCELERATED CALIBRATION RESULTS")
    print(f"Total MOOSE simulations: {n_initial + n_validate} "
          f"(vs {n_walkers * n_mcmc_steps} without surrogate)")
    print("=" * 70)

    for j, name in enumerate(param_names):
        median = np.median(chains[:, j])
        q16 = np.percentile(chains[:, j], 16)
        q84 = np.percentile(chains[:, j], 84)
        print(f"  {name}: {median:.4e} [{q16:.4e}, {q84:.4e}]")

    return chains


# ============================================================================
# MOOSE StochasticTools integration
# ============================================================================
def generate_moose_stochastic_calibration_input():
    """
    Generate MOOSE input file using StochasticTools module for
    native Bayesian calibration within MOOSE itself.
    """
    moose_input = """
# ============================================================================
# MOOSE StochasticTools — Bayesian Calibration of Kinetic Parameters
# ============================================================================
# Uses MOOSE's built-in stochastic framework for parameter calibration.
# No Python needed — everything runs within MOOSE.
# ============================================================================

[StochasticTools]
[]

[Distributions]
  [k0_prior]
    type = LogNormal
    location = 19.2    # ln(2.1e8)
    scale = 2.0
  []
  [Ea_prior]
    type = Normal
    mean = 200000
    standard_deviation = 50000
  []
  [D_CO_prior]
    type = LogNormal
    location = -12.2   # ln(5e-6)
    scale = 1.5
  []
  [heat_flux_prior]
    type = LogNormal
    location = 13.1    # ln(5e5)
    scale = 1.0
  []
[]

[Samplers]
  [mcmc]
    type = AffineInvariantInternalSampler
    prior_distributions = 'k0_prior Ea_prior D_CO_prior heat_flux_prior'
    num_parallel_proposals = 8
    num_steps = 500
    tune_interval = 100
  []
[]

[MultiApps]
  [model_runner]
    type = SamplerFullSolveMultiApp
    input_files = '../level1_pellet_bed/pellet_1d.i'
    sampler = mcmc
    mode = batch-restore
  []
[]

[Transfers]
  [params_in]
    type = SamplerParameterTransfer
    to_multi_app = model_runner
    sampler = mcmc
    parameters = 'Kernels/li_solid_reaction/pre_exponential
                  Kernels/li_solid_reaction/activation_energy
                  Materials/species_diffusion/prop_values
                  BCs/surface_heat_flux/value'
  []
  [results_out]
    type = SamplerReporterTransfer
    from_multi_app = model_runner
    sampler = mcmc
    stochastic_reporter = results
    from_reporter = 'postprocessors/li_recovery_percent
                     postprocessors/T_surface'
  []
[]

[Reporters]
  [results]
    type = StochasticReporter
    outputs = json
  []
  [mcmc_stats]
    type = StatisticsReporter
    reporters = 'results'
    compute = 'mean stddev percentile'
    percentile_values = '0.025 0.16 0.5 0.84 0.975'
  []
[]

[Likelihood]
  [gaussian]
    type = Gaussian
    noise = '5 50'   # Measurement noise for li_recovery, T_surface
    # Experimental data defined here or loaded from file
  []
[]

[Outputs]
  json = true
  csv = true
[]
"""
    return moose_input


# ============================================================================
if __name__ == '__main__':
    import sys

    if '--surrogate' in sys.argv:
        print("Running surrogate-accelerated calibration...")
        chains = run_surrogate_accelerated_mcmc(n_initial=50, n_mcmc_steps=5000)
    elif '--moose-native' in sys.argv:
        print("Generating MOOSE StochasticTools calibration input...")
        inp = generate_moose_stochastic_calibration_input()
        with open('moose_bayesian_calibration.i', 'w') as f:
            f.write(inp)
        print("Written: moose_bayesian_calibration.i")
        print("Run with: mpirun -np 32 ../moose_app-opt -i moose_bayesian_calibration.i")
    else:
        print("Running full MCMC calibration (slow — consider --surrogate)...")
        results, chains = run_mcmc_calibration(n_walkers=32, n_steps=200)
