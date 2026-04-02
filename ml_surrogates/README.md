# AI/ML Acceleration for CO2 Plasma Lithium Extraction

## Overview
This directory contains AI/ML models that accelerate the MOOSE simulation
and the experimental campaign at multiple levels. Per Argo/INL guidance,
AI can help enormously here because:

1. **Kinetic parameters are uncertain** — Bayesian calibration beats manual fitting
2. **Plasma chemistry is expensive** — surrogates replace costly plasma codes
3. **Parameter space is large** — active learning cuts experimental burden
4. **Multiple competing objectives** — optimization finds Pareto-optimal conditions
5. **Microstructure data is rich** — computer vision extracts quantitative info

## AI Acceleration Hierarchy (7 Levels)

### A. Plasma Surrogate Modeling (Highest Priority)
- `plasma_properties_nn.py` — NN mapping (power, P, flow, T) -> (Gamma_O, Gamma_CO, q, T_s)
- Replaces external plasma codes (COMSOL, ZDPlasKin, etc.)
- Enables scanning 10,000 operating conditions cheaply
- Can use: neural networks, Gaussian processes, PINNs, operator learning

### B. Bayesian Parameter Estimation (Critical for Publishable Results)
- `bayesian_calibration.py` — MCMC/variational inference for kinetic constants
- Infers: activation energies, pre-exponentials, sticking coefficients,
  effective species fluxes, diffusivities, porosity evolution parameters
- From: ICP-OES (Li recovery), thermocouples, XRD, TGA, mass spec
- Much better than manual fitting (quantifies uncertainty!)
- Can also run natively in MOOSE via StochasticTools module

### C. Active Learning for Experiment Design
- `active_learning.py` — Choose which experiment to run next
- Instead of trying all combinations of (power, pressure, time, T, gas ratio,
  particle size), AL picks the most informative next point
- Uses uncertainty sampling + expected improvement + boundary detection
- Can cut experimental burden by 5-10x

### D. Multi-Objective Optimization
- `bayesian_optimizer.py` — BoTorch/Ax for multi-objective optimization
- Objectives: maximize Li recovery, minimize energy, maximize selectivity,
  minimize CO/COx emissions, avoid sintering
- Uses Expected Hypervolume Improvement on Pareto front

### E. Image-Based Microstructure Analysis
- (Future) AI on SEM, XRD, XPS, tomography, Raman/hyperspectral data
- Extracts: phase fractions, pore networks, crack density,
  reaction-front depth, lithium-depleted regions
- Maps into MOOSE meshes or validates model predictions
- Tools: semantic segmentation, U-Net, vision transformers

### F. Reaction Mechanism Ranking
- (Future) AI + DFT/thermochemical data to rank likely pathways:
  - Does Li2CO3 form directly?
  - Is Li2O formed first then carbonated?
  - Do oxygen radicals destabilize NMC before Li release?
  - What happens with fluorinated binder residues?
- Tools: graph neural networks, reaction-network ML, LLM-assisted
  mechanism generation

### G. Reduced-Order Emulators for MOOSE
- `pinn_digital_twin.py` — PINN digital twin for real-time prediction
- Train ROMs on MOOSE outputs for fast optimization/UQ:
  (composition, T, Gamma_plasma, t) -> Li recovery
- Enables digital twin and real-time process control

## File Inventory
| File | Purpose | When to Use |
|------|---------|-------------|
| `bayesian_calibration.py` | Infer unknown kinetics from experiments | Phase I |
| `active_learning.py` | Choose next experiment | Phase I |
| `plasma_properties_nn.py` | Surrogate for plasma boundary conditions | Phase I-II |
| `bayesian_optimizer.py` | Optimize operating conditions | Phase II-III |
| `pinn_digital_twin.py` | Real-time digital twin | Phase III |
