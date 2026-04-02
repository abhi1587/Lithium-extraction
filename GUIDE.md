# Complete Guide: CO2 Plasma Lithium Extraction from Black Mass in MOOSE

## Table of Contents
1. [Physics Overview](#1-physics-overview)
2. [What MOOSE Can and Cannot Do Here](#2-what-moose-can-and-cannot-do)
3. [Extraction Mechanism Hypotheses](#3-extraction-mechanism-hypotheses)
4. [MOOSE Architecture — Phased Approach](#4-moose-architecture)
5. [Step-by-Step Implementation](#5-step-by-step-implementation)
6. [AI/ML Acceleration Points](#6-aiml-acceleration-points)
7. [Validation and Risk](#7-validation-and-risk)
8. [Computational Requirements](#8-computational-requirements)
9. [Research Plan by Phase](#9-research-plan)

---

## 1. Physics Overview

### 1.1 The Problem Decomposition (per Argo/INL guidance)

The problem breaks into coupled subproblems:

**A. Plasma generation (OUTSIDE MOOSE)**
  CO2 plasma creates reactive species:
  - CO2+, CO+, O, O2, O-, CO, excited neutrals, ions, electrons
  - Depending on plasma type, may also have Ar, H2, steam additives

**B. Surface interaction with black mass**
  Black mass is chemically complex:
  - LiCoO2, NMC/NCA residues, graphite, binders (PVDF)
  - Electrolyte decomposition products, Al/Cu foil, fluorinated species
  
  Plasma species can drive:
  - Surface oxidation or reduction
  - Decomposition of organics/binders
  - Fluorine removal
  - Oxygen vacancy formation
  - Selective volatilization or conversion
  - Enhanced lithium mobility
  - Conversion to Li2CO3, Li2O, LiOH, or other extractable forms

**C. Intra-particle and bed-scale transport (THIS IS WHERE MOOSE EXCELS)**
  - Gas access into porous solids
  - Local heating
  - Effective diffusivities
  - Reaction fronts
  - Lithium migration
  - Morphology changes
  - Secondary phase formation

### 1.2 Possible Reaction Pathways

```
Pathway 1 — Carbothermic Reduction + Volatilization (High T):
  Step 1: CO2 → CO + O                    (in plasma, >3000 K)
  Step 2: LiCoO2 → 0.5 Li2O + CoO + 0.25 O2  (>900°C)
  Step 3: Li2O + CO → 2Li(g) + CO2        (>1600 K, THE KEY REACTION)
  Step 4: Li boils (1342°C), Co/Ni/Mn stay (>2000°C)
  Step 5: Li(g) + CO2 → Li2CO3 downstream

Pathway 2 — Direct Carbonate Formation (Moderate T):
  Li-containing oxide + CO2-derived species → Li2CO3 + TM oxides
  Then aqueous leaching recovers Li

Pathway 3 — Structural Destabilization (Any T):
  Plasma removes organics/binders, creates defects,
  increases Li diffusivity for later hydromet extraction

Pathway 4 — Selective Redox (Plasma-specific):
  Reactive O/CO species alter redox thermodynamics,
  pull Li out of host lattice at lower T than thermal alone
```

### 1.3 Why CO2 Plasma is Unique
- **Dual role**: CO2 provides both HEAT (plasma) and REDUCTANT (CO)
- **Selective**: Li volatilizes at much lower T than Co/Ni/Mn
- **Fast**: Plasma temperatures (5000-15000 K) drive reactions in seconds
- **Green**: No acids, no wastewater, CO2 can be recycled
- **Plasma enhancement**: Vibrational excitation can lower effective
  activation energies by 30-70% compared to thermal alone

---

## 2. What MOOSE Can and Cannot Do Here

### 2.1 What MOOSE Is Good At (Use It For This)
MOOSE is strong for **multiphysics continuum modeling**:
- Porous-media transport through black mass
- Thermal transport (conduction, convection, radiation)
- Species diffusion and reaction-diffusion
- Phase-field models for microstructural evolution
- Mechanics (cracking, swelling, sintering from plasma treatment)
- Coupled chemistry/transport at pellet or packed-bed scale
- Stochastic analysis (parameter sweeps, surrogates, UQ)

### 2.2 What MOOSE Is NOT Ideal For (Handle Externally)
Detailed plasma physics including:
- Electron energy distributions
- Ionization kinetics
- Sheath formation
- Non-equilibrium plasma transport
- Charged particle dynamics
- Electromagnetic discharge behavior

For plasma modeling, use dedicated tools:
- **COMSOL Plasma Module**
- **ZDPlasKin / GlobalKin** (0D/1D plasma chemistry)
- **CFD + plasma chemistry** (e.g., OpenFOAM + custom)
- **PIC/MCC or fluid plasma solvers**

Then MOOSE **consumes** the resulting boundary conditions or source terms.

### 2.3 The Right Scientific Question for MOOSE
> "Given a flux of reactive plasma-generated species arriving at the
> black-mass surface, how do lithium-containing phases evolve and
> how much Li can be liberated?"

### 2.4 MOOSE Modules Needed (by Phase)

**Phase I (Minimal Viable — Start Here):**
- Heat Conduction module
- Custom kernels (Arrhenius reactions)
- AuxVariables/Functions/Materials for reaction rates
- StochasticTools for calibration

**Phase II (Mechanistic Depth):**
- Phase Field module (phase transformation, microstructure)
- Tensor Mechanics (stress, cracking)
- PorousFlow (gas transport in porous black mass)

**Phase III (Reactor Scale — Optional, Advanced):**
- Navier-Stokes module (gas flow above bed)
- Electromagnetics module (if modeling arc directly)
- Full MultiApp coupling

### 2.5 Recommended Architecture

```
LEVEL 1: MINIMAL VIABLE (Start Here)
┌──────────────────────────────────────────────────┐
│  1D Pellet / Packed-Bed Model (pellet_1d.i)      │
│                                                   │
│  Inputs (from experiment/surrogate):              │
│    • Heat flux q [W/m²]                           │
│    • Species fluxes Γ_CO, Γ_O [mol/(m²·s)]      │
│    • Gas temperature T_gas [K]                    │
│                                                   │
│  Solves:                                          │
│    • Heat equation (ρCp ∂T/∂t = ∇·(k∇T) + Q)   │
│    • Gas species in pores (∂c/∂t = D∇²c - R)    │
│    • Solid Li depletion (Arrhenius kinetics)      │
│    • Product formation (Li₂CO₃ or Li vapor)      │
│    • Porosity evolution                           │
│                                                   │
│  Outputs:                                         │
│    • Li recovery % vs time                        │
│    • Temperature profile                          │
│    • Reaction front depth                         │
│    • Product distribution                         │
└──────────────────────────────────────────────────┘

LEVEL 2: MICROSTRUCTURE (Add as needed)
┌──────────────────────────────────────────────────┐
│  Phase-field + Mechanics                          │
│    • Pore opening / ash-layer formation           │
│    • Cracking from thermal stress                 │
│    • Phase transformation tracking                │
└──────────────────────────────────────────────────┘

LEVEL 3: REACTOR SCALE (Only after mechanism validated)
┌──────────────────────────────────────────────────┐
│  MultiApp: Plasma Arc ↔ Bed ↔ Collector          │
│    • Full gas flow + EM fields + species          │
│    • Conjugate heat transfer at interface         │
│    • Downstream Li collection                     │
└──────────────────────────────────────────────────┘
```

---

## 3. Extraction Mechanism Hypotheses

Before building a large MOOSE framework, you MUST define a target hypothesis.
CO2 plasma does not automatically mean lithium extraction. You need a mechanism.

### Hypothesis 1: Carbonate Formation
```
Li-containing oxide + CO2-derived reactive species → Li2CO3 + TM oxides
Then downstream aqueous leaching recovers Li selectively.
```
- Moderate temperatures needed (~700-1000°C)
- Li2CO3 is a separable, valuable product
- Product stays in the bed (solid-state, low diffusivity)

### Hypothesis 2: Carbothermic Reduction + Volatilization
```
Li2O + CO → 2Li(g)↑ + CO2
Li boils at 1342°C; Co/Ni/Mn stay (bp >2000°C)
```
- Requires high temperatures (>1600 K)
- Li escapes as vapor — need collection system
- Most selective but most energy-intensive

### Hypothesis 3: Structure Destabilization (Pretreatment)
```
Plasma removes organics/binders → exposes active surfaces
Creates defects → increases Li diffusivity
Subsequent hydromet extraction works better
```
- Lower T sufficient
- Plasma is a pre-treatment, not the extractor
- Measure improvement vs untreated leaching

### Hypothesis 4: Selective Redox
```
Reactive O/CO species alter redox thermodynamics
Pull Li out of host lattice at lower T than purely thermal
```
- Exploits non-equilibrium plasma chemistry
- Most speculative — needs experimental evidence

**For MOOSE: you encode ONE of these as reaction pathways and transport 
equations. The pellet_1d.i model supports switching between hypotheses 
by changing a few parameters.**

---

## 4. MOOSE Architecture

(See Section 2.5 above for the 3-level architecture diagram.)

The key files for each level:

| Level | File | What It Solves |
|-------|------|---------------|
| 1 | `level1_pellet_bed/pellet_1d.i` | 1D heat + species + reaction + porosity |
| 1 | `properties/plasma_properties.i` | Material property functions |
| 1 | `src/kernels/ArrheniusReaction.C` | Custom Arrhenius kernel |
| 2 | `conjugate_ht/bed_heat_transfer.i` | 2D-RZ bed with phase field |
| 3 | `plasma_arc/plasma_arc.i` | Full plasma arc (optional) |
| 3 | `full_coupled/main.i` | MultiApp orchestrator |

---

## 5. Step-by-Step Implementation

### Phase I: Feasibility (Weeks 1-4)
**Goal**: Determine whether CO2 plasma helps Li extraction at all.

```
Experimental:
  1. Characterize black mass feedstock (XRD, ICP, SEM, TGA)
  2. Run plasma treatment matrix (vary power, time, flow)
  3. Compare untreated vs treated leaching (ICP-OES)
  4. Identify dominant product phases (XRD/XPS)

Modeling (MOOSE):
  1. Build 1D pellet/bed model (pellet_1d.i) — THIS EXISTS
  2. Use effective plasma boundary fluxes (from experiment)
  3. Implement lumped delithiation kinetics
  4. Bayesian calibration of kinetic parameters (bayesian_calibration.py)

AI:
  1. Bayesian parameter estimation (infer k0, Ea from experiments)
  2. Design of experiments / active learning (which experiment next?)
```

### Phase II: Mechanism (Weeks 4-8)
**Goal**: Identify HOW plasma changes lithium accessibility.

```
Experimental:
  1. Time-resolved XRD/XPS/SEM/TGA/MS
  2. Determine: carbonate? oxide? intermediate? vapor?
  3. Resolve transition-metal behavior (do Co/Ni/Mn move?)

Modeling (MOOSE):
  1. Add multiphase reaction network (multiple product pathways)
  2. Add porosity evolution and ash-layer effects
  3. Possibly add mechanics (cracking improves gas access?)
  4. 2D-RZ model if gradients are important

AI:
  1. Spectral/image interpretation (SEM segmentation, XRD fitting)
  2. Mechanism ranking (which hypothesis best fits data?)
  3. Surrogate models for inverse: observables → state variables
  4. Plasma surrogate: operating conditions → surface fluxes
```

### Phase III: Scale-Up and Optimization (Weeks 8-16)
**Goal**: Optimize a reactor for best Li recovery.

```
Experimental:
  1. Packed-bed or fluidized configuration
  2. Throughput and energy efficiency studies
  3. Off-gas management and Li collection

Modeling (MOOSE):
  1. Reactor-scale: reduced plasma model + MOOSE bed model
  2. Full MultiApp coupling (if justified by mechanism)
  3. ROM/surrogate for optimization

AI:
  1. Multi-objective optimization (Li recovery, energy, selectivity)
  2. Digital twin for real-time process monitoring
  3. Reinforcement learning for control policy
```

### Data You Need Before the Model Is Useful
You need some estimate of:
- Initial black-mass composition (cathode type, Li content)
- Lithium host phases (LiCoO2, NMC 111/532/622/811, LFP?)
- Particle size distribution
- Porosity / tortuosity
- Plasma operating conditions (power, pressure, gas flow, geometry)
- Measured reactive-species fluxes (OES, mass spec) — OR use surrogate
- Kinetic constants (from literature, DFT, or calibration)

---

## 6. AI/ML Acceleration Points

This is where AI can help A LOT (per Argo guidance). The problem has
uncertain kinetics, expensive simulations, large parameter spaces,
and rich experimental data — all ideal for AI/ML.

### 6.1 Acceleration Hierarchy (7 Levels)

| Level | What AI Does | When to Use | Tool | File |
|-------|-------------|-------------|------|------|
| **A** | Plasma surrogate | Phase I | NN/GP | `plasma_properties_nn.py` |
| **B** | Bayesian calibration | Phase I | MCMC/emcee | `bayesian_calibration.py` |
| **C** | Active learning | Phase I | GP+acquisition | `active_learning.py` |
| **D** | Multi-objective optimization | Phase II-III | BoTorch/Ax | `bayesian_optimizer.py` |
| **E** | Image/spectral analysis | Phase II | CNN/U-Net | (future) |
| **F** | Mechanism ranking | Phase II | GNN/LLM | (future) |
| **G** | Digital twin / ROM | Phase III | PINN/DeepONet | `pinn_digital_twin.py` |

### 6.2 Level A: Plasma Surrogate Modeling (Highest Priority)

**Problem**: Detailed plasma chemistry is expensive and hard. You need
boundary conditions (heat flux, species fluxes) for your MOOSE model.

**Solution**: Train a surrogate mapping:
```
(power, pressure, flow, x_CO2, geometry) → (Γ_O, Γ_CO, T_surface, q_heat)
```

Models: neural networks, Gaussian processes, PINNs, operator learning.

**Use case**: Scan 10,000 operating conditions to find optimal Li
conversion — use surrogate instead of full plasma simulation.

**Files**: `ml_surrogates/plasma_properties_nn.py`

### 6.3 Level B: Bayesian Parameter Estimation (Critical!)

**Problem**: Reaction constants are UNCERTAIN. Literature values may not
apply under plasma conditions. Manual fitting gives one number with no
uncertainty. You need calibrated parameters WITH error bars.

**Solution**: Bayesian calibration via MCMC or variational inference:
- Activation energies (Ea)
- Pre-exponential factors (k0)
- Effective sticking coefficients
- Plasma-species fluxes
- Solid-state diffusivities
- Porosity evolution parameters

**From experiments**: ICP-OES (Li recovery), thermocouples, XRD, TGA, MS

This is MUCH better than manual fitting because it:
1. Quantifies uncertainty on every parameter
2. Identifies parameter correlations
3. Propagates uncertainty to predictions
4. Can be done with MOOSE StochasticTools natively

**Files**: `ml_surrogates/bayesian_calibration.py`

### 6.4 Level C: Active Learning for Experiment Design

**Problem**: Too many experimental knobs (power, pressure, time, T, gas
ratio, particle size, cathode chemistry) — can't try them all.

**Solution**: AI tells you which experiment to run next:
- Uses GP uncertainty to find most informative points
- Combines exploration (high uncertainty) with exploitation (high Li recovery)
- Detects boundaries between "works" and "doesn't work" regimes

Can cut experimental burden by 5-10x.

**Files**: `ml_surrogates/active_learning.py`

### 6.5 Level D: Multi-Objective Optimization

**Problem**: You care about several competing targets:
- Maximize Li recovery
- Minimize transition-metal co-extraction
- Minimize energy use
- Minimize CO/COx emissions
- Avoid sintering or loss of porosity

**Solution**: Bayesian optimization with Expected Hypervolume Improvement:
- Finds Pareto-optimal operating conditions in ~50-70 evaluations
- Each evaluation: MOOSE run or surrogate prediction
- Works with BoTorch, Ax, or MOOSE StochasticTools

**Files**: `ml_surrogates/bayesian_optimizer.py`

### 6.6 Level E: Image-Based Microstructure Analysis

**Problem**: SEM, XRD, XPS, tomography, Raman data is information-rich
but hard to quantify manually.

**Solution**: Computer vision / spectral ML to extract:
- Phase fractions (which Li compounds formed?)
- Pore network geometry (did plasma open or seal pores?)
- Crack density (thermal stress effects?)
- Reaction-front depth (how far did plasma species penetrate?)
- Lithium-depleted regions (spatial mapping)

These can be mapped into MOOSE meshes or used to validate the model.

### 6.7 Level F: Reaction Mechanism Ranking

**Problem**: Which of the 4 hypotheses is actually happening? The chemistry
under CO2 plasma conditions is poorly understood.

**Solution**: AI + DFT/thermochemical data to rank likely pathways:
- Does Li2CO3 form directly under plasma species?
- Is Li2O formed first then carbonated?
- Do oxygen radicals destabilize NMC before Li release?
- What happens in the presence of fluorinated binder residues (PVDF)?

Tools: graph neural networks for reaction networks, LLM-assisted
mechanism generation, symbolic regression for rate laws.

### 6.8 Level G: Digital Twin and Reduced-Order Models

**Problem**: Real-time process control needs instant predictions, not
hour-long MOOSE simulations.

**Solution**: Train ROMs/surrogates on MOOSE outputs:
```
(composition, T, Γ_plasma, t) → Li recovery
```
- Physics-Informed Neural Networks (PINN/DeepONet)
- Can assimilate real sensor data (thermocouples, OES, mass spec)
- Enables model-predictive control of the plasma reactor
- Also useful: reinforcement learning for process control

**Files**: `ml_surrogates/pinn_digital_twin.py`

---

## 7. Validation and Risk

### 7.1 THE BIGGEST SCIENTIFIC RISK (per Argo)

> The chemistry of lithium liberation under CO2 plasma may not be
> selective, or may mainly act as surface cleaning rather than true
> extraction chemistry.

Before building a large MOOSE framework, verify experimentally:
1. Does plasma actually increase Li recovery? (compare treated vs untreated)
2. Does it form a separable lithium product? (Li2CO3, Li2O, LiOH — which?)
3. Does it reduce or worsen downstream impurity issues?
4. Is the energy cost defensible relative to thermal or hydromet routes?

**Modeling is most valuable AFTER a plausible mechanism is established.**

### 7.2 Code Verification (MMS)
```
Method of Manufactured Solutions:
- Inject known analytical solution into governing equations
- Verify convergence rates match expected order
- Essential for custom kernels (ArrheniusReaction, etc.)
```

### 7.3 Physics Validation

| Validation Level | Data Source | What to Compare |
|-----------------|------------|-----------------|
| LiCoO2 decomposition | Xiao et al. (2020), TGA/DSC | Decomposition onset T |
| Li2O reduction | Nohira et al. (2003) | Reduction onset T |
| Li recovery | Qu et al. (2022), Holzer et al. (2023) | Recovery % vs conditions |
| CO2 plasma species | OES measurements, ZDPlasKin | Species concentrations |
| Black mass leaching | Standard hydromet literature | Baseline Li recovery |

### 7.4 Mesh and Time Convergence
```
Required studies:
1. Spatial: h-refinement of 1D pellet mesh (target: 2nd order convergence)
2. Time: dt study for transient chemistry (stiff reactions)
3. Parameter sensitivity: which parameters matter most? (Sobol indices)
```

### 7.5 What Data You Need Before the Model Is Useful
| Data | How to Get It | Why It Matters |
|------|--------------|---------------|
| Initial composition | ICP-OES, XRD | Sets initial conditions |
| Particle size | Laser diffraction, SEM | Sets geometry |
| Porosity/tortuosity | BET, micro-CT | Controls gas access |
| Plasma species | OES, mass spec | Sets boundary conditions |
| Li recovery vs time | ICP-OES after leach | Calibration target |
| Phase evolution | In-situ XRD/XPS | Mechanism identification |
| Temperature profile | Thermocouples, IR | Validates heat transfer |

Without these, MOOSE can still be built, but it will be exploratory.

---

## 8. Computational Requirements

### 8.1 Estimated Costs
| Component | DOF | Time (1 run) | Cores | Memory |
|-----------|-----|-------------|-------|--------|
| **1D pellet (START HERE)** | ~500 | **seconds** | 1-4 | 1 GB |
| 2D-RZ bed reactions | ~100K | 1-2 hours | 8 | 4 GB |
| Plasma arc (2D-RZ) | ~200K | 2-4 hours | 16 | 8 GB |
| Full coupled MultiApp | ~350K | 4-8 hours | 32 | 16 GB |
| Bayesian calibration (50 MOOSE) | — | 1-2 hours | 4 | — |
| Optimization campaign (70 sims) | — | 2-10 hours | 4-32 | — |
| NN training | — | 1-4 hours | 1 GPU | 8 GB |

### 8.2 Recommended Computing
- **Phase I (1D model)**: Laptop or workstation (4 cores sufficient)
- **Phase II (2D + calibration)**: Workstation with 32 cores, 64 GB RAM
- **Phase III (full coupled)**: HPC cluster (INL Sawtooth, NERSC Perlmutter)
- **AI/ML**: Single NVIDIA A100 GPU sufficient for all surrogate training

### 8.3 Software Stack
```
MOOSE Framework (latest)
  + Heat Conduction module (Phase I)
  + Stochastic Tools module (Phase I — calibration)
  + Phase Field module (Phase II)
  + Tensor Mechanics (Phase II)
  + PorousFlow (Phase II)
  + Navier-Stokes module (Phase III — optional)
  + Electromagnetics module (Phase III — optional)

Python Environment:
  + emcee (for Bayesian calibration — Phase I)
  + scikit-learn (GP surrogates — Phase I)
  + PyTorch / LibTorch (NN surrogates — Phase II+)
  + BoTorch / Ax (Bayesian optimization — Phase II+)
  + Cantera (LTE property generation — Phase III)
  + Gmsh (meshing)
  + netCDF4 / exodus (data I/O)
```

---

## 9. Research Plan by Phase

### Best AI + MOOSE Workflow (per Argo)

```
Step 1: EXPERIMENTS
  Run initial plasma treatment experiments on well-characterized black mass.
  Measure: Li recovery, phase changes, gas composition, temperature, morphology.

Step 2: PLASMA MODEL OR SURROGATE
  Build reduced mapping from operating conditions to surface fluxes.
  (power, P, flow, x_CO2, T) → (Gamma_O, Gamma_CO, T_surface, q)

Step 3: MOOSE PHYSICS MODEL
  Simulate reaction/transport in porous black mass (pellet_1d.i).

Step 4: BAYESIAN CALIBRATION
  Fit uncertain kinetic/transport parameters to experiments.
  (bayesian_calibration.py)

Step 5: ACTIVE LEARNING LOOP
  Use AI to suggest next experiments where uncertainty is highest
  or improvement potential is largest. (active_learning.py)

Step 6: OPTIMIZATION
  Find the best process conditions for selective lithium extraction.
  (bayesian_optimizer.py)
```

---

## Quick Start

```bash
# 1. Clone and build MOOSE with required modules
cd ~/projects
git clone https://github.com/idaholab/moose.git
cd moose && git checkout master
./scripts/update_and_rebuild_petsc.sh
./scripts/update_and_rebuild_libmesh.sh
cd modules && make -j16

# 2. Build this application (custom kernels)
cd ~/projects/li_blackmass_co2_plasma
make -j8

# 3. START HERE — Run the minimal 1D model
mpirun -np 4 ./moose_app-opt -i level1_pellet_bed/pellet_1d.i

# 4. Bayesian calibration against your experimental data
cd ml_surrogates
python bayesian_calibration.py

# 5. Active learning — which experiment should you run next?
python active_learning.py

# 6. Multi-objective optimization
python bayesian_optimizer.py

# 7. (Later, Phase III) Full coupled simulation
mpirun -np 32 ./moose_app-opt -i full_coupled/main.i
```
