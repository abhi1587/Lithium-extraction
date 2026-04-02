# Lithium Black Mass CO2 Plasma Processing -- MOOSE + AI Framework

## Overview
This project models CO2 plasma treatment of lithium-ion battery black mass
for selective lithium extraction. The approach follows a **minimal-viable-model
philosophy**: MOOSE handles the solid-side physics (heat transfer, gas transport,
reaction kinetics, phase evolution, lithium release) while the plasma is
represented through **boundary fluxes** -- either from external plasma
simulations, experimental measurements, or AI surrogates.

> **Key insight (per Argo/INL guidance):** MOOSE is strong for multiphysics
> continuum modeling of the porous black-mass bed but is **not** the natural
> platform for first-principles plasma physics (electron energy distributions,
> ionization kinetics, sheath formation). The plasma is best handled externally
> or via reduced surrogates, with MOOSE consuming the resulting boundary
> conditions.

## Scientific Question
*"Given a flux of reactive plasma-generated species (CO, O, CO2+, excited
neutrals) arriving at the black-mass surface, how do lithium-containing
phases evolve and how much Li can be liberated?"*

## Extraction Mechanism Hypotheses
The dominant mechanism is **not yet confirmed experimentally**. This framework
supports modeling all four candidate hypotheses:

1. **Carbonate formation**: Li-oxide + CO2-derived species -> Li2CO3 + TM oxides,
   then downstream aqueous leaching recovers Li
2. **Carbothermic reduction + volatilization**: Li2O + CO -> 2Li(g) + CO2,
   selective Li volatilization (bp 1342C vs Co 2927C)
3. **Structure destabilization**: Plasma removes organics/binders, creates
   defects, increases Li diffusivity for later extraction
4. **Plasma pretreatment**: Plasma conditions the material to improve
   subsequent hydrometallurgical or thermal extraction

## Architecture -- Phased Approach

### Phase I: Minimal Viable Model (Start Here)
```
level1_pellet_bed/           # 1D porous pellet/packed-bed model
  pellet_1d.i                # Heat + species diffusion + reaction
  packed_bed_1d.i            # Bed-scale with effective plasma BC
```

### Phase II: Mechanistic Depth
```
level2_microstructure/       # Phase-field, porosity, cracking
conjugate_ht/                # Conjugate heat transfer gas-solid
```

### Phase III: Reactor Scale (Optional, advanced)
```
plasma_arc/                  # Full plasma arc (if needed later)
full_coupled/                # MultiApp coupled system
```

### Supporting
```
mesh/                        # Mesh generation (Gmsh/CUBIT)
properties/                  # Material property databases
ml_surrogates/               # AI/ML: surrogates, calibration, optimization
src/                         # Custom MOOSE kernels and materials
```

## Running
```bash
# Step 1: Start with the simplest model
mpirun -np 4 ../moose_app-opt -i level1_pellet_bed/pellet_1d.i

# Step 2: Bayesian calibration against experimental data
python ml_surrogates/bayesian_calibration.py

# Step 3: Active learning -- which experiment to run next?
python ml_surrogates/active_learning.py

# Step 4 (later): Full coupled simulation
mpirun -np 32 ../moose_app-opt -i full_coupled/main.i
```

## Critical Experimental Validation (Before Large-Scale Modeling)
Before investing heavily in MOOSE development, verify experimentally:
- Does CO2 plasma actually increase Li recovery vs untreated?
- Does it form a separable lithium product (Li2CO3, Li2O, LiOH)?
- Does it reduce or worsen downstream impurity issues?
- Is the energy cost defensible vs thermal or hydromet routes?
- What are the dominant product phases (XRD/XPS/SEM/TGA/MS)?

## AI/ML Acceleration Points (7 Levels)
See `ml_surrogates/README.md` and `GUIDE.md` for:
- **Plasma surrogate**: NN/GP mapping operating conditions to surface fluxes
- **Bayesian parameter estimation**: Infer unknown kinetics from experiments
- **Active learning**: Choose next most informative experiment
- **Multi-objective optimization**: Max Li recovery, min energy, max selectivity
- **Image-based microstructure analysis**: AI on SEM/XRD/XPS/tomography
- **Reaction mechanism ranking**: AI + DFT to rank candidate pathways
- **MOOSE ROM/emulators**: Surrogates on MOOSE outputs for fast optimization
