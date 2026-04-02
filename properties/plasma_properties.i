# ============================================================================
# Material Properties Database for CO2 Plasma + Black Mass System
# ============================================================================
# This file defines temperature-dependent material properties used
# across all sub-applications.
#
# CO2 Plasma Properties: Based on LTE (Local Thermodynamic Equilibrium)
# computations and Chapman-Enskog transport theory.
#   Sources: Murphy (1995), Colombo et al. (2011), Capitelli et al. (2000)
#
# Black Mass Properties: Effective properties for a mixed oxide bed
# (LiCoO2, LiMn2O4, LiFePO4, NMC variants, graphite, binder residue)
#
# *** IMPORTANT NOTES ON UNCERTAINTY (per Argo guidance) ***
# - Plasma transport properties are reasonably well-known from literature
# - Black mass bed properties are HIGHLY UNCERTAIN:
#     * Depend on feedstock composition (varies batch to batch)
#     * Depend on processing history (shredding, sieving, drying)
#     * Effective properties of the porous mixture are not tabulated
# - Kinetic constants are PLACEHOLDERS — must be calibrated from
#   experiments using ml_surrogates/bayesian_calibration.py
# - The plasma enhancement factor (vibrational excitation lowering Ea)
#   is especially uncertain and may range from 0.3 to 1.0
# ============================================================================

# ----- CO2 PLASMA GAS PROPERTIES (Temperature-dependent) -----
# Valid range: 300 K — 20,000 K
# Sources: Murphy (1995), Colombo et al. (2011), Capitelli et al. (2000)

# Electrical conductivity [S/m] — critical for Joule heating
# Near-zero below ~4000 K, rises steeply due to ionization
[Functions]
  # --- Plasma Gas Properties ---
  [sigma_plasma]
    type = PiecewiseLinear
    x = '300   1000  2000  3000  4000  5000  6000  7000  8000  10000 12000 15000 20000'
    y = '1e-10 1e-8  1e-5  0.01  1.0   50    500   2000  4000  6500  8000  9500  12000'
    # Units: S/m
  []

  # Thermal conductivity [W/(m·K)]
  # Includes translational, rotational, vibrational, reactive, and electronic contributions
  [k_plasma]
    type = PiecewiseLinear
    x = '300   1000  2000  3000  4000  5000  6000  7000  8000  10000 12000 15000 20000'
    y = '0.017 0.07  0.15  0.5   1.5   3.0   5.0   4.0   2.5   1.8   3.5   6.0   8.0'
    # Peak near 3500 K (CO2 dissociation) and 14000 K (ionization)
  []

  # Dynamic viscosity [Pa·s]
  [mu_plasma]
    type = PiecewiseLinear
    x = '300    1000   2000   3000   4000   5000   7000   10000  15000  20000'
    y = '1.5e-5 3.5e-5 5.5e-5 7.0e-5 8.0e-5 8.5e-5 7.5e-5 5.0e-5 3.0e-5 2.5e-5'
  []

  # Density [kg/m³] (from ideal gas + composition at LTE)
  [rho_plasma]
    type = PiecewiseLinear
    x = '300   1000  2000  3000  4000  5000  7000  10000 15000 20000'
    y = '1.77  0.53  0.26  0.18  0.13  0.11  0.08  0.06  0.04  0.03'
    # At 1 atm
  []

  # Specific heat Cp [J/(kg·K)]
  [cp_plasma]
    type = PiecewiseLinear
    x = '300   1000  2000  3000  3500  4000  5000  6000  7000  10000 15000 20000'
    y = '840   1200  1500  3000  5000  4000  2500  2000  1800  2500  4000  3000'
    # Large peak near 3500 K from CO2 dissociation enthalpy
  []

  # Net emission coefficient [W/(m³·sr)] — radiation losses
  [radiation_emission]
    type = PiecewiseLinear
    x = '300  3000  5000  7000  8000  10000 12000 15000 20000'
    y = '0    1e2   1e4   1e6   5e6   2e7   8e7   3e8   1e9'
  []

  # --- Black Mass Bed Properties ---
  # Effective thermal conductivity of porous bed [W/(m·K)]
  [k_bed]
    type = PiecewiseLinear
    x = '300  500  800  1000 1200 1500 1800 2000'
    y = '1.5  2.0  2.8  3.5  4.0  5.0  6.0  7.0'
    # Increases with T due to radiation contribution in pores
  []

  # Effective density × Cp for bed [J/(m³·K)]
  [rhocp_bed]
    type = PiecewiseLinear
    x = '300    500    800    1000   1200   1500   1800   2000'
    y = '1.5e6  1.8e6  2.0e6  2.2e6  2.4e6  2.5e6  2.6e6  2.7e6'
  []

  # --- Chemical Kinetic Rate Constants ---
  #
  # *** THESE ARE PLACEHOLDERS — CALIBRATE FROM EXPERIMENTS ***
  # See ml_surrogates/bayesian_calibration.py
  #
  # Which reactions are relevant depends on the extraction hypothesis:
  #   H1 (Carbonate):     k_licoo2_decomp + carbonate formation (not shown)
  #   H2 (Volatilization): k_licoo2_decomp + k_li2o_reduction + li_evap_flux
  #   H3 (Destabilization): k_licoo2_decomp only (pretreatment)
  #   H4 (Selective redox): custom rate law needed
  #
  # The plasma enhancement factor (0.3-1.0) multiplies Ea to account
  # for vibrational excitation lowering effective activation barriers.
  # This is highly uncertain and should be a calibration parameter.

  # CO2 dissociation: CO2 -> CO + O
  # k = A * T^n * exp(-Ea/(R*T))
  [k_co2_dissociation]
    type = ParsedFunction
    expression = '6.9e14 * exp(-52000 / (8.314 * t))'
    # Ea = 52 kJ/mol (thermal), enhanced by plasma (vibrational excitation)
    # 't' here would be mapped from temperature variable
  []

  # Li2O carbothermic reduction: Li2O + CO -> 2Li(g) + CO2
  # (Hypothesis 2 — key reaction for volatilization pathway)
  [k_li2o_reduction]
    type = ParsedFunction
    expression = '2.1e8 * exp(-280000 / (8.314 * t))'
    # Ea = 280 kJ/mol — high activation energy, needs high temperatures
    # Plasma enhancement could reduce effective Ea to ~84-196 kJ/mol
  []

  # LiCoO2 decomposition: LiCoO2 -> 0.5 Li2O + CoO + 0.25 O2
  # (Common to all hypotheses)
  [k_licoo2_decomp]
    type = ParsedFunction
    expression = '1.5e10 * exp(-200000 / (8.314 * t))'
    # Ea = 200 kJ/mol
    # For NMC: adjust Ea (typically 150-250 kJ/mol depending on composition)
    # For LFP: lower Ea (~150 kJ/mol)
  []

  # Li evaporation flux [kg/(m2*s)] — Hertz-Knudsen
  # (Hypothesis 2 only — requires T > 1342 C)
  [li_evap_flux]
    type = ParsedFunction
    expression = '0.9 * (6.941e-3 / (2 * 3.14159 * 8.314 * t))^0.5 * 133.322 * exp(17.8 - 18880/t)'
    # Clausius-Clapeyron vapor pressure for Li metal
    # alpha_evap = 0.9 (accommodation coefficient)
  []
[]
