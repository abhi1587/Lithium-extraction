# ============================================================================
# Black Mass Bed — Conjugate Heat Transfer + Reaction Kinetics
# (PHASE II/III — Use after mechanism is validated experimentally)
# ============================================================================
#
# *** NOTE ***
# This is the 2D-RZ version intended for use as a MultiApp sub-app.
# For initial work, START with level1_pellet_bed/pellet_1d.i instead,
# which is a simpler 1D model that runs in seconds.
#
# This sub-app solves:
#   1. Heat conduction in the porous black mass bed
#   2. Chemical decomposition kinetics (LiCoO2 -> Li2O + CoO)
#   3. Carbothermic reduction (Li2O + CO -> 2Li(g) + CO2)
#   4. Li evaporation from bed surface (Hertz-Knudsen)
#   5. Phase tracking (solid -> liquid -> gas transitions)
#
# Coupled to plasma_arc via MultiApp (receives heat flux at bed surface)
#
# The kinetic constants here are PLACEHOLDERS. Use Bayesian calibration
# (ml_surrogates/bayesian_calibration.py) to infer real values from
# experimental data before trusting quantitative predictions.
# ============================================================================

[Mesh]
  [bed_mesh]
    type = GeneratedMeshGenerator
    dim = 2
    xmin = 0
    xmax = 0.05   # Chamber radius
    ymin = 0
    ymax = 0.02   # Bed thickness
    nx = 100
    ny = 40
    elem_type = QUAD9
  []

  coord_type = RZ
  rz_coord_axis = Y
[]

# ============================================================================
# VARIABLES
# ============================================================================
[Variables]
  [T_bed]
    family = LAGRANGE
    order = SECOND
    initial_condition = 300
  []

  # Phase fractions / species in solid
  [C_Li2O]
    # Concentration of Li2O in bed [mol/m³]
    family = LAGRANGE
    order = FIRST
    initial_condition = 5000  # mol/m³ (from LiCoO2 content)
  []
  [C_LiCoO2]
    # Unreacted LiCoO2 concentration [mol/m³]
    family = LAGRANGE
    order = FIRST
    initial_condition = 12000  # mol/m³
  []
  [C_CoO]
    # CoO product [mol/m³]
    family = LAGRANGE
    order = FIRST
    initial_condition = 0
  []
  [C_Li_gas]
    # Li vapor concentration at bed surface [mol/m³]
    family = LAGRANGE
    order = FIRST
    initial_condition = 0
  []
  [phi_liquid]
    # Liquid (melt) fraction — for sintering/melting tracking
    family = LAGRANGE
    order = FIRST
    initial_condition = 0
  []
[]

# ============================================================================
# AUX VARIABLES
# ============================================================================
[AuxVariables]
  [heat_flux_from_plasma]
    # Received from plasma arc sub-app via MultiApp transfer
    family = LAGRANGE
    order = FIRST
  []
  [CO_concentration]
    # CO gas penetrating into bed pores (from plasma)
    family = LAGRANGE
    order = FIRST
  []
  [porosity]
    family = MONOMIAL
    order = CONSTANT
    initial_condition = 0.45  # Initial bed porosity
  []
  [li_extraction_rate]
    family = MONOMIAL
    order = CONSTANT
  []
  [reaction_enthalpy]
    family = MONOMIAL
    order = CONSTANT
  []
[]

# ============================================================================
# KERNELS
# ============================================================================
[Kernels]
  # --- Heat conduction in bed ---
  [bed_heat_time]
    type = HeatConductionTimeDerivative
    variable = T_bed
    specific_heat = cp_bed_mat
    density_name = rho_bed_mat
  []
  [bed_heat_conduction]
    type = HeatConduction
    variable = T_bed
    diffusion_coefficient = k_eff_bed
  []

  # Endothermic reaction heat sink (carbothermic reduction)
  [reaction_heat_sink]
    type = CoupledReactionHeatSource
    variable = T_bed
    reaction_rate_var = li_extraction_rate
    enthalpy = -280000  # J/mol (endothermic Li2O + CO → 2Li + CO2)
  []

  # Latent heat of Li evaporation
  [li_evaporation_heat]
    type = LatentHeatSource
    variable = T_bed
    phase_variable = C_Li_gas
    latent_heat = 147000  # J/mol (Li vaporization enthalpy)
  []

  # --- LiCoO2 decomposition kinetics ---
  # LiCoO2 → 0.5 Li2O + CoO + 0.25 O2
  [licoo2_decomp]
    type = TimeDerivative
    variable = C_LiCoO2
  []
  [licoo2_reaction]
    type = ArrheniusReaction
    variable = C_LiCoO2
    temperature = T_bed
    pre_exponential = 1.5e10
    activation_energy = 200000  # J/mol
    reaction_order = 1
    sign = -1  # Consumption
  []

  # --- Li2O evolution ---
  [li2o_time]
    type = TimeDerivative
    variable = C_Li2O
  []
  [li2o_production]
    # Produced from LiCoO2 decomposition (stoich: 0.5 mol Li2O per mol LiCoO2)
    type = CoupledArrheniusSource
    variable = C_Li2O
    coupled_variable = C_LiCoO2
    temperature = T_bed
    pre_exponential = 1.5e10
    activation_energy = 200000
    stoichiometric_coeff = 0.5
  []
  [li2o_consumption]
    # Consumed by carbothermic reduction: Li2O + CO → 2Li(g) + CO2
    type = ArrheniusReaction
    variable = C_Li2O
    temperature = T_bed
    pre_exponential = 2.1e8
    activation_energy = 280000  # J/mol
    reaction_order = 1
    sign = -1
    coupled_reactant = CO_concentration  # Needs CO from gas phase
  []

  # --- CoO production ---
  [coo_time]
    type = TimeDerivative
    variable = C_CoO
  []
  [coo_production]
    type = CoupledArrheniusSource
    variable = C_CoO
    coupled_variable = C_LiCoO2
    temperature = T_bed
    pre_exponential = 1.5e10
    activation_energy = 200000
    stoichiometric_coeff = 1.0
  []

  # --- Li vapor generation ---
  [li_gas_time]
    type = TimeDerivative
    variable = C_Li_gas
  []
  [li_gas_production]
    # From carbothermic reduction (2 mol Li per mol Li2O)
    type = CoupledArrheniusSource
    variable = C_Li_gas
    coupled_variable = C_Li2O
    temperature = T_bed
    pre_exponential = 2.1e8
    activation_energy = 280000
    stoichiometric_coeff = 2.0
    coupled_reactant = CO_concentration
  []
  [li_gas_diffusion]
    # Li vapor diffusion through porous bed to surface
    type = MatDiffusion
    variable = C_Li_gas
    diffusivity = 'li_vapor_diffusivity'
  []

  # --- Melt fraction evolution ---
  [melting]
    type = TimeDerivative
    variable = phi_liquid
  []
  [melt_kinetics]
    type = MeltingKinetics
    variable = phi_liquid
    temperature = T_bed
    solidus_temperature = 1100   # K (approximate for mixed oxide)
    liquidus_temperature = 1400  # K
  []
[]

# ============================================================================
# AUX KERNELS
# ============================================================================
[AuxKernels]
  [compute_li_rate]
    type = ArrheniusRateAux
    variable = li_extraction_rate
    temperature = T_bed
    concentration = C_Li2O
    pre_exponential = 2.1e8
    activation_energy = 280000
    execute_on = 'TIMESTEP_END'
  []
  [compute_porosity]
    type = ParsedAux
    variable = porosity
    expression = '0.45 + 0.15 * (1.0 - C_LiCoO2 / 12000.0)'
    coupled_variables = 'C_LiCoO2'
    execute_on = 'TIMESTEP_END'
    # Porosity increases as solid reacts
  []
[]

# ============================================================================
# MATERIALS
# ============================================================================
[Materials]
  [bed_thermal]
    type = GenericFunctionMaterial
    prop_names  = 'k_eff_bed cp_bed_mat rho_bed_mat'
    prop_values = 'k_bed     900        2800'
    # k_eff_bed from properties file (temperature-dependent)
    # cp, rho are simplified constants (should also be T-dependent)
  []
  [bed_diffusion]
    type = ParsedMaterial
    property_name = li_vapor_diffusivity
    expression = '1e-5 * (T_bed / 1000)^1.75 * porosity'
    coupled_variables = 'T_bed porosity'
    # Effective diffusivity through porous bed
  []
[]

# ============================================================================
# BOUNDARY CONDITIONS
# ============================================================================
[BCs]
  # --- Bed top surface (receives heat from plasma) ---
  [bed_top_heat_flux]
    type = CoupledNeumannBC
    variable = T_bed
    boundary = 'top'    # Bed surface facing plasma
    coupled_var = heat_flux_from_plasma
  []

  # --- Bed top: Li vapor escapes ---
  [li_gas_escape]
    type = DirichletBC
    variable = C_Li_gas
    boundary = 'top'
    value = 0  # Li vapor swept away by gas flow
  []

  # --- Bed bottom: insulated or cooled crucible ---
  [bed_bottom_cooling]
    type = ConvectiveHeatFluxBC
    variable = T_bed
    boundary = 'bottom'
    T_infinity = 300
    heat_transfer_coefficient = 50  # W/(m²·K), mild cooling
  []

  # --- Bed sides: wall losses ---
  [bed_side_wall]
    type = ConvectiveHeatFluxBC
    variable = T_bed
    boundary = 'right'
    T_infinity = 400
    heat_transfer_coefficient = 100
  []

  # --- Axis symmetry ---
  # (Natural BC — zero flux, automatically satisfied)
[]

# ============================================================================
# FUNCTIONS
# ============================================================================
!include ../properties/plasma_properties.i

# ============================================================================
# EXECUTIONER
# ============================================================================
[Executioner]
  type = Transient

  scheme = bdf2
  dt = 0.01        # seconds
  end_time = 600   # 10 minutes of processing

  solve_type = PJFNK
  nl_rel_tol = 1e-8
  nl_abs_tol = 1e-10
  nl_max_its = 15

  l_tol = 1e-5
  l_max_its = 100

  [TimeStepper]
    type = IterationAdaptiveDT
    dt = 0.01
    optimal_iterations = 6
    growth_factor = 2.0
    cutback_factor = 0.5
  []
[]

# ============================================================================
# POSTPROCESSORS
# ============================================================================
[Postprocessors]
  [max_bed_temp]
    type = ElementExtremeValue
    variable = T_bed
    value_type = max
  []
  [avg_bed_temp]
    type = ElementAverageValue
    variable = T_bed
  []
  [total_Li2O_remaining]
    type = ElementIntegralVariablePostprocessor
    variable = C_Li2O
  []
  [total_LiCoO2_remaining]
    type = ElementIntegralVariablePostprocessor
    variable = C_LiCoO2
  []
  [total_Li_extracted]
    type = SideIntegralVariablePostprocessor
    variable = C_Li_gas
    boundary = 'top'
  []
  [li_recovery_percent]
    type = ParsedPostprocessor
    expression = '100.0 * (1.0 - total_Li2O_remaining / 5000.0)'
    pp_names = 'total_Li2O_remaining'
    # Approximate recovery percentage
  []
  [avg_melt_fraction]
    type = ElementAverageValue
    variable = phi_liquid
  []
  [max_melt_fraction]
    type = ElementExtremeValue
    variable = phi_liquid
    value_type = max
  []
[]

# ============================================================================
# OUTPUTS
# ============================================================================
[Outputs]
  exodus = true
  csv = true
  console = true

  [bed_output]
    type = Exodus
    interval = 5
    file_base = 'bed_ht_out'
  []
[]
