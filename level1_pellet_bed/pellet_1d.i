# ============================================================================
# Level 1: Minimal Viable Model — 1D Porous Pellet/Particle
# ============================================================================
# This is the RECOMMENDED STARTING POINT (per Argo guidance).
#
# Models a single black mass pellet or particle exposed to CO2 plasma
# species at its surface. Solves:
#   1. Heat equation with plasma heat flux BC
#   2. Reactive gas species diffusion into porous solid (CO, O, CO2*)
#   3. Solid-state lithium depletion (delithiation)
#   4. Lithium product formation (Li2CO3 or Li vapor)
#   5. Porosity evolution
#
# The plasma is NOT simulated — it enters as boundary conditions:
#   - Heat flux q [W/m²]
#   - Reactive species fluxes: Gamma_O, Gamma_CO [mol/(m²·s)]
#   - Gas temperature T_gas [K]
#
# These BCs come from: experiment, external plasma code, or AI surrogate.
#
# Geometry: 1D spherical particle (r = 0 to R_particle)
#   or 1D slab (depth into packed bed)
#
# Coordinate system: Spherical (RSPHERICAL) for single particle
# ============================================================================

[Mesh]
  [gen]
    type = GeneratedMeshGenerator
    dim = 1
    xmin = 0
    xmax = 50e-6       # 50 µm particle radius
    nx = 100
    bias_x = 0.9       # Finer mesh near surface (right boundary)
  []

  coord_type = RSPHERICAL
[]

# ============================================================================
# VARIABLES — The unknowns we solve for
# ============================================================================
[Variables]
  # Temperature [K]
  [T]
    initial_condition = 300
    order = FIRST
    family = LAGRANGE
  []

  # Reactive oxygen species concentration in pores [mol/m³]
  # Represents O, O* from CO2 dissociation in the plasma
  [c_O]
    initial_condition = 0
    order = FIRST
    family = LAGRANGE
  []

  # Reactive carbon species (CO) in pores [mol/m³]
  # CO from CO2 → CO + O in the plasma
  [c_CO]
    initial_condition = 0
    order = FIRST
    family = LAGRANGE
  []

  # Lithium remaining in solid phase [mol/m³]
  # Initially: Li content in LiCoO2/NMC/LFP host lattice
  [c_Li_solid]
    initial_condition = 25000   # mol/m³ (typical for dense cathode)
    order = FIRST
    family = LAGRANGE
  []

  # Lithium product concentration [mol/m³]
  # Could be Li2CO3 (hypothesis 1) or Li_gas (hypothesis 2)
  [c_Li_product]
    initial_condition = 0
    order = FIRST
    family = LAGRANGE
  []
[]

# ============================================================================
# AUX VARIABLES — Derived quantities
# ============================================================================
[AuxVariables]
  [porosity]
    family = MONOMIAL
    order = CONSTANT
    initial_condition = 0.35    # Initial pellet porosity
  []
  [reaction_rate_delithiation]
    family = MONOMIAL
    order = CONSTANT
  []
  [reaction_rate_carbonate]
    family = MONOMIAL
    order = CONSTANT
  []
  [li_conversion]
    family = MONOMIAL
    order = CONSTANT
  []
  [plasma_heat_flux]
    # This would be set by a Function or transferred from plasma surrogate
    family = LAGRANGE
    order = FIRST
    initial_condition = 0
  []
[]

# ============================================================================
# KERNELS — Governing equations (weak form)
# ============================================================================
[Kernels]
  # ===== HEAT EQUATION =====
  # rho*Cp * dT/dt = div(k_eff * grad(T)) + Q_rxn + Q_plasma
  [heat_time]
    type = SpecificHeatConductionTimeDerivative
    variable = T
    specific_heat = cp_eff
    density = rho_eff
  []
  [heat_conduction]
    type = HeatConduction
    variable = T
    diffusion_coefficient = k_eff
  []
  # Reaction heat source/sink
  [heat_reaction]
    type = CoupledForce
    variable = T
    v = reaction_rate_delithiation
    coef = -200000    # J/mol * rate → W/m³ (endothermic delithiation)
    # Negative = endothermic; positive = exothermic
    # Adjust sign based on which hypothesis is active
  []

  # ===== REACTIVE OXYGEN TRANSPORT =====
  # d(eps * c_O)/dt = div(D_O_eff * grad(c_O)) - R_O
  [oxygen_time]
    type = TimeDerivative
    variable = c_O
  []
  [oxygen_diffusion]
    type = MatDiffusion
    variable = c_O
    diffusivity = D_O_eff
  []
  [oxygen_consumption]
    # O consumed by reaction with cathode material
    type = ParsedReaction
    variable = c_O
    expression = '-k_O * c_O * c_Li_solid'
    coupled_variables = 'c_Li_solid'
    material_property_names = 'k_O'
    # First-order in both O and solid Li
  []

  # ===== REACTIVE CO TRANSPORT =====
  # d(eps * c_CO)/dt = div(D_CO_eff * grad(c_CO)) - R_CO
  [co_time]
    type = TimeDerivative
    variable = c_CO
  []
  [co_diffusion]
    type = MatDiffusion
    variable = c_CO
    diffusivity = D_CO_eff
  []
  [co_consumption]
    # CO consumed by carbothermic reduction or carbonate formation
    type = ParsedReaction
    variable = c_CO
    expression = '-k_CO * c_CO * c_Li_solid * exp(-Ea_CO / (8.314 * T))'
    coupled_variables = 'c_Li_solid T'
    material_property_names = 'k_CO Ea_CO'
  []

  # ===== SOLID LITHIUM DEPLETION =====
  # dc_Li/dt = -R_delithiation
  [li_solid_time]
    type = TimeDerivative
    variable = c_Li_solid
  []
  [li_solid_diffusion]
    # Solid-state Li diffusion within particle
    type = MatDiffusion
    variable = c_Li_solid
    diffusivity = D_Li_solid
  []
  [li_solid_reaction]
    # Delithiation driven by reactive species
    # R = k0 * exp(-Ea/(RT)) * c_Li * (c_O^a + c_CO^b)
    type = ParsedReaction
    variable = c_Li_solid
    expression = '-k0_Li * exp(-Ea_Li / (8.314 * T)) * c_Li_solid * (c_O + c_CO)'
    coupled_variables = 'T c_O c_CO'
    material_property_names = 'k0_Li Ea_Li'
  []

  # ===== LITHIUM PRODUCT FORMATION =====
  # Hypothesis 1: Li2CO3
  #   2Li(solid) + CO2* → Li2CO3
  # Hypothesis 2: Li vapor
  #   Li2O + CO → 2Li(g) + CO2
  [li_product_time]
    type = TimeDerivative
    variable = c_Li_product
  []
  [li_product_diffusion]
    # Product diffusion (Li2CO3 stays put; Li vapor diffuses out)
    type = MatDiffusion
    variable = c_Li_product
    diffusivity = D_Li_product
  []
  [li_product_source]
    type = ParsedReaction
    variable = c_Li_product
    expression = 'k0_Li * exp(-Ea_Li / (8.314 * T)) * c_Li_solid * (c_O + c_CO)'
    coupled_variables = 'T c_Li_solid c_O c_CO'
    material_property_names = 'k0_Li Ea_Li'
    # Production rate = consumption rate of solid Li
  []
[]

# ============================================================================
# AUX KERNELS
# ============================================================================
[AuxKernels]
  [compute_porosity]
    type = ParsedAux
    variable = porosity
    expression = '0.35 + 0.25 * (1.0 - c_Li_solid / 25000.0)'
    coupled_variables = 'c_Li_solid'
    execute_on = 'TIMESTEP_END'
    # Porosity increases as solid reacts and material is removed
  []
  [compute_delith_rate]
    type = ParsedAux
    variable = reaction_rate_delithiation
    expression = 'k0 * exp(-Ea / (8.314 * T)) * c_Li_solid * (c_O + c_CO)'
    coupled_variables = 'T c_Li_solid c_O c_CO'
    constant_names = 'k0 Ea'
    constant_expressions = '1.0e6 150000'
    execute_on = 'TIMESTEP_END'
  []
  [compute_li_conversion]
    type = ParsedAux
    variable = li_conversion
    expression = '100.0 * (1.0 - c_Li_solid / 25000.0)'
    coupled_variables = 'c_Li_solid'
    execute_on = 'TIMESTEP_END'
  []
[]

# ============================================================================
# MATERIALS — Property definitions
# ============================================================================
[Materials]
  # Effective thermal properties of porous cathode particle
  [thermal_props]
    type = GenericConstantMaterial
    prop_names  = 'k_eff cp_eff rho_eff'
    prop_values = '2.0   800    3500'
    # k_eff [W/(m·K)], cp [J/(kg·K)], rho [kg/m³]
    # These should be T-dependent in production
  []

  # Effective gas diffusivities in porous particle
  [gas_diffusion]
    type = ParsedMaterial
    property_name = D_O_eff
    expression = '1e-5 * (T / 300)^1.75 * porosity / 3.0'
    coupled_variables = 'T porosity'
    # Knudsen + molecular diffusion, tortuosity factor ~3
  []
  [co_diffusion]
    type = ParsedMaterial
    property_name = D_CO_eff
    expression = '8e-6 * (T / 300)^1.75 * porosity / 3.0'
    coupled_variables = 'T porosity'
  []

  # Solid-state Li diffusion (very slow — rate limiting?)
  [li_solid_diff]
    type = ParsedMaterial
    property_name = D_Li_solid
    expression = '1e-15 * exp(-50000 / (8.314 * T))'
    coupled_variables = 'T'
    # D_Li in LiCoO2 ~ 1e-12 to 1e-16 m²/s depending on T
  []

  # Li product diffusivity
  # If Li2CO3 (solid): very low diffusivity
  # If Li vapor: high diffusivity through pores
  [li_product_diff]
    type = ParsedMaterial
    property_name = D_Li_product
    # Switch based on hypothesis:
    # Hypothesis 1 (carbonate): 1e-18 (essentially immobile solid)
    # Hypothesis 2 (vapor):     1e-4 * porosity (fast gas diffusion)
    expression = '1e-18'      # Carbonate hypothesis (change for vapor)
    coupled_variables = ''
  []

  # Kinetic constants (UNCERTAIN — to be calibrated by Bayesian methods)
  [kinetic_constants]
    type = GenericConstantMaterial
    prop_names  = 'k0_Li   Ea_Li   k_O    k_CO   Ea_CO'
    prop_values = '1.0e6   150000  1.0e3  5.0e5  200000'
    # k0_Li [1/s]: pre-exponential for delithiation
    # Ea_Li [J/mol]: activation energy for delithiation
    # k_O [m³/(mol·s)]: O reaction rate constant
    # k_CO [m³/(mol·s)]: CO reaction rate constant
    # Ea_CO [J/mol]: activation energy for CO reduction
    #
    # NOTE: These are PLACEHOLDER values. Real values must come from:
    #   1. Literature (limited for plasma conditions)
    #   2. DFT calculations
    #   3. Bayesian calibration against experiments
  []
[]

# ============================================================================
# BOUNDARY CONDITIONS
# ============================================================================
[BCs]
  # --- Particle center (r = 0): symmetry ---
  # Natural (zero-flux) BCs automatically satisfied

  # --- Particle surface (r = R): Plasma exposure ---

  # Heat flux from plasma to particle surface
  [surface_heat_flux]
    type = NeumannBC
    variable = T
    boundary = 'right'
    value = 5e5      # W/m² — plasma heat flux (from experiment/surrogate)
    # Typical thermal plasma: 1e4 to 1e6 W/m²
  []
  # Also convective cooling to gas
  [surface_convection]
    type = ConvectiveHeatFluxBC
    variable = T
    boundary = 'right'
    T_infinity = 2000   # Gas temperature near surface [K]
    heat_transfer_coefficient = 200  # W/(m²·K)
  []

  # Reactive species at surface: fixed concentration from plasma
  [surface_O]
    type = DirichletBC
    variable = c_O
    boundary = 'right'
    value = 10.0       # mol/m³ — atomic O concentration from plasma
    # This is the key plasma input — from experiment or surrogate
  []
  [surface_CO]
    type = DirichletBC
    variable = c_CO
    boundary = 'right'
    value = 50.0       # mol/m³ — CO concentration from plasma
    # CO from CO2 dissociation in the arc
  []

  # Li product at surface: swept away (zero for gas, finite for solid)
  [surface_li_product]
    type = DirichletBC
    variable = c_Li_product
    boundary = 'right'
    value = 0          # Li vapor swept away by gas flow
    # For Li2CO3 hypothesis: use NeumannBC (zero flux, stays in place)
  []
[]

# ============================================================================
# FUNCTIONS — Time-dependent plasma conditions
# ============================================================================
[Functions]
  # Plasma heat flux ramp-up (torch ignition)
  [plasma_heat_flux_func]
    type = PiecewiseLinear
    x = '0    0.5   1.0   60    600'
    y = '0    1e5   5e5   5e5   5e5'
    # Ramps from 0 to 5e5 W/m² over 1 second, holds for 10 minutes
  []

  # Reactive species ramp (plasma reaches steady state)
  [co_surface_func]
    type = PiecewiseLinear
    x = '0    1.0   5.0   600'
    y = '0    10    50    50'
  []
[]

# ============================================================================
# PRECONDITIONING
# ============================================================================
[Preconditioning]
  [SMP]
    type = SMP
    full = true
    petsc_options_iname = '-pc_type -pc_factor_mat_solver_type'
    petsc_options_value = 'lu       mumps'
  []
[]

# ============================================================================
# EXECUTIONER
# ============================================================================
[Executioner]
  type = Transient

  scheme = bdf2
  end_time = 600      # 10 minutes of plasma treatment

  solve_type = NEWTON
  nl_rel_tol = 1e-8
  nl_abs_tol = 1e-10
  nl_max_its = 15

  l_tol = 1e-5
  l_max_its = 100

  [TimeStepper]
    type = IterationAdaptiveDT
    dt = 0.001          # Start small (fast initial heating)
    optimal_iterations = 6
    growth_factor = 2.0
    cutback_factor = 0.5
  []
[]

# ============================================================================
# POSTPROCESSORS
# ============================================================================
[Postprocessors]
  [surface_temperature]
    type = SideAverageValue
    variable = T
    boundary = 'right'
  []
  [center_temperature]
    type = SideAverageValue
    variable = T
    boundary = 'left'
  []
  [avg_li_solid]
    type = ElementAverageValue
    variable = c_Li_solid
  []
  [li_conversion_pct]
    type = ElementAverageValue
    variable = li_conversion
  []
  [avg_porosity]
    type = ElementAverageValue
    variable = porosity
  []
  [surface_li_product_flux]
    type = SideDiffusiveFluxAverage
    variable = c_Li_product
    boundary = 'right'
    diffusivity = D_Li_product
  []
  [total_li_product]
    type = ElementIntegralVariablePostprocessor
    variable = c_Li_product
  []
[]

# ============================================================================
# OUTPUTS
# ============================================================================
[Outputs]
  exodus = true
  csv = true
  console = true

  [output]
    type = Exodus
    interval = 10
    file_base = 'pellet_1d_out'
  []
[]
