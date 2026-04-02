# ============================================================================
# CO2 Plasma Arc Model — Standalone  (PHASE III — ADVANCED / OPTIONAL)
# ============================================================================
#
# *** IMPORTANT (per Argo/INL guidance) ***
# MOOSE is NOT the natural platform for first-principles plasma physics.
# This file is provided for completeness but is NOT the recommended
# starting point. For plasma boundary conditions, prefer:
#   - Experimental measurements (OES, thermocouples, mass spec)
#   - External plasma codes (COMSOL, ZDPlasKin, OpenFOAM)
#   - AI surrogates (ml_surrogates/plasma_properties_nn.py)
#
# START with level1_pellet_bed/pellet_1d.i instead.
#
# If you DO proceed with this file, it solves:
#   - Navier-Stokes (compressible, variable-density flow)
#   - Energy equation with Joule heating & radiation losses
#   - Electric potential (current continuity) for Joule heating
#   - Species transport (CO2, CO, O, O2 equilibrium)
#
# Assumptions:
#   - Axisymmetric (RZ coordinates)
#   - Local Thermodynamic Equilibrium (LTE) for plasma properties
#   - Optically thin radiation (net emission coefficient)
#   - Steady-state arc (time-stepping for convergence)
#
# What this does NOT capture (limitations of LTE/MOOSE approach):
#   - Electron energy distribution functions (non-equilibrium)
#   - Sheath formation at electrodes
#   - Vibrational excitation of CO2 (key for plasma enhancement)
#   - Charged particle dynamics
#   - Electromagnetic discharge behavior
# ============================================================================

[Mesh]
  [file_mesh]
    type = FileMeshGenerator
    file = '../mesh/plasma_reactor.msh'
  []
  [plasma_domain]
    type = SubdomainBoundingBoxGenerator
    input = file_mesh
    block_id = 1
    block_name = 'plasma_gas'
    bottom_left = '0 0.02 0'
    top_right = '0.05 0.12 0'
  []

  coord_type = RZ
  rz_coord_axis = Y
[]

# ============================================================================
# VARIABLES
# ============================================================================
[Variables]
  # --- Flow variables (INCOMPRESSIBLE-with-variable-density approach) ---
  [velocity_r]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
  []
  [velocity_z]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
  []
  [pressure]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
  []

  # --- Temperature ---
  [T]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
    initial_condition = 500  # K
  []

  # --- Electric potential (for Joule heating) ---
  [phi]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
  []

  # --- Species mass fractions ---
  [Y_CO2]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
    initial_condition = 1.0  # Pure CO2 inlet
  []
  [Y_CO]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
    initial_condition = 0.0
  []
  [Y_O]
    family = LAGRANGE
    order = FIRST
    block = 'plasma_gas'
    initial_condition = 0.0
  []
[]

# ============================================================================
# AUXILIARY VARIABLES
# ============================================================================
[AuxVariables]
  [joule_heating]
    family = MONOMIAL
    order = CONSTANT
  []
  [radiation_loss]
    family = MONOMIAL
    order = CONSTANT
  []
  [current_density_r]
    family = MONOMIAL
    order = CONSTANT
  []
  [current_density_z]
    family = MONOMIAL
    order = CONSTANT
  []
  [plasma_density]
    family = MONOMIAL
    order = CONSTANT
  []
  [electrical_conductivity]
    family = MONOMIAL
    order = CONSTANT
  []
[]

# ============================================================================
# KERNELS
# ============================================================================
[Kernels]
  # --- Navier-Stokes: Momentum (r-direction) ---
  [momentum_r_time]
    type = TimeDerivative
    variable = velocity_r
  []
  [momentum_r_convection]
    type = INSMomentumConvection
    variable = velocity_r
    component = 0
    velocity = 'velocity_r velocity_z'
  []
  [momentum_r_diffusion]
    type = INSMomentumDiffusion
    variable = velocity_r
    component = 0
    velocity = 'velocity_r velocity_z'
  []
  [momentum_r_pressure]
    type = INSMomentumPressure
    variable = velocity_r
    component = 0
    pressure = pressure
  []
  [momentum_r_lorentz]
    type = LorentzForce
    variable = velocity_r
    component = 0
    electric_potential = phi
    # J × B force from self-magnetic field (arc constriction)
  []

  # --- Navier-Stokes: Momentum (z-direction) ---
  [momentum_z_time]
    type = TimeDerivative
    variable = velocity_z
  []
  [momentum_z_convection]
    type = INSMomentumConvection
    variable = velocity_z
    component = 1
    velocity = 'velocity_r velocity_z'
  []
  [momentum_z_diffusion]
    type = INSMomentumDiffusion
    variable = velocity_z
    component = 1
    velocity = 'velocity_r velocity_z'
  []
  [momentum_z_pressure]
    type = INSMomentumPressure
    variable = velocity_z
    component = 1
    pressure = pressure
  []
  [momentum_z_buoyancy]
    type = INSBoussinesqBodyForce
    variable = velocity_z
    component = 1
    temperature = T
    ref_temp = 500
    gravity = '0 -9.81 0'
  []

  # --- Mass continuity ---
  [mass_continuity]
    type = INSMassConservation
    variable = pressure
    velocity = 'velocity_r velocity_z'
  []

  # --- Energy equation ---
  [energy_time]
    type = HeatConductionTimeDerivative
    variable = T
  []
  [energy_conduction]
    type = HeatConduction
    variable = T
    diffusion_coefficient = thermal_conductivity
  []
  [energy_convection]
    type = ConservativeAdvection
    variable = T
    velocity = 'velocity_r velocity_z 0'
    # Simplified; full enthalpy transport preferred
  []
  [energy_joule_heating]
    type = JouleHeatingSource
    variable = T
    electric_potential = phi
    electrical_conductivity = electrical_conductivity
  []
  [energy_radiation_loss]
    type = PlasmaRadiationLoss
    variable = T
    # Uses net emission coefficient from properties
  []

  # --- Electric potential (current continuity: ∇·(σ∇φ) = 0) ---
  [electric_potential]
    type = HeatConduction
    variable = phi
    diffusion_coefficient = electrical_conductivity
    # Mathematically identical to ∇·(σ∇φ) = 0
  []

  # --- Species transport: CO2 ---
  [co2_time]
    type = TimeDerivative
    variable = Y_CO2
  []
  [co2_advection]
    type = ConservativeAdvection
    variable = Y_CO2
    velocity = 'velocity_r velocity_z 0'
  []
  [co2_diffusion]
    type = MatDiffusion
    variable = Y_CO2
    diffusivity = 'species_diffusivity'
  []
  [co2_reaction]
    type = CoupledReactionSource
    variable = Y_CO2
    reaction_rate = -1.0
    # CO2 consumption rate from dissociation kinetics
    temperature = T
    activation_energy = 52000   # J/mol
    pre_exponential = 6.9e14
  []

  # --- Species transport: CO ---
  [co_time]
    type = TimeDerivative
    variable = Y_CO
  []
  [co_advection]
    type = ConservativeAdvection
    variable = Y_CO
    velocity = 'velocity_r velocity_z 0'
  []
  [co_diffusion]
    type = MatDiffusion
    variable = Y_CO
    diffusivity = 'species_diffusivity'
  []
  [co_production]
    type = CoupledReactionSource
    variable = Y_CO
    reaction_rate = 1.0
    temperature = T
    coupled_species = Y_CO2
  []

  # --- Species transport: O (atomic oxygen) ---
  [o_time]
    type = TimeDerivative
    variable = Y_O
  []
  [o_advection]
    type = ConservativeAdvection
    variable = Y_O
    velocity = 'velocity_r velocity_z 0'
  []
  [o_diffusion]
    type = MatDiffusion
    variable = Y_O
    diffusivity = 'species_diffusivity'
  []
[]

# ============================================================================
# AUX KERNELS
# ============================================================================
[AuxKernels]
  [compute_joule_heating]
    type = JouleHeatingAux
    variable = joule_heating
    electric_potential = phi
    electrical_conductivity = electrical_conductivity
    execute_on = 'TIMESTEP_END'
  []
  [compute_radiation]
    type = PlasmaRadiationAux
    variable = radiation_loss
    temperature = T
    execute_on = 'TIMESTEP_END'
  []
  [compute_density]
    type = FunctionAux
    variable = plasma_density
    function = rho_plasma
  []
  [compute_sigma]
    type = FunctionAux
    variable = electrical_conductivity
    function = sigma_plasma
  []
  [current_r]
    type = CurrentDensityAux
    variable = current_density_r
    component = 0
    electric_potential = phi
    conductivity = electrical_conductivity
  []
  [current_z]
    type = CurrentDensityAux
    variable = current_density_z
    component = 1
    electric_potential = phi
    conductivity = electrical_conductivity
  []
[]

# ============================================================================
# MATERIALS
# ============================================================================
[Materials]
  [plasma_transport]
    type = GenericFunctionMaterial
    block = 'plasma_gas'
    prop_names  = 'thermal_conductivity dynamic_viscosity density specific_heat
                   electrical_conductivity species_diffusivity'
    prop_values = 'k_plasma mu_plasma rho_plasma cp_plasma sigma_plasma 1e-4'
    # species_diffusivity is a rough estimate; should be T-dependent
  []
[]

# ============================================================================
# BOUNDARY CONDITIONS
# ============================================================================
[BCs]
  # --- Electrode (cathode) ---
  [electrode_no_slip_r]
    type = DirichletBC
    variable = velocity_r
    boundary = 'electrode_surface'
    value = 0
  []
  [electrode_no_slip_z]
    type = DirichletBC
    variable = velocity_z
    boundary = 'electrode_surface'
    value = 0
  []
  [electrode_temp]
    type = DirichletBC
    variable = T
    boundary = 'electrode_surface'
    value = 3500  # K — cathode tip temperature
  []
  [electrode_potential]
    type = DirichletBC
    variable = phi
    boundary = 'electrode_surface'
    value = 0  # Reference potential
  []

  # --- CO2 Gas Inlet ---
  [inlet_vr]
    type = DirichletBC
    variable = velocity_r
    boundary = 'gas_inlet'
    value = 0
  []
  [inlet_vz]
    type = DirichletBC
    variable = velocity_z
    boundary = 'gas_inlet'
    value = -5.0  # m/s downward (into chamber)
  []
  [inlet_temp]
    type = DirichletBC
    variable = T
    boundary = 'gas_inlet'
    value = 300  # K — cold CO2
  []
  [inlet_co2]
    type = DirichletBC
    variable = Y_CO2
    boundary = 'gas_inlet'
    value = 1.0
  []
  [inlet_co]
    type = DirichletBC
    variable = Y_CO
    boundary = 'gas_inlet'
    value = 0.0
  []

  # --- Chamber walls ---
  [wall_no_slip_r]
    type = DirichletBC
    variable = velocity_r
    boundary = 'chamber_wall'
    value = 0
  []
  [wall_no_slip_z]
    type = DirichletBC
    variable = velocity_z
    boundary = 'chamber_wall'
    value = 0
  []
  [wall_cooling]
    type = ConvectiveHeatFluxBC
    variable = T
    boundary = 'chamber_wall'
    T_infinity = 350  # Cooling water at 350 K
    heat_transfer_coefficient = 500  # W/(m²·K)
  []

  # --- Bed surface (interface) ---
  [bed_surface_potential]
    type = NeumannBC
    variable = phi
    boundary = 'bed_surface'
    value = 100  # A/m² — current density at anode (bed acts as anode)
    # In practice, this depends on arc current setting
  []

  # --- Axis of symmetry ---
  [axis_vr]
    type = DirichletBC
    variable = velocity_r
    boundary = 'axis_of_symmetry'
    value = 0
  []
  [axis_dphi_dr]
    type = NeumannBC
    variable = phi
    boundary = 'axis_of_symmetry'
    value = 0
  []
[]

# ============================================================================
# FUNCTIONS (Material properties — loaded from properties file)
# ============================================================================
!include ../properties/plasma_properties.i

# ============================================================================
# PRECONDITIONING
# ============================================================================
[Preconditioning]
  [SMP]
    type = SMP
    full = true
    # Strongly coupled system requires full coupling
    petsc_options_iname = '-pc_type -pc_factor_mat_solver_type -ksp_type'
    petsc_options_value = 'lu       mumps                      preonly'
  []
[]

# ============================================================================
# EXECUTIONER
# ============================================================================
[Executioner]
  type = Transient

  # Use pseudo-transient continuation for steady-state arc
  scheme = bdf2
  dt = 1e-5          # Initial timestep
  num_steps = 5000
  steady_state_detection = true
  steady_state_tolerance = 1e-6

  solve_type = NEWTON
  nl_rel_tol = 1e-8
  nl_abs_tol = 1e-10
  nl_max_its = 20

  l_tol = 1e-6
  l_max_its = 200

  # Automatic timestep control
  [TimeStepper]
    type = IterationAdaptiveDT
    dt = 1e-5
    optimal_iterations = 8
    growth_factor = 1.5
    cutback_factor = 0.5
  []

  # Line search for robustness
  line_search = 'bt'
[]

# ============================================================================
# POSTPROCESSORS
# ============================================================================
[Postprocessors]
  [max_temperature]
    type = ElementExtremeValue
    variable = T
    value_type = max
    execute_on = 'TIMESTEP_END'
  []
  [avg_bed_surface_temp]
    type = SideAverageValue
    variable = T
    boundary = 'bed_surface'
    execute_on = 'TIMESTEP_END'
  []
  [total_joule_power]
    type = ElementIntegralVariablePostprocessor
    variable = joule_heating
    block = 'plasma_gas'
    execute_on = 'TIMESTEP_END'
  []
  [total_radiation_loss]
    type = ElementIntegralVariablePostprocessor
    variable = radiation_loss
    block = 'plasma_gas'
    execute_on = 'TIMESTEP_END'
  []
  [arc_current]
    type = SideIntegralVariablePostprocessor
    variable = current_density_z
    boundary = 'electrode_surface'
    execute_on = 'TIMESTEP_END'
  []
  [co2_conversion]
    type = ElementAverageValue
    variable = Y_CO
    block = 'plasma_gas'
    execute_on = 'TIMESTEP_END'
  []
  [outlet_velocity]
    type = SideAverageValue
    variable = velocity_z
    boundary = 'bed_surface'
    execute_on = 'TIMESTEP_END'
  []
[]

# ============================================================================
# OUTPUTS
# ============================================================================
[Outputs]
  exodus = true
  csv = true
  console = true
  checkpoint = true

  [high_freq]
    type = Exodus
    interval = 10
    file_base = 'plasma_arc_out'
  []
[]
