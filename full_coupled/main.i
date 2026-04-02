# ============================================================================
# MAIN DRIVER — Fully Coupled CO2 Plasma + Black Mass Simulation
# (PHASE III — Only after mechanism is experimentally validated)
# ============================================================================
#
# *** IMPORTANT (per Argo/INL guidance) ***
# This is the ADVANCED, REACTOR-SCALE model. Do NOT start here.
# Start with: level1_pellet_bed/pellet_1d.i
#
# Only build this after:
#   1. Experiments confirm CO2 plasma actually extracts Li
#   2. Dominant mechanism is identified (carbonate? volatilization?)
#   3. Kinetic parameters are calibrated (bayesian_calibration.py)
#   4. 1D model results are validated against experiments
#
# MultiApp architecture:
#   main.i (this file) — Orchestrator
#     ├── plasma_arc sub-app      (gas flow, EM, species transport)
#     ├── bed_reaction sub-app    (heat transfer, chemical kinetics)
#     └── li_collection sub-app   (downstream Li vapor condensation)
#
# Transfers:
#   plasma -> bed:    heat flux, CO concentration at interface
#   bed -> plasma:    Li vapor flux, surface temperature (BC update)
#   bed -> collector: Li vapor flux at bed surface
#
# This uses MOOSE's MultiApp + Transfer system for domain decomposition
# ============================================================================

[Mesh]
  # Minimal mesh for the orchestrator (transfers happen on sub-app meshes)
  [gen]
    type = GeneratedMeshGenerator
    dim = 1
    nx = 1
  []
[]

[Problem]
  solve = false  # No equations solved at this level
[]

# ============================================================================
# MULTI-APPS
# ============================================================================
[MultiApps]
  [plasma_app]
    type = TransientMultiApp
    input_files = '../plasma_arc/plasma_arc.i'
    app_type = MooseApp
    execute_on = 'TIMESTEP_BEGIN'
    positions = '0 0 0'
    sub_cycling = true
    max_procs_per_app = 16
  []

  [bed_app]
    type = TransientMultiApp
    input_files = '../conjugate_ht/bed_heat_transfer.i'
    app_type = MooseApp
    execute_on = 'TIMESTEP_END'
    positions = '0 0 0'
    sub_cycling = true
    max_procs_per_app = 8
  []

  [li_collector_app]
    type = TransientMultiApp
    input_files = '../li_collection/li_condenser.i'
    app_type = MooseApp
    execute_on = 'TIMESTEP_END'
    positions = '0 0 0'
    max_procs_per_app = 4
  []
[]

# ============================================================================
# TRANSFERS
# ============================================================================
[Transfers]
  # ----- Plasma → Bed -----
  [heat_flux_to_bed]
    type = MultiAppNearestNodeTransfer
    from_multi_app = plasma_app
    to_multi_app = bed_app
    source_variable = T           # Plasma temperature at bed surface
    variable = heat_flux_from_plasma
    from_boundary = 'bed_surface'
    to_boundary = 'top'
    # In practice, use a heat flux computation or
    # MultiAppConservativeTransfer for energy conservation
  []

  [co_to_bed]
    type = MultiAppNearestNodeTransfer
    from_multi_app = plasma_app
    to_multi_app = bed_app
    source_variable = Y_CO
    variable = CO_concentration
    from_boundary = 'bed_surface'
    to_boundary = 'top'
  []

  # ----- Bed → Plasma -----
  [bed_temp_to_plasma]
    type = MultiAppNearestNodeTransfer
    from_multi_app = bed_app
    to_multi_app = plasma_app
    source_variable = T_bed
    variable = T
    from_boundary = 'top'
    to_boundary = 'bed_surface'
    # Updates plasma BC with actual bed surface temperature
  []

  [li_vapor_to_plasma]
    type = MultiAppNearestNodeTransfer
    from_multi_app = bed_app
    to_multi_app = plasma_app
    source_variable = C_Li_gas
    variable = Y_O   # Placeholder — should be Y_Li in full model
    from_boundary = 'top'
    to_boundary = 'bed_surface'
  []

  # ----- Bed → Li Collector -----
  [li_flux_to_collector]
    type = MultiAppPostprocessorTransfer
    from_multi_app = bed_app
    to_multi_app = li_collector_app
    from_postprocessor = total_Li_extracted
    to_postprocessor = incoming_li_flux
  []
[]

# ============================================================================
# EXECUTIONER
# ============================================================================
[Executioner]
  type = Transient

  dt = 0.1         # Orchestrator timestep
  end_time = 600   # 10 minutes of processing

  [TimeStepper]
    type = IterationAdaptiveDT
    dt = 0.1
    optimal_iterations = 6
    growth_factor = 1.5
    cutback_factor = 0.5
  []
[]

# ============================================================================
# POSTPROCESSORS (Aggregated results)
# ============================================================================
[Postprocessors]
  [simulation_time]
    type = TimePostprocessor
    execute_on = 'TIMESTEP_END'
  []
[]

# ============================================================================
# OUTPUTS
# ============================================================================
[Outputs]
  csv = true
  console = true

  [main_out]
    type = CSV
    file_base = 'coupled_simulation_results'
    interval = 1
  []
[]
