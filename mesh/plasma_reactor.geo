// ============================================================================
// Gmsh geometry for CO2 Plasma Reactor with Black Mass Bed
// ============================================================================
// Geometry: Axisymmetric transferred-arc plasma reactor
//   - Cathode (tungsten electrode) at top
//   - CO2 gas injection annulus
//   - Cylindrical reactor chamber
//   - Black mass bed (porous packed bed) at bottom
//   - Gas outlet (for Li vapor collection)
// ============================================================================

SetFactory("OpenCASCADE");

// --- Dimensions (meters) ---
R_electrode  = 0.005;    // Electrode radius
R_nozzle_in  = 0.008;    // Gas nozzle inner radius
R_nozzle_out = 0.012;    // Gas nozzle outer radius
R_chamber    = 0.050;    // Chamber radius
R_outlet     = 0.020;    // Outlet radius

H_electrode  = 0.030;    // Electrode protrusion length
H_gap        = 0.040;    // Arc gap (electrode tip to bed surface)
H_bed        = 0.020;    // Black mass bed thickness
H_chamber    = 0.120;    // Total chamber height
H_outlet     = 0.030;    // Outlet channel length

// --- Mesh sizing ---
lc_fine   = 0.0005;   // Near electrode/arc region
lc_medium = 0.002;    // Chamber bulk
lc_coarse = 0.004;    // Far-field / walls
lc_bed    = 0.001;    // Black mass bed

// ============================================================================
// Points — Axisymmetric cross-section (r-z plane)
// ============================================================================

// Axis of symmetry (r = 0)
Point(1) = {0, H_chamber, 0, lc_fine};              // Top center
Point(2) = {0, H_chamber - H_electrode, 0, lc_fine}; // Electrode tip
Point(3) = {0, H_bed, 0, lc_fine};                   // Bed top surface (axis)
Point(4) = {0, 0, 0, lc_coarse};                     // Bed bottom (axis)

// Electrode boundary
Point(5) = {R_electrode, H_chamber, 0, lc_fine};
Point(6) = {R_electrode, H_chamber - H_electrode, 0, lc_fine};

// Gas nozzle
Point(7) = {R_nozzle_in, H_chamber, 0, lc_medium};
Point(8) = {R_nozzle_out, H_chamber, 0, lc_medium};

// Chamber walls
Point(9)  = {R_chamber, H_chamber, 0, lc_coarse};
Point(10) = {R_chamber, H_bed, 0, lc_coarse};
Point(11) = {R_chamber, 0, 0, lc_coarse};

// Outlet
Point(12) = {R_outlet, H_bed, 0, lc_medium};
Point(13) = {R_outlet, H_bed + H_outlet, 0, lc_medium};

// ============================================================================
// Lines
// ============================================================================

// Axis
Line(1) = {1, 2};   // Along electrode
Line(2) = {2, 3};   // Arc gap (axis)
Line(3) = {3, 4};   // Through bed (axis)

// Electrode surface
Line(4) = {1, 5};
Line(5) = {5, 6};
Line(6) = {6, 2};   // Electrode tip (curved in reality, line here)

// Nozzle
Line(7) = {5, 7};
Line(8) = {7, 8};

// Chamber top wall
Line(9) = {8, 9};

// Chamber right wall
Line(10) = {9, 10};

// Bed bottom
Line(11) = {10, 11};
Line(12) = {11, 4};

// Bed top surface
Line(13) = {10, 3};

// ============================================================================
// Surfaces
// ============================================================================

// Plasma/Gas domain (arc gap + chamber above bed)
Curve Loop(1) = {2, -13, -10, -9, -8, -7, 5, 6};
Plane Surface(1) = {1};

// Black mass bed domain
Curve Loop(2) = {3, -12, -11, 13};
Plane Surface(2) = {2};

// ============================================================================
// Physical groups for MOOSE boundary/block assignment
// ============================================================================

// Blocks
Physical Surface("plasma_gas_domain") = {1};
Physical Surface("black_mass_bed") = {2};

// Boundaries
Physical Curve("axis_of_symmetry") = {1, 2, 3};
Physical Curve("electrode_surface") = {4, 5, 6};
Physical Curve("gas_inlet") = {8};
Physical Curve("chamber_wall") = {9, 10};
Physical Curve("bed_wall") = {11};
Physical Curve("bed_bottom") = {12};
Physical Curve("bed_surface") = {13};  // Interface: gas ↔ solid

// ============================================================================
// Meshing
// ============================================================================

// Refine near electrode tip and arc region
Field[1] = Distance;
Field[1].CurvesList = {6, 2};  // electrode tip + arc gap axis
Field[1].Sampling = 100;

Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = lc_fine;
Field[2].SizeMax = lc_coarse;
Field[2].DistMin = 0.003;
Field[2].DistMax = 0.030;

// Refine at bed surface (reaction zone)
Field[3] = Distance;
Field[3].CurvesList = {13};
Field[3].Sampling = 100;

Field[4] = Threshold;
Field[4].InField = 3;
Field[4].SizeMin = lc_bed;
Field[4].SizeMax = lc_coarse;
Field[4].DistMin = 0.002;
Field[4].DistMax = 0.015;

Field[5] = Min;
Field[5].FieldsList = {2, 4};
Background Field = 5;

Mesh.Algorithm = 6;  // Frontal-Delaunay
Mesh 2;

// For 3D: revolve around axis for full 3D or use RZ in MOOSE
// Recombine Surface {1, 2};  // Uncomment for quad mesh
