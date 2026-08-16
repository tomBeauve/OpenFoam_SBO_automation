Include "mainAirfoil.geo";
Include "flap1.geo";
Include "flap2.geo";

// ============================================================================
// 1. PARAMETERS & MATHEMATICAL BOUNDS
// ============================================================================

// --- Master Scaling Parameter (Modify for Grid Independence) ---
global_scale = 1.0;

// --- Element Sizing (Scaled) ---
lc_farfield    = 500/1000  * global_scale; // Background domain resolution
lc_wake_outer  = 200/1000   * global_scale; // Outer transition wake (Region 2b)
lc_wake_inner  = 70/1000  * global_scale; // Dense core for vortex shedding (Region 2)
lc_near_ground = 15/1000  * global_scale; // Venturi flow beneath cascade (Region 3)
lc_airfoil     = 3/1000 * global_scale; // Airfoil conformal threshold (Region 4)

// --- Domain & Refinement Bounds (Unscaled Geometrics) ---
domainScale = 2;
inlet_length  = 10 * domainScale;
outlet_length = 20 * domainScale;

// Inner wake box (tightly bounds the highly turbulent separated flow)
wake_inner_xmin = -1;
wake_inner_xmax = outlet_length;
wake_inner_ymin = -0.2;
wake_inner_ymax =  2.0;

// Outer wake box (expanded to give the transition room to breathe)
wake_outer_xmin = -2.0;
wake_outer_xmax = outlet_length;
wake_outer_ymin = -0.5; 
wake_outer_ymax =  3.0; 

// Near-ground box (captures acceleration between elements and ground)
near_ground_xmin = -0.4; 
near_ground_xmax = 1.2;  
near_ground_ymin = 0.0;  
near_ground_ymax = 0.8;  

// Conformal distance thresholds for airfoil proximity
dist_inner = 0.08; // Distance within which lc_airfoil is strictly enforced
dist_outer = 1.5;  // Distance at which conformal mesh transitions to farfield

// --- Target Expansion Ratio ---
// 1.10 = Slow, 1.20 = Normal, 1.30 = Fast
growth_ratio = 1.10; 

// Calculate the spatial gradient
gradient = growth_ratio - 1.0;

// --- Transition Gradients (Analytically Calculated Thickness) ---
// Formula: Thickness = (VOut - VIn) / gradient
trans_inner  = (lc_wake_outer - lc_wake_inner) / gradient;
trans_outer  = (lc_farfield - lc_wake_outer) / gradient;
trans_ground = (lc_farfield - lc_near_ground) / gradient;

// --- Boundary Layer (Unscaled Physics - Target specific y+) ---
bl_first_cell = 3.31e-5;
bl_growth     = 1.12;
bl_thickness  = 2.5e-3;

n_main = 200 * 1/global_scale;
n_flap1 = 160 * 1/global_scale;
n_flap2 = 120 * 1/global_scale;

// ============================================================================
// 2. DOMAIN TOPOLOGY DEFINITION
// ============================================================================

Point(1) = {-inlet_length, 0, 0, lc_farfield};      // Bottom left
Point(2) = {outlet_length, 0, 0, lc_farfield};      // Bottom right
Point(3) = {outlet_length, inlet_length, 0, lc_farfield}; // Top right
Point(4) = {0, inlet_length, 0, lc_farfield};       // Top left
Point(5) = {0, 0, 0, lc_farfield};                  // Circle center (Origin)

Line(1) = {1, 2}; // Ground
Line(2) = {2, 3}; // Outlet
Line(3) = {3, 4}; // Top
Circle(4) = {4, 5, 1}; // Inlet Arc (D-Domain topology)

// Define loops for surfaces
Curve Loop(1) = {1, 2, 3, 4}; // Outer boundary
Curve Loop(1000) = {1000};    // Main Element (from included .geo)
Curve Loop(2000) = {2000};    // Flap 1 (from included .geo)
Curve Loop(3000) = {3000};    // Flap 2 (from included .geo)

// Define the fluid domain (Surface 1 = outer boundary, minus the holes)
Plane Surface(1) = {1, 1000, 2000, 3000};

// Enforce minimum chordwise resolution to prevent faceting
Transfinite Curve {1000} = n_main Using Progression 1;
Transfinite Curve {2000} = n_flap1 Using Progression 1;
Transfinite Curve {3000} = n_flap2 Using Progression 1;

// ============================================================================
// 3. MESH DENSITY FIELDS
// ============================================================================

// Disable default point-based meshing to force the use of scalar fields
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;

// --- Field 1: Inner Wake Refinement Box ---
Field[1] = Box;
Field[1].VIn  = lc_wake_inner;
Field[1].VOut = lc_farfield;   // Changed from lc_farfield to smoothly hit the outer wake size
Field[1].Thickness = trans_inner; // Applies the smooth growth gradient
Field[1].XMin = wake_inner_xmin; Field[1].XMax = wake_inner_xmax;
Field[1].YMin = wake_inner_ymin; Field[1].YMax = wake_inner_ymax;

// --- Field 2: Outer Wake Transition Box ---
Field[2] = Box;
Field[2].VIn  = lc_wake_outer;
Field[2].VOut = lc_farfield;     // Transitions to the global background size
Field[2].Thickness = trans_outer; // Applies the smooth growth gradient
Field[2].XMin = wake_outer_xmin; Field[2].XMax = wake_outer_xmax;
Field[2].YMin = wake_outer_ymin; Field[2].YMax = wake_outer_ymax;

// --- Field 3: Near-Ground Box ---
Field[3] = Box;
Field[3].VIn  = lc_near_ground;
Field[3].VOut = lc_farfield;
Field[3].Thickness = trans_ground; // Prevents sudden jumps above the airfoil cascade
Field[3].XMin = near_ground_xmin; Field[3].XMax = near_ground_xmax;
Field[3].YMin = near_ground_ymin; Field[3].YMax = near_ground_ymax;

// --- Field 4: Distance to Airfoils ---
Field[4] = Distance;
Field[4].CurvesList = {1000, 2000, 3000};
Field[4].NumPointsPerCurve = 400; // Sample density for distance calculation

// --- Field 5: Conformal Distance Threshold ---
Field[5] = Threshold;
Field[5].InField = 4;
Field[5].SizeMin = lc_airfoil;
Field[5].SizeMax = lc_farfield;
Field[5].DistMin = dist_inner;
Field[5].DistMax = dist_outer;

// --- Field 6: Master Boolean Combiner (Evaluates Min value of all fields) ---
Field[6] = Min;
Field[6].FieldsList = {1, 2, 3, 5}; 
Background Field = 6;


// --- Field 7: Boundary Layer O-Grid ---
Field[7] = BoundaryLayer;
Field[7].CurvesList = {1000, 2000, 3000};
Field[7].Size = bl_first_cell;
Field[7].Ratio = bl_growth;
Field[7].Thickness = bl_thickness;
Field[7].Quads = 1;              // Force quadrilateral cells for accuracy
Field[7].IntersectMetrics = 0;   // Prevents self-intersection errors in tight gaps
BoundaryLayer Field = 7;


// ============================================================================
// 4. ALGORITHMS & RECOMBINATION
// ============================================================================

// Force quadrilateral generation on the internal domain
Recombine Surface {1};
Mesh.Algorithm = 8;        // Frontal-Delaunay for Quads (Optimal for CFD)
Mesh.RecombineAll = 1;     // Apply recombination across all surfaces
// Global mesh smoothing steps to enforce smooth volume ratios
Mesh.Smoothing = 50;
Mesh.MshFileVersion = 2.2;
General.NumThreads = 6;


// ============================================================================
// 5. PHYSICAL GROUPS (OpenFOAM Boundary Mapping)
// ============================================================================

Extrude {0, 0, 1.0} {
  Surface{1};
  Layers{1};
  Recombine;
}

Physical Surface("inlet", 3038) = {3024};
Physical Surface("top", 3039) = {3020};
Physical Surface("outlet", 3040) = {3016};
Physical Surface("ground", 3041) = {3012};
Physical Surface("frontAndBack", 3042) = {3037, 1};
Physical Surface("wing0", 3043) = {3028};
Physical Surface("wing1", 3044) = {3032};
Physical Surface("wing2", 3045) = {3036};
Physical Volume("fluidDomain", 3046) = {1};
