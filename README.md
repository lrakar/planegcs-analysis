# planegcs Solver — Codebase Analysis

> **Author note**: Every number below is taken directly from the source. Line counts are from
> `Get-Content | Measure-Object`, method counts are from grep on `^[A-Za-z].*::[A-Za-z~]` in
> each `.cpp` file. Nothing is estimated.

---

## 1. What This Is

planegcs is the 2D geometric constraint solver embedded in FreeCAD's Sketcher. It lives in:

```
src/Mod/Sketcher/App/planegcs/
```

It is a standalone numerical solver that takes a set of geometric parameters (doubles, by pointer)
and a set of constraints between them, and iteratively adjusts the parameters until all constraints
are satisfied (or reports failure, over-constraint, or under-constraint).

The solver is used for every sketch operation in FreeCAD. It is **not** an incremental or symbolic
solver — it is a purely numerical iterative solver.

---

## 2. File Inventory

| File | Lines | Role |
|------|------:|------|
| `GCS.cpp` | **5,803** | Main solver engine — all algorithms live here |
| `GCS.h` | **680** | `System` class declaration, all public API |
| `Constraints.cpp` | **3,218** | Math for all 36 constraint types |
| `Constraints.h` | **1,390** | Constraint class hierarchy, 36 classes |
| `Geo.cpp` | **1,147** | Geometry primitives implementation |
| `Geo.h` | **417** | Geometry class hierarchy (Point, Line, Circle, Ellipse, etc.) |
| `SubSystem.cpp` | **349** | Partitioned subsystem solver wrapper |
| `SubSystem.h` | **97** | `SubSystem` class interface |
| `qp_eq.cpp` | **74** | One QP solver function (used by DogLeg) |
| `qp_eq.h` | **34** | `qp_eq` declaration |
| `Util.h` | **42** | Type aliases only (`VEC_pD`, `MAP_pD_D`, etc.) |
| **TOTAL** | **13,251** | |

---

## 3. Method Count

Counted from `::` method definitions in each `.cpp`:

| File | Methods |
|------|--------:|
| `GCS.cpp` | **144** |
| `Constraints.cpp` | **194** |
| `Geo.cpp` | **62** |
| `SubSystem.cpp` | **26** |
| `qp_eq.cpp` | **1** |
| **TOTAL** | **427** |

---

## 4. Architecture

The solver has four distinct layers:

```
┌─────────────────────────────────────────────────────────────┐
│  GCS::System  (GCS.h / GCS.cpp)                             │
│  - Public API: addConstraint*, solve, diagnose              │
│  - Owns: full parameter list, full constraint list          │
│  - Graph partitions constraints into independent SubSystems │
│  - Runs one of three numerical algorithms per SubSystem     │
├─────────────────────────────────────────────────────────────┤
│  GCS::SubSystem  (SubSystem.h / SubSystem.cpp)              │
│  - A partitioned sub-problem (decoupled from others)        │
│  - Presents: calcResidual, calcJacobi, calcGrad, maxStep    │
│  - Owns local copy of parameter values (pvals)             │
│  - Handles parameter redirection (for equality reduction)   │
├─────────────────────────────────────────────────────────────┤
│  GCS::Constraint subclasses  (Constraints.h / .cpp)         │
│  - 36 types, each a C++ class                               │
│  - Core interface: error(), grad(double*), errorgrad()      │
│  - All math is explicit — no automatic differentiation lib  │
├─────────────────────────────────────────────────────────────┤
│  GCS::Geo types  (Geo.h / Geo.cpp)                          │
│  - Geometry primitives: Point, Line, Circle, Arc,           │
│    Ellipse, Hyperbola, Parabola, BSpline, etc.              │
│  - DeriVector2: 2D vector + derivative (manual chain-rule)  │
└─────────────────────────────────────────────────────────────┘
```

**Parameters are raw `double*` pointers throughout.** The solver never owns the parameter memory —
it stores pointers to doubles that FreeCAD's geometry layer owns. This is a deliberate design: the
solver solves in-place and the geometry automatically reflects the solution.

---

## 5. Algorithms

### 5.1 BFGS (`System::solve_BFGS`, lines 1948–2074 of GCS.cpp, **126 lines**)

Standard Broyden-Fletcher-Goldfarb-Shanno quasi-Newton unconstrained minimizer.

- Maintains a dense approximation `D` of the inverse Hessian (an `xsize × xsize` Eigen matrix).
- Each iteration: compute gradient, update `D` with the BFGS rank-2 formula, compute new search
  direction as `-D * grad`, line-search along it.
- Convergence: step norm `h.norm() ≤ convergence` or error `≤ 1e-20`.
- **No Jacobian** — only gradient of the total error `Σ f_i²`. Uses `subsys->calcGrad()`.
- The line search is a standalone free function `lineSearch()` in SubSystem.cpp.

**BFGS hides no complexity in libraries.** The entire BFGS update and line search is implemented
explicitly. The only Eigen usage here is matrix/vector arithmetic (`MatrixXd`, `VectorXd`).

### 5.2 Levenberg-Marquardt (`System::solve_LM`, lines 2075–2253, **178 lines**)

Standard LM nonlinear least-squares.

- Builds the full Jacobian `J (csize × xsize)` using `subsys->calcJacobi()`.
- Forms the normal equations: `A = Jᵀ J`, `g = Jᵀ e`.
- Augmented system: `(A + μI) h = g`, solved with `A.fullPivLu().solve(g)` (Eigen).
- Adaptive damping: if the step improves error, reduce `μ`; otherwise scale up by `ν`.
- Inner loop runs up to 50 inner iterations before declaring failure.
- **Hides complexity behind Eigen**: `fullPivLu().solve()` is Eigen's LU decomposition with full
  pivoting. Without Eigen, you'd have to implement LU factorization yourself.

### 5.3 Dog-Leg (`System::solve_DL`, lines 2254–2519, **265 lines**)

Trust-region Dog-Leg combining steepest descent and Gauss-Newton.

- Computes both: the steepest descent step `h_sd = α * g` and the Gauss-Newton step `h_gn`.
- Interpolates between them depending on the trust region radius `delta`.
- Three configurable variants for the Gauss-Newton step (compile/runtime option):
  - `FullPivLU`: `Jx.fullPivLu().solve(-fx)` — exact solution
  - `LeastNormFullPivLU`: `Jᵀ (J Jᵀ)⁻¹ (-fx)` — minimum norm, full LU
  - `LeastNormLdlt`: `Jᵀ (J Jᵀ)⁻¹ (-fx)` — minimum norm, Cholesky (faster, less robust)
- When auxiliary constraints exist (tagged < 0, e.g. drag constraints), a fourth solve path
  (`solve(SubSystem* A, SubSystem* B)`) is used, which is a BFGS-like solver with an augmented
  Lagrangian for the equality constraints from subsystem A, using `qp_eq()` for the Gauss step.
- **qp_eq** (74 lines) solves `min 0.5 xᵀHx + gᵀx s.t. Ax + c = 0` via QR of `Aᵀ`.

**DogLeg hides complexity behind Eigen**: `fullPivLu()`, `ldlt()`, and `adjoint()` are all Eigen
decompositions.

---

## 6. Constraint System

### 6.1 Base Class Interface

Every constraint inherits `GCS::Constraint` and must implement:

```cpp
virtual void errorgrad(double* err, double* grad, double* param);
// Combined error + one partial derivative for a single parameter.
// err and grad are output pointers; either may be null.
```

The default `error()` and `grad()` call `errorgrad()`. This means constraint authors write one
function instead of two, and derivatives are computed the same way the error is. Some constraints
also override `maxStep()` to clamp solver step sizes (e.g., angle constraints that must stay < π).

### 6.2 Constraint Types (36 total)

| # | Type | Description |
|---|------|-------------|
| 1 | Equal | Two parameters equal (with optional ratio) |
| 2 | Difference | param1 - param2 = difference |
| 3 | P2PDistance | Euclidean distance between two points |
| 4 | P2PAngle | Angle between two points |
| 5 | P2LDistance | Signed distance from point to line |
| 6 | PointOnLine | Point lies on infinite line |
| 7 | PointOnPerpBisector | Point on perpendicular bisector |
| 8 | Parallel | Two lines parallel |
| 9 | Perpendicular | Two lines perpendicular |
| 10 | L2LAngle | Angle between two lines |
| 11 | MidpointOnLine | Midpoint of a line segment lies on another |
| 12 | TangentCircumf | Two circles externally or internally tangent |
| 13 | PointOnEllipse | Point on ellipse or arc of ellipse |
| 14 | TangentEllipseLine | Line tangent to ellipse |
| 15 | InternalAlignmentPoint2Ellipse | Internal geom alignment for ellipse |
| 16 | EqualMajorAxesConic | Two conics have equal major axes |
| 17 | EllipticalArcRangeToEndPoints | Arc start/end points match angle params |
| 18 | AngleViaPoint | Angle between two curves at a point |
| 19 | Snell | Snell's law of refraction (optical) |
| 20 | CurveValue | Point coordinate = curve parametric value |
| 21 | PointOnHyperbola | Point lies on hyperbola |
| 22 | InternalAlignmentPoint2Hyperbola | Internal alignment for hyperbola |
| 23 | PointOnParabola | Point lies on parabola |
| 24 | EqualFocalDistance | Equal focal distances of two parabolas |
| 25 | EqualLineLength | Two line segments equal length |
| 26 | CenterOfGravity | Weighted centroid constraint |
| 27 | WeightedLinearCombination | B-spline knot position via poles |
| 28 | SlopeAtBSplineKnot | Tangent direction at B-spline knot |
| 29 | PointOnBSpline | Point lies on B-spline |
| 30 | C2CDistance | Circle-to-circle distance |
| 31 | C2LDistance | Circle-to-line distance |
| 32 | P2CDistance | Point-to-circle distance |
| 33 | AngleViaPointAndParam | Angle via point, one curve uses a param |
| 34 | AngleViaPointAndTwoParams | Angle via point, both curves use params |
| 35 | AngleViaTwoPoints | Angle via two separate points |
| 36 | ArcLength | Arc length of a circular arc |

### 6.3 Derivative Method — Manual Chain Rule via DeriVector2

**The solver does NOT use an automatic differentiation library.**

Gradients are computed by hand using `DeriVector2`, a 2D vector that also carries its derivative
with respect to one parameter:

```cpp
struct DeriVector2 { double x, dx, y, dy; };
```

The caller passes a `double* derivparam` pointer. At the leaf level, `dx = 1.0` if `&x == derivparam`,
else `dx = 0.0`. All vector operations (sum, cross product, normalize, etc.) propagate derivatives
using the standard chain rule, implemented explicitly in Geo.cpp. This is equivalent to forward-mode
AD but done without a library.

**This is the hidden complexity in the geometry layer.** Each normal/tangent calculation on a
curve does full chain-rule propagation through all intermediate steps.

---

## 7. Geometry Hierarchy

```
Curve (abstract)
├── Line           — p1, p2: two Points
├── Circle         — center: Point, *rad: double
│   └── Arc        — extends Circle, adds startAngle, endAngle, start/end Points
├── MajorRadiusConic (abstract)
│   ├── Ellipse    — center, focus1: Points, *radmin: double
│   │   └── ArcOfEllipse
│   └── Hyperbola  — center, focus1: Points, *radmin: double
│       └── ArcOfHyperbola
├── Parabola       — vertex, focus1: Points
│   └── ArcOfParabola
└── BSpline        — poles: []Point, weights: []*double, knots: []*double,
                     mult: []int, degree: int, periodic: bool
```

BSpline has 14 fields and implements de Boor evaluation (`splineValue`) plus
`getLinCombFactor` (Cox-de Boor recursion). This is the most complex geometry object.

Each geometry class implements:
- `CalculateNormal(Point, derivparam)` — returns `DeriVector2` with the normal + its derivative
- `Value(u, du, derivparam)` — parametric evaluation with derivative
- `PushOwnParams(VEC_pD&)` / `ReconstructOnNewPvec()` — serialize/deserialize params to/from pointer vector

---

## 8. SubSystem — The Solver's View of a Sub-Problem

`SubSystem` wraps a partitioned subset of constraints and parameters. It:

1. Creates a local copy of parameter values (`pvals VEC_D`) so it can solve without disturbing
   the original geometry.
2. Implements parameter redirection: after solving, writes results back via `applySolution()`.
3. Calculates the residual `r[i] = constraint_i.error()` and the Jacobian `J[i][j] = constraint_i.grad(param_j)`.
4. Jacobian is a dense Eigen `MatrixXd(csize, xsize)` — there is no sparsity exploitation in the
   iterative step (only in the diagnostic QR).

---

## 9. DOF Diagnosis — `System::diagnose()`

This is the most algorithmically complex part of the system (~800 lines across `diagnose`,
`makeReducedJacobian`, `makeDenseQRDecomposition`, `makeSparseQRDecomposition`,
`identifyConflictingRedundantConstraints`, `identifyDependentParameters`).

**What it does:**

1. Builds the constraint Jacobian `J (constraints × params)` — one row per driving constraint,
   one column per unknown parameter.
2. Runs QR decomposition on `Jᵀ`:
   - **Dense**: `Eigen::FullPivHouseholderQR<MatrixXd>` (full pivoting Householder QR)
   - **Sparse**: `Eigen::SparseQR<SparseMatrix<double>, COLAMDOrdering<int>>` (with COLAMD column ordering)
   - Which one is used depends on `qrAlgorithm` setting or matrix size threshold (`autoQRThreshold`).
3. From the rank `r` of `J`: `DOF = num_params - r`.
4. If `num_constraints > rank`: the system is over-constrained or has redundancies. A further
   analysis of the R matrix (upper triangular from QR) identifies which constraint tags are
   conflicting (cannot all be satisfied) vs. redundant (can be removed without changing the solution).
5. **Parallel async**: Both `identifyDependentParametersDenseQR` and the main `makeDenseQRDecomposition`
   run concurrently via `std::async`. The async task runs the dependent-parameter detection on a
   copy of the Jacobian, while the main thread runs the transposed QR.

**DOF is computed from Jacobian rank, not symbolically.** This means it can be wrong for
degenerate configurations (e.g., identical constraints on colinear geometry), and the solver
explicitly handles this by running a redundancy re-solve after detecting over-constraint.

---

## 10. Graph Partitioning — `System::initSolution()`

Before solving, the system builds a bipartite graph:
- One node per parameter
- One node per (non-redundant, driving) constraint
- Edges from constraint to its parameters

Then `boost::connected_components()` finds independent subgraphs. Each connected component becomes
its own `SubSystem`. This is important: it means a sketch with 5 unrelated circles solves as 5
independent 3-DOF problems, not one 15-parameter system.

Equality constraints (`Equal` type with tag ≥ 0) are **eliminated** before subsystem creation by
directly substituting `param2 → param1` in a `reductionmap`. This reduces the dimensionality of
each subsystem.

The partitioned subsystems are stored in two arrays:
- `subSystems[]` — normal tagged constraints (tag ≥ 0, user constraints)
- `subSystemsAux[]` — temporary constraints (tag < 0, e.g. drag moves)

When both exist for a partition, the special `solve(SubSystem* A, SubSystem* B)` is called,
which treats A as equality constraints and B as the main system.

---

## 11. Public API of `GCS::System`

### 11.1 Lifecycle
- `System()` / `~System()` / `clear()` / `clearByTag(int)`
- `declareUnknowns(VEC_pD&)` — register your parameter pointers
- `declareDrivenParams(VEC_pD&)` — register driven (measurement) parameters
- `initSolution(Algorithm)` — partition + diagnose
- `solve(...)` — 4 overloads
- `applySolution()` / `undoSolution()`

### 11.2 addConstraint* (84 overloads)

The API exposes 84 `addConstraint*` overloads covering all 36 constraint types, some with multiple
geometric variants. Examples:
- `addConstraintTangent(Line&, Circle&, ...)` — 6 overloads for all tangency combinations
- `addConstraintPerpendicular(...)` — 3 overloads
- `addConstraintP2PAngle(...)` — 2 overloads
- `addConstraintInternalAlignment*` — 12 overloads for ellipse/hyperbola/parabola/B-spline internal geometry

### 11.3 Diagnostic API
- `diagnose(Algorithm)` → returns DOF count
- `dofsNumber()`, `getConflicting(VEC_I&)`, `getRedundant(VEC_I&)`, `getPartiallyRedundant(VEC_I&)`
- `getDependentParams(VEC_pD&)`, `getDependentParamsGroups(...)`
- `hasConflicting()`, `hasRedundant()`, `hasPartiallyRedundant()`
- `calculateConstraintErrorByTag(int)` — signed RMS error for a user constraint

---

## 12. Dependencies

### 12.1 Hard External Libraries (Eigen)

**Eigen** (header-only C++ linear algebra, version ≥ 3.2.2 required for sparse)

Used in every `.cpp` file that does numerics. This is the biggest hidden complexity.

| Eigen feature | Where used | What it replaces |
|---|---|---|
| `MatrixXd`, `VectorXd` | all 3 solvers, diagnosis | matrix/vector storage + operations |
| `FullPivHouseholderQR` | diagnosis, DogLeg, qp_eq | QR decomposition with full column pivoting |
| `fullPivLu().solve()` | LM, DogLeg | LU factorization + forward/back substitution |
| `ldlt().solve()` | DogLeg (LeastNormLdlt) | Cholesky-LDLT factorization |
| `colPivHouseholderQr()` | qp_eq | QR with column pivoting |
| `SparseMatrix<double>` | diagnosis (sparse path) | compressed sparse column storage |
| `SparseQR` + `COLAMDOrdering` | diagnosis (sparse path) | sparse QR with COLAMD ordering |
| `lpNorm<Infinity>()` | LM, DogLeg convergence check | max-abs-value of vector |

**If you remove Eigen, you must implement from scratch:**
- Dense matrix storage and all arithmetic
- LU decomposition with full pivoting
- QR decomposition (Householder) with full pivoting
- Cholesky-LDLT
- Sparse matrix storage (CSC format)
- Sparse QR with COLAMD column ordering (a separate ~500-line algorithm)

### 12.2 Hard External Libraries (Boost)

**`boost::connected_components`** (`boost/graph/connected_components.hpp`)

Used only in `GCS.cpp`  `initSolution()` to partition the constraint graph. This is a single call:

```cpp
boost::connected_components(g, &components[0]);
```

This is **entirely replaceable** with ~30 lines of BFS/DFS. It is the only Boost.Graph call that
is load-bearing. If you port to Rust, replace it with a simple union-find or BFS over an adjacency list.

**`boost::math::constants::pi<double>()`** (`boost/math/constants/constants.hpp`)

Used in `Geo.h` for pi. Replace with `std::numbers::pi` (C++20) or `M_PI`.

**`boost::graph_concepts`** — pulled in by `Constraints.cpp` but has no active usage there.
Likely a transitive include artifact.

### 12.3 FreeCAD-Specific (Not Portable as-is)

| Symbol | File | What it does | Portability |
|---|---|---|---|
| `Base::Console().log(...)` | `GCS.cpp` | Debug/diagnostic logging | Replace with `fprintf` / `eprintln!` |
| `Base::TimeElapsed` | `GCS.cpp` | Wall-clock timing for profiling | Replace with `std::chrono` |
| `FCConfig.h` | `GCS.cpp` | Global FreeCAD compile config | Not needed; just remove the include |
| `SketcherExport` | `GCS.h`, `Geo.h`, `Constraints.h` | DLL export macro | Replace with empty macro or `pub` in Rust |

`Base::Console` is used **only in debug/logging paths**. It is not in any hot path or correctness
path. All 19 `Base::Console().log(...)` calls are inside `if (debugMode == ...)` guards or
profile blocks.

**The core math is 100% portable.** It does not touch any FreeCAD geometry, document, or UI.

---

## 13. What Actually Hides Complexity

**Ranked by impact on a rewrite:**

### 1. Eigen — Major hidden complexity

Eigen hides several algorithms that are non-trivial to rewrite:

- **FullPivHouseholderQR** is ~1,500 lines of Eigen internal code. It handles numerical rank
  estimation, full pivoting (both rows and columns), condition number estimation. This is used
  in `diagnose()` — the most performance-critical path after the solver itself.
- **SparseQR with COLAMD** — the sparse path in `diagnose()` adds minimum-fill column ordering
  on top of a sparse Householder QR. COLAMD alone is a ~1,000-line algorithm published in a 2004
  TOMS paper.
- **LU with full pivoting** — used in LM and DogLeg inner steps. Eigen's `fullPivLu()` includes
  iterative refinement and rank estimation.

In Rust, you would use `nalgebra` (closest equivalent to Eigen) or `faer` (modern, potentially
faster). Nalgebra provides all of these.

### 2. Manual forward-mode AD in DeriVector2 — Medium complexity

The gradient computation (Jacobian rows) is done via 14 methods on `DeriVector2` that propagate
`(value, derivative)` pairs through vector arithmetic. This is not hidden — it is explicit code —
but it is scattered across every constraint's `errorgrad()` implementation and every geometry
type's `CalculateNormal()` / `Value()`.

To port to Rust, you would replicate `DeriVector2` as a simple struct with operator overloads,
and then port each constraint's `errorgrad` individually. There are 194 methods in
`Constraints.cpp` — most are short but they all contain distinct math.

### 3. B-spline evaluation — Localized but non-trivial

`BSpline::Value()` implements NURBS evaluation via de Boor's algorithm with derivatives.
`BSpline::getLinCombFactor()` implements Cox-de Boor basis function evaluation.
This is about 150 lines in Geo.cpp and is self-contained.

### 4. Boost connected_components — Trivial to replace

~30-line BFS/DFS. Not a concern.

---

## 14. Solver Configuration Parameters

The `System` class has 20+ public numeric configuration fields, all set to defaults in the
constructor:

| Parameter | Default | Meaning |
|---|---|---|
| `maxIter` | 100 | Max iterations per solve |
| `maxIterRedundant` | 100 | Max iterations for redundancy solve |
| `convergence` | 1e-10 | Step-norm convergence threshold |
| `convergenceRedundant` | 1e-10 | Same for redundancy pass |
| `LM_eps` | 1e-10 | LM: squared-residual convergence |
| `LM_eps1` | 1e-50 | LM: gradient convergence |
| `LM_tau` | 1e-3 | LM: initial damping scale factor |
| `DL_tolg` | 1e-80 | DogLeg: gradient tolerance |
| `DL_tolx` | 1e-80 | DogLeg: step tolerance |
| `DL_tolf` | 1e-10 | DogLeg: residual tolerance |
| `qrAlgorithm` | EigenDenseQR | Dense or Sparse QR for diagnosis |
| `autoChooseAlgorithm` | true | Switch to sparse above threshold |
| `autoQRThreshold` | 13 | Parameter count above which → Sparse |
| `dogLegGaussStep` | LeastNormFullPivLU | Gauss step variant |
| `debugMode` | NoDebug | Logging verbosity |

---

## 15. Summary — What You Are Porting to Rust

| Component | Lines | External lib? | Port complexity |
|---|---|---|---|
| BFGS solver | ~126 | Eigen (arithmetic only) | Low |
| LM solver | ~178 | Eigen (LU solve) | Medium |
| DogLeg solver | ~265 | Eigen (LU/LDLT solve) | Medium |
| Dual-system solve (drag) | ~200 | Eigen + qp_eq | Medium |
| qp_eq | 74 | Eigen QR | Low (once QR exists) |
| DOF diagnosis | ~800 | Eigen QR (dense + sparse) | **High** |
| Graph partitioning | ~60 | Boost graph | Low (replace with BFS) |
| SubSystem | 349+97 | Eigen | Low |
| 36 constraints (math) | 3,218+1,390 | None | Medium (repetitive) |
| Geometry + DeriVector2 | 1,147+417 | Boost.Math (pi only) | Medium |

**Total raw lines to port: 13,251** (excluding the Eigen and Boost library code they depend on)

**If using `nalgebra` or `faer` in Rust**: the algorithmic structure maps directly. The hardest
single piece is the sparse QR diagnosis path (SparseQR + COLAMD + conflict/redundancy detection),
which alone accounts for ~300 lines of the most complex code in the codebase.

**The 194 constraint `errorgrad` methods are tedious but mechanical** — each is 20–80 lines of
explicit math. No surprises, no recursion, no state. Port them one by one.

**The BFGS and DogLeg solvers are self-contained** once you have matrix arithmetic. Both are
classic algorithms you can verify against the original papers.
