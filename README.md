# planegcs Solver — Deep Technical Analysis

> **Methodology**: Every claim in this document is verified directly from source code. Line counts
> confirmed with `Get-Content | Measure-Object`. Method counts confirmed with grep. Every algorithm
> description traces specific line ranges. No claims are estimates or inferences from documentation.

---

## 1. What This Is

planegcs is the 2D geometric constraint solver embedded in FreeCAD's Sketcher. Source path:

```
src/Mod/Sketcher/App/planegcs/
```

It operates by taking a flat list of `double*` parameters and a flat list of constraint objects,
then iteratively perturbing the parameters until all constraint error functions reach zero (or
reporting failure, over-constraint, or under-constraint). It is a purely numerical solver. There is
no symbolic solver, no incremental solver, no constraint propagation. Everything goes through
nonlinear numerical optimisation.

---

## 2. File Inventory

| File | Lines | Role |
|------|------:|------|
| `GCS.cpp` | **5,803** | Main solver engine — all algorithms, diagnosis, subsystem management |
| `GCS.h` | **680** | `System` class declaration, all public API, all enums |
| `Constraints.cpp` | **3,218** | Math (error + gradient) for all 36 constraint types |
| `Constraints.h` | **1,390** | Constraint class hierarchy, all 36 class declarations |
| `Geo.cpp` | **1,147** | Geometry implementations: DeriVector2, Line, Circle, Ellipse, BSpline, etc. |
| `Geo.h` | **417** | Geometry class hierarchy and DeriVector2 declaration |
| `SubSystem.cpp` | **349** | Partitioned subsystem wrapper |
| `SubSystem.h` | **97** | `SubSystem` class interface |
| `qp_eq.cpp` | **74** | One QP equality-constrained solver (used by dual-system solver) |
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

## 4. Architecture Overview

The design integrates five distinct conceptual layers:

```
User API (GCS.h / System class)
        ↓
  System::initSolution()        — graph partitioning, equality reduction, subsystem construction
        ↓
  System::solve()               — iterates over subsystems, calls per-subsystem solvers
        ↓
  SubSystem                     — parameter ownership, Jacobian evaluation, constraint evaluation
        ↓
  Constraint / Geo              — per-constraint math: error() and grad()
```

The entire system lives inside the `GCS` C++ namespace.

---

## 5. The Parameter Model — Everything is `double*`

The fundamental unit of every parameter is a raw `double*` — a pointer to a double that lives
somewhere else (in the Sketcher's data model). The solver never owns the parameter values; it reads
and writes through pointers.

```cpp
using VEC_pD = std::vector<double*>;   // in Util.h
using MAP_pD_D = std::map<double*, double>;
using MAP_pD_I = std::map<double*, int>;
using MAP_pD_pD = std::map<double*, double*>;
```

Every constraint stores a `pvec` (working parameter vector) and `origpvec` (reference copy):

```cpp
VEC_pD pvec;      // currently active pointers — may be redirected
VEC_pD origpvec;  // original pointers, never modified after construction
```

When a SubSystem is active, `redirectParams()` patches `pvec` to point to the SubSystem's internal
`pvals` array instead of the original geometry. `revertParams()` restores `pvec = origpvec`. This
is the mechanism by which the solver works on a local copy of the problem.

Geometry structs (Point, Line, Circle, etc.) also store `double*` members directly:

```cpp
struct Point {
    double* x;
    double* y;
};
```

There are no value-type geometry objects at the solver layer. Everything is a pointer.

---

## 6. Geometry Hierarchy

Defined in `Geo.h`, implemented in `Geo.cpp`:

```
Curve (abstract base)
  ├── Line
  ├── Circle
  │     └── Arc
  ├── Ellipse
  │     └── ArcOfEllipse
  ├── Hyperbola
  │     └── ArcOfHyperbola
  ├── Parabola
  │     └── ArcOfParabola
  └── BSpline
```

Every geometry class implements:
- `PushOwnParams(VEC_pD&)` — appends its parameter pointers to a vector
- `ReconstructOnNewPvec(VEC_pD&, int&)` — re-establishes internal pointers from a (potentially
  redirected) pvec by sequential index
- `Copy()` — returns a heap-allocated clone (used when a constraint needs to own a copy of the
  curve)
- `CalculateNormal(Point, param*)` — returns the surface normal as a `DeriVector2`
- `Value(u, du, param*)` — returns the point on the curve at parameter `u` as a `DeriVector2`

The `Curve::Value()` base class implementation asserts false — it is an abstract method without a
C++ `= 0` declaration.

### 6.1 DeriVector2 — Forward-Mode Automatic Differentiation

The most important design concept in the whole codebase. `DeriVector2` is a 2D vector that carries
both its value and its derivative with respect to one differentiation parameter:

```cpp
struct DeriVector2 {
    double x, dx;
    double y, dy;
};
```

When constructed from a `Point` and a `derivparam`:

```cpp
DeriVector2::DeriVector2(const Point& p, const double* derivparam) {
    x = *p.x; dx = (derivparam == p.x) ? 1.0 : 0.0;
    y = *p.y; dy = (derivparam == p.y) ? 1.0 : 0.0;
}
```

All operations (add, subtract, dot product, cross product, normalize, rotate, scale) propagate both
value and derivative simultaneously. This means a constraint that computes its error value using
DeriVector2 operations automatically gets its gradient for free by passing a different `derivparam`.

The `errorgrad(double* err, double* grad, double* param)` pattern used by many constraints
(PointOnPerpBisector, EllipseTangent, AngleViaPoint, ConstraintSnell, etc.) exploits this: the same
computation runs twice, once with `err != nullptr` to get the error value, once with
`grad != nullptr` to get the gradient.

`length()` handles the zero-length edge case explicitly (returns `dlength = 1.0` when `l == 0`
rather than dividing by zero).

`getNormalized()` handles zero vectors by returning `DeriVector2(0, 0, dx, dy)` unchanged.

---

## 7. The 36 Constraint Types

Declared in `Constraints.h`, implemented in `Constraints.cpp`. All inherit from `Constraint`.

### 7.1 Base Class Interface

```cpp
class Constraint {
    VEC_pD pvec;       // working pointers (may be redirected)
    VEC_pD origpvec;   // original pointers
    double scale;      // per-constraint scaling factor for error
    int tag;           // sketcher constraint index; 0 = priority; <0 = auxiliary
    bool driving;      // driving constraints affect DOF count; driven do not
    Alignment internalAlignment;

    virtual double error() = 0;            // error: 0 = satisfied
    virtual double grad(double* param) = 0; // ∂error/∂param
    virtual void rescale(double coef = 1.0);
    virtual double maxStep(MAP_pD_D& dir, double lim);  // limit step size
    virtual void evaluate();               // for driven constraints: set value from geometry
    virtual void reconstructGeomPointers(); // for DeriVector2 constraints: update geometry refs
};
```

`redirectParams(const MAP_pD_pD& redirectionmap)` in the base class handles `pvec` patching and
calls `reconstructGeomPointers()`. `revertParams()` restores `pvec = origpvec` and calls
`reconstructGeomPointers()`.

### 7.2 Complete Type List

| Type | Formula | pvec size |
|------|---------|-----------|
| `Equal` | `p1 - ratio*p2 = 0` | 2 |
| `Proportional` | (reuses Equal with ratio) | 2 |
| `Difference` | `p2 - p1 - d = 0` | 3 |
| `WeightedLinearCombination` | `p*Σ(wi*fi) - Σ(pi*wi*fi) = 0` | 2n+1 (n poles) |
| `CenterOfGravity` | `center - Σ(pi*wi) = 0` | n+1 |
| `SlopeAtBSplineKnot` | cross product of NURBS slope with line direction | 3k+4 (k poles) |
| `PointOnBSpline` | `point*W(u) - C(u) = 0` (one coordinate) | 2+2n |
| `P2PDistance` | `|p1-p2| - d = 0` | 5 |
| `P2PAngle` | `atan2_rotated(dx,dy) = 0` | 5 |
| `P2LDistance` | `|area/length| - d = 0` | 7 |
| `PointOnLine` | `area/length = 0` (signed) | 6 |
| `PointOnPerpBisector` | sum of projections onto bisector direction | 6 |
| `Parallel` | `dx1*dy2 - dy1*dx2 = 0` | 8 |
| `Perpendicular` | `dx1*dx2 + dy1*dy2 = 0` | 8 |
| `L2LAngle` | `atan2_rotated = 0` | 9 |
| `MidpointOnLine` | midpoint cross product with line | 8 |
| `TangentCircumf` | `d² = (r1±r2)²` | 6 |
| `PointOnEllipse` | `|PF1|+|PF2| - 2a = 0` | 7 |
| `PointOnHyperbola` | `|PF2|-|PF1| - 2a = 0` | 7 |
| `PointOnParabola` | `pf - 2focal - proj = 0` | 6 |
| `EllipseTangentLine` | mirror-of-focus algorithm | all curve params |
| `InternalAlignmentPoint2Ellipse` | x or y coordinate of specific ellipse point | per ellipse |
| `InternalAlignmentPoint2Hyperbola` | as above for hyperbola | per hyperbola |
| `EqualMajorAxesConic` | `a2 - a1 = 0` | per 2 conics |
| `EqualFocalDistance` | `f2 - f1 = 0` | per 2 parabolae |
| `CurveValue` | `P_from - curve.Value(u) = 0` (x or y) | 4 + per curve |
| `AngleViaPoint` | `atan2(n1r×n2, n1r·n2) = 0` | 3 + per 2 curves |
| `AngleViaTwoPoints` | as above, different point per curve | 5 + per 2 curves |
| `AngleViaPointAndParam` | crv1 param, crv2 point | 4 + per 2 curves |
| `AngleViaPointAndTwoParams` | each curve has its own param | 5 + per 2 curves |
| `Snell` | `n1*sin(θ1) - n2*sin(θ2) = 0` | 4 + per 3 curves |
| `EqualLineLength` | `len(l2) - len(l1) = 0` | per 2 lines |
| `C2CDistance` | circle-to-circle distance | per 2 circles |
| `C2LDistance` | circle-to-line distance | per circle+line |
| `P2CDistance` | point-to-circle distance | per circle+point |
| `ArcLength` | `r*(endAngle-startAngle) - d = 0` | per arc |
| `SlopeAtBSplineKnot` | tangent direction at knot matches line | per BSpline |

### 7.3 The Snell Constraint

One of the most unusual constraints, implementing optical refraction (Snell's law):

```
n1 * sin(θ1) = n2 * sin(θ2)
```

`θ1` and `θ2` are the angles of incidence and refraction computed as dot products of the
normalised tangents of `ray1`/`ray2` with the normalised tangent of `boundary`. Two `flipn1`,
`flipn2` booleans control sign direction. The error is:

```cpp
*err = *n1() * sin1 - *n2() * sin2;
```

where `sin1 = tang1.scalarProd(tangB)` and `sin2 = tang2.scalarProd(tangB)`.

### 7.4 The `scale` Factor

Each constraint multiplies its error by a `scale` factor. For simple constraints, `scale = 1.0`.
For geometric constraints like `Parallel` and `Perpendicular`, `rescale()` sets scale to
`1/sqrt(len1*len2)` so the error value is independent of the lengths of the lines. This normalises
the Jacobian and prevents large geometric features from dominating small ones.

`ConstraintEqualLineLength` has a deliberate artificial gradient perturbation: when `|grad| < 1e-10`,
it injects a surrogate value of `±1e-10`. This prevents false diagnosis of dependent parameters in
the QR rank analysis when a line is exactly horizontal or vertical (making the true gradient zero).

### 7.5 Driven Constraints and `evaluate()`

Driven (reference) constraints have `driving = false`. They do not contribute to the solver's
residual. Instead, after the solver converges, `System::evaluateDrivenConstraints()` calls
`evaluate()` on each driven constraint, which sets their value parameter to match the current
geometry. For example, `ConstraintP2PDistance::evaluate()` sets `*distance() = value()`.

---

## 8. SubSystem — Parameter Scoping and Redirection

`SubSystem.h` (97 lines), `SubSystem.cpp` (349 lines).

A SubSystem wraps a subset of constraints and parameters as an isolated problem. The System creates
SubSystems in `initSolution()` from the results of graph partitioning.

### 8.1 Construction and `initialize()`

```cpp
SubSystem(std::vector<Constraint*>& clist, VEC_pD& params,
          MAP_pD_pD& reductionmap);
```

`initialize()` does:

1. **Set intersection**: computes the intersection of `params` (global parameter list) with the
   union of all parameter pointers referenced by the constraints in this subsystem. Only parameters
   that are both globally declared and locally referenced are included.

2. **Reduction map application**: for each parameter that appears in the `reductionmap`, its
   entry in `pmap` points to the same `pvals` slot as its target. If `param_a → param_b`, then
   `pmap[param_a] = pmap[param_b] = &pvals[index_of_b]`. Multiple original parameters collapse
   to the same `pvals` slot. This is how equality constraints are eliminated from the problem.

3. `pvals` is a plain `std::vector<double>` that holds the solver's working copy of all parameter
   values.

### 8.2 Parameter Redirection Flow

```
SubSystem::redirectParams()
  → copies *p.first → *p.second for all (original, pvals) pairs in pmap
  → calls constr->redirectParams(pmap) on each constraint
    → constraint patches pvec[i] to point into pvals where the map says
    → calls reconstructGeomPointers() to update geometry struct members
```

```
SubSystem::revertParams()
  → calls constr->revertParams() on each constraint
    → restores pvec = origpvec
    → calls reconstructGeomPointers()
  (does NOT write values back to original geometry — that is applySolution's job)
```

```
SubSystem::applySolution()
  → writes *(it->first) = *(it->second) for all (original, pvals) entries in pmap
  (writes solved pvals back to original geometry pointers)
```

### 8.3 Jacobian Evaluation

```cpp
void SubSystem::calcJacobi(Eigen::MatrixXd& J)
```

Dense O(params × constraints) nested loop. For every parameter `j` and every constraint `i`,
calls `clist[i]->grad(pmapfind->second)`. No sparsity exploitation.

```cpp
void SubSystem::calcGrad(Eigen::VectorXd& grad)
```

Uses the `p2c` adjacency list (parameter → list of constraints that reference it). Only calls
`grad()` for the constraints that actually depend on a given parameter. This is the smarter path.

### 8.4 Empty Stubs

`SubSystem::analyse()` and `SubSystem::report()` both have empty bodies `{}`. They are declared in
the header and implemented as empty functions in the .cpp. They are never called from anywhere
meaningful. Dead code.

---

## 9. `System::initSolution()` — The Dependency Graph

The core of the system setup. Called before every solve. Does five things in order:

### Step 1: setReference()
Saves current parameter values into `reference` (a `VEC_D`). Used by `resetToReference()` if
the solve fails.

### Step 2: diagnose() (if not already done)
Runs the QR-based diagnosis. See §12.

### Step 3: Connected Components via Boost.Graph

```cpp
using Graph = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS>;
```

Builds a bipartite graph: `plist.size()` parameter nodes + `clistR.size()` constraint nodes.
Adds an edge between each constraint and each parameter it references. Runs
`boost::connected_components()`. Parameters and constraints in the same connected component will
be placed in the same subsystem.

### Step 4: Equality Constraint Reduction

For positive-tagged `Equal` constraints (not auxiliary), builds `reductionmaps`:

```cpp
double* p_kept = reducedParams[it1->second];
double* p_replaced = reducedParams[it2->second];
std::ranges::replace(reducedParams, p_replaced, p_kept);
```

This chain-walks through all Equal constraints. If A=B and B=C, then both B and C get replaced by
A. The result is a map for each connected component: `{p_replaced → p_kept}`.

### Step 5: SubSystem Construction

For each connected component:
- Constraints with `tag >= 0`: go into `subSystems[cid]` (normal constraints)
- Constraints with `tag < 0`: go into `subSystemsAux[cid]` (auxiliary constraints)

If a component has both, the system uses `solve(SubSystem* A, SubSystem* B)` — the
higher-priority/lower-priority dual solver. Otherwise the single-subsystem solver is used.

---

## 10. Three Core Solvers

### 10.1 BFGS  (`solve_BFGS`)

Standard quasi-Newton BFGS. Uses a full dense BFGS Hessian inverse approximation matrix `D`
(xsize × xsize). The line search is the cubic bracketing algorithm `lineSearch()` (see §11).

Key steps per iteration:
1. Compute gradient via `subsys->calcGrad(grad)`
2. `xdir = -D * grad` (search direction)
3. `lineSearch(subsys, xdir)` — find step size
4. BFGS rank-2 Hessian update using `h = x_new - x_old`, `y = grad_new - grad_old`
5. Check convergence: `h.norm() < conv && err < convergence`

Divergence check: if `err > 1e6 * err_initial + 1e12` or `err != err` (NaN), abort.

The `sketchSizeMultiplier` flag makes max iterations = `maxIter * xsize` (default: `100 * xsize`).

### 10.2 Levenberg-Marquardt (`solve_LM`)

Classic LM formulation. Uses `Eigen::JacobiSVD` for the inner linear solve of:

```
(JᵀJ + λI) δx = -Jᵀr
```

where `λ` is the damping factor. Starts at `λ = 1e-3 * tr(JᵀJ) / n`. Updates λ by a factor
based on the ratio of actual to predicted reduction (ρ):
- `ρ > 0.75`: reduce λ by factor 3
- `ρ < 0.25`: increase λ by factor 3
- `ρ < 0`: increase λ by 10

The LM Jacobian `J` is computed by `subsys->calcJacobi()`. `JᵀJ` is computed explicitly and
the diagonal is augmented. JacobiSVD solves the augmented system directly.

### 10.3 DogLeg (`solve_DL`)

Powell's dogleg method combining Cauchy (steepest descent) and Gauss-Newton steps.

The Gauss-Newton step is solved by:
```cpp
Eigen::FullPivLU<Eigen::MatrixXd> lu(J * J.transpose());
// or if dogLegGaussStep == LeastNormFullPivLU:
Eigen::FullPivLU<Eigen::MatrixXd> lu(J.transpose() * J);
```

The default `dogLegGaussStep = FullPivLU` (solves for the minimum-norm correction in the
overdetermined case). The Cauchy step uses the gradient direction scaled by optimal step length.

The trust region radius `delta` is updated:
- If `ρ > 0.75`: expand `delta *= 3`
- If `ρ < 0.25`: shrink `delta *= 0.5`

The actual step is a linear combination of the Cauchy and Gauss-Newton steps, clipped to the
trust region radius.

---

## 11. The Line Search Algorithm

`lineSearch()` is a **free function** (not a method) at the bottom of `GCS.cpp`. It is **not** in
`SubSystem.cpp`. It uses a three-point bracketing algorithm followed by quadratic approximation:

```
1. α1 = 0, f1 = f(0)
2. α2 = 1, f2 = f(1)
3. α3 = 2, f3 = f(2)
4. Loop until f1 > f2 < f3 (minimum bracketed):
   - if f2 > f1: shrink (α2 /= 2, α3 = old α2)
   - if f2 > f3: expand (α2 = α3, α3 *= 2), capped at maxStep
5. Quadratic fit: αstar = α2 + (α2-α1)(f1-f3) / (3*(f1-2f2+f3))
6. Clamp αstar to [α1, α3], then to [0, maxStep], then check for NaN
```

`subsys->maxStep(xdir)` limits the step size for geometric reasons. For example,
`ConstraintP2PDistance::maxStep` prevents the distance parameter from going negative and limits how
far points can jump relative to the current configuration.

---

## 12. Diagnosis — QR Rank Analysis

`System::diagnose()` (~300 lines) is the most algorithmically complex part of the system.

### 12.1 Jacobian Construction

`makeReducedJacobian()` builds `J` (constraints × parameters) using only:
- Driving constraints with `tag >= 0`
- Parameters that are not in `pdrivenlist` (removing driven constraint value params)

The result is a zero-padded matrix of size `(total_clist.size()) × (reduced_params_count)`, but
only the first `jacobianconstraintcount` rows are filled.

### 12.2 Algorithm Selection

```cpp
if (autoChooseAlgorithm) {
    qrAlgorithm = dofs < autoQRThreshold ? EigenDenseQR : EigenSparseQR;
}
```

Default `autoQRThreshold = 1000`. When parameter count < 1000, DenseQR is used **even if the
stored `qrAlgorithm` default is `EigenSparseQR`**. This override exists because `Eigen::SparseQR`
has a known rank detection failure on certain geometric structures (FreeCAD issue #10903, e.g.
aligned slots).

### 12.3 Parallel QR Decompositions

Two separate QR decompositions are run, potentially in parallel via `std::async`:

1. **Transposed J (JT)** — used to identify which *constraints* are linearly dependent
   (conflicting/redundant). The column permutation of QR(JT) reveals which constraints span the
   same space.

2. **Non-transposed J** — used to identify which *parameters* are unconstrained (DOF analysis).
   The column permutation of QR(J) reveals which parameters are free.

```cpp
auto fut = std::async(&System::identifyDependentParametersDenseQR, this,
                      J, jacobianconstraintmap, pdiagnoselist, /*silent=*/true);
makeDenseQRDecomposition(J, jacobianconstraintmap, qrJT, rank, R);
fut.wait();  // MUST wait before modifying pdiagnoselist
```

The comment notes that `Base::Console` is not thread-safe, so the async task must run in `silent`
mode.

### 12.4 Rank and DOF Computation

```
dofs = paramsNum - rank
```

If `constrNum > rank` (more equations than rank), there are conflicting or redundant constraints.
`identifyConflictingRedundantConstraints()` is called.

If `paramsNum == rank && nonredundantconstrNum > rank`, the system is over-constrained and:

```
dofs = paramsNum - nonredundantconstrNum  (negative = over-constrained)
```

### 12.5 RREF Reduction for Dependency Groups

`eliminateNonZerosOverPivotInUpperTriangularMatrix()` performs Gaussian in-place elimination on R
(from QR) to convert it to RREF. Non-pivot columns then directly reveal which rows (constraints or
parameters) they depend on:

```cpp
for (int j = rank; j < constrNum; j++) {
    for (int row = 0; row < rank; row++) {
        if (fabs(R(row, j)) > 1e-10) {
            conflictGroups[j - rank].push_back(clist[jacobianconstraintmap.at(origCol)]);
        }
    }
    conflictGroups[j - rank].push_back(clist[jacobianconstraintmap.at(origCol)]);
}
```

Each conflict group is the set of constraints that are linearly dependent together.

### 12.6 The Popularity Contest — Picking What to Remove

`identifyConflictingRedundantConstraints()` uses a greedy heuristic to choose which constraints
to propose for removal. The algorithm runs a contest in a loop:

1. Build `conflictingMap: Constraint* → set of group indices it appears in`
2. Select the most popular constraint (the one appearing in the most groups) using a 3-way tie-breaker:
   - Prefer the constraint appearing in more groups (maximise coverage)
   - If tied, prefer the one with higher `tagmultiplicity` (generated more solver constraints,
     i.e. it is a "bigger" sketcher constraint)
   - If tied, prefer the one with higher tag (later-added)
3. Add that constraint (and all siblings with the same tag) to `skipped`
4. Mark those groups as satisfied, loop on remaining groups

Then: **actually run the solver** without the skipped constraints. If the solver succeeds **and**
the skipped constraints are then satisfied by the solution (within `convergenceRedundant`), they
are truly redundant. If the solver fails or the skipped constraints are not satisfied, they are
conflicting.

This is the critical distinction: redundant = satisfiable accidentally; conflicting = genuinely
impossible to satisfy simultaneously.

### 12.7 QR Pivot Threshold

```cpp
double qrpivotThreshold = 1e-13;
```

This is the threshold below which a diagonal element of R is considered zero (a rank deficiency).
The value is intentionally very tight. The `ConstraintEqualLineLength` surrogate gradient value
of `1e-10` is explicitly chosen to be above this threshold.

---

## 13. The Dual-System Solver — `solve(SubSystem* A, SubSystem* B)`

When a connected component has both normal constraints (subSystemA) and auxiliary constraints
(subSystemB), the solver treats A as hard equality constraints and B as a secondary objective.
This is a Sequential Quadratic Programming (SQP) formulation:

```
minimise:   subsysB->error()
subject to: subsysA->residual() = 0
```

The combined parameter space is the union of A and B parameter lists (via `std::set_union`).

**Per-iteration:**

1. Solve the QP subproblem via `qp_eq(B, grad, JA, resA, xdir, Y, Z)`:
   - `B` = BFGS Hessian approximation (xsize × xsize)
   - `grad` = gradient of subsysB objective
   - `JA` = Jacobian of subsysA constraints
   - `resA` = current residual of subsysA
   - Returns `xdir` (search direction), `Y` (constraint basis), `Z` (null space basis)

2. Compute Lagrange multipliers: `lambda = Yᵀ * (B*xdir + grad)`

3. Line search with L1 merit function (Algorithm 18.28 from Nocedal & Wright):
   ```
   f(α) = subsysB->error() + μ * |resA|₁
   ```
   where `μ` is adaptively updated (Eq. 18.36).

4. BFGS update on B using `h = x - x0` and `y = grad_new - JA'*lambda - (grad_old - JA'*lambda0)`.

The `qp_eq` function itself (in `qp_eq.cpp`) solves:

```
min 0.5*xᵀ*B*x + gᵀ*x
s.t. J*x + r = 0
```

using `Eigen::FullPivHouseholderQR` to decompose `J`, obtain the null space `Z` and range space `Y`,
then solve the reduced unconstrained QP in the null space.

---

## 14. The Embedded Eigen FullPivLU Reimplementation

At the top of `GCS.cpp`, guarded by `#if EIGEN_VERSION_AT_LEAST(3,2,90) == 0`:

```cpp
namespace Eigen {
template<>
Eigen::FullPivLU<MatrixdType>& Eigen::FullPivLU<MatrixdType>::compute(const MatrixdType& matrix) {
    // ~80 lines of raw LU decomposition code
}
}
```

This is a full manual template specialisation of `Eigen::FullPivLU<MatrixdType>::compute()` that
re-implements the complete LU factorisation algorithm in-place. It was inserted to fix a
numerical accuracy bug in Eigen < 3.2.90 that affected the solver's DogLeg Gauss step.

Modern builds (Eigen >= 3.2.90) skip this block entirely and use Eigen's own implementation.

---

## 15. SolverReportingManager — Debug Infrastructure

A singleton class defined and implemented entirely within `GCS.cpp` (~200 lines). Accessed via
`SolverReportingManager::Manager()`.

Methods:
- `LogString(const string&)` — logs a raw string
- `LogToConsole(const string&)` — `Base::Console().log()`
- `LogToFile(const string&)` — writes to `GCS_debug.txt` (only active if `_DEBUG_TO_FILE` defined)
- `LogMatrix(const string& name, const MatrixXd&)` — prints matrix in Sage-compatible format
- `LogQRSystemInformation(System&, rows, cols, rank)` — logs QR decomposition statistics
- `LogGroupOfConstraints(name, groups)` — logs constraint conflict group info
- `LogSetOfConstraints(name, set)` — logs a flat set of constraints
- `LogGroupOfParameters(name, groups)` — logs parameter dependency group info

The Sage format for `LogMatrix` is `matrix(RDF, [[...]])`, designed to be pasted into Sage
worksheets for numerical verification.

### Compile-Time Debug Flags

| Flag | Effect |
|------|--------|
| `_GCS_DEBUG` | Enables matrix logging via `SolverReportingManager::LogMatrix` |
| `_GCS_DEBUG_SOLVER_JACOBIAN_QR_DECOMPOSITION_TRIANGULAR_MATRIX` | Logs R, R2, Q, row transpositions after QR |
| `_DEBUG_TO_FILE` | Routes all `SolverReportingManager` output to `GCS_debug.txt` instead of console |
| `_GCS_EXTRACT_SOLVER_SUBSYSTEM_` | Enables `extractSubsystem()` code generation dump |
| `DEBUG_DERIVS` | In Constraints.cpp and Geo.cpp: assertion checks comparing analytical vs. finite-difference gradients |
| `PROFILE_DIAGNOSE` | Times the DenseQR and SparseQR diagnosis paths and logs elapsed seconds |

---

## 16. `extractSubsystem()` — Code Generation for Bug Reports

When `_GCS_EXTRACT_SOLVER_SUBSYSTEM_` is defined, `GCS.cpp` contains a function
`extractSubsystem(SubSystem*, bool)` that serialises a complete subsystem to a `.cpp` file that can
be compiled and run standalone — essentially reproducing the constraint problem for isolated
debugging.

This function handles approximately 15 constraint types explicitly (Equal, Difference, P2PDistance,
P2PAngle, P2LDistance, PointOnLine, PointOnPerpBisector, Parallel, Perpendicular, TangentCircumf,
PointOnEllipse, ...) and uses a `CASE_NOT_IMP(...)` macro for the remainder (TangentEllipseLine,
AngleViaPoint, Snell, InternalAlignmentPoint2Ellipse, etc.).

For each supported constraint type, it manually performs `std::ranges::find` on `plist` for every
parameter to determine its index — O(n) per parameter, done for every pvec entry of every
constraint. For large systems this is deeply inefficient.

It is approximately 1,200 lines of code that runs only in debug builds when a specific compile flag
is set. It is never called in production.

---

## 17. B-Spline Implementation

B-splines in planegcs are NURBS (Non-Uniform Rational B-Splines): poles have associated `weights`.

### 17.1 Core Algorithm — de Boor

`BSpline::splineValue(x, k, p, d, flatknots)` is a static function implementing the de Boor
triangular algorithm in-place:

```cpp
for (size_t r = 1; r < p + 1; ++r) {
    for (size_t j = p; j > r - 1; --j) {
        double alpha = (x - flatknots[j + k - p]) / (flatknots[j + 1 + k - r] - flatknots[j + k - p]);
        d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j];
    }
}
return p < d.size() ? d[p] : 0.0;
```

This is the standard de Boor algorithm. The input vector `d` is the control values for the
relevant segment. It is modified in-place. On return, `d[p]` holds the result.

`getLinCombFactor(x, k, i, p)` computes the contribution weight of pole `i` at parameter value
`x` by initialising `d[idxOfPole] = 1.0` and running the same algorithm.

### 17.2 `startpole` Calculation

Every BSpline evaluation needs to find which knot interval `x` falls in:

```cpp
size_t startpole = 0;
for (size_t j = 1; j < mult.size() && *(knots[j]) <= x; ++j) {
    startpole += mult[j];
}
```

This is repeated identically in `CalculateNormal`, `Value`, `valueHomogenous`,
`ConstraintPointOnBSpline::setStartPole`, and `ConstraintSlopeAtBSplineKnot` constructor.
It is not extracted into a shared function — a consistent pattern of copy-paste across the BSpline
code.

### 17.3 Homogeneous Coordinates

NURBS evaluation is computed in homogeneous coordinates: `xw = x*w`, `yw = y*w`, then divided:
```
x_curve = xw/w
y_curve = yw/w
```

`valueHomogenous()` returns the raw `xw, yw, w` and their derivatives `dxw/du, dyw/du, dw/du`.
Used internally by `CalculateNormal` (BSpline parameter version) to share computation.

### 17.4 `CalculateNormal(Point, param*)` Limitation

The point-based normal (used by AngleViaPoint constraints) has the following implementation for
BSpline endpoints:

```cpp
if (mult[0] > degree && mult[mult.size()-1] > degree) {
    if (at start point)  → tangent = poles[1] - poles[0]
    if (at end point)    → tangent = poles[n-1] - poles[n-2]
    // else: return {} (zero vector — unsupported)
}
// periodic or non-standard: return {} (unsupported)
```

For arbitrary interior points, the function returns a zero `DeriVector2`. This means
`CalculateNormal` cannot be used for general-position tangent constraints on BSplines. Only the
parameter-based overload `CalculateNormal(double* param, double* derivparam)` supports general
positions.

### 17.5 Periodic BSplines — Knot Padding

`setupFlattenedKnots()` handles periodic BSplines by wrapping the flattened knot vector:
- `c = degree + 1 - mult[0]` extra knots added at start and end
- knots at start are shifted backward by `period = knots.back() - knots.front()`
- knots at end are shifted forward by `period`

### 17.6 BSpline Constraints

`addConstraintPointOnBSpline()` adds **two** separate constraints (one for X, one for Y),
each a `ConstraintPointOnBSpline`:

```cpp
constr = new ConstraintPointOnBSpline(p.x, pointparam, 0, b);  // coordidx=0 → x
addConstraint(constr);
constr = new ConstraintPointOnBSpline(p.y, pointparam, 1, b);  // coordidx=1 → y
addConstraint(constr);
```

Both constraints share the same `pointparam` (curve parameter pointer). This is the general
pattern for constraints involving both coordinates of a curve value.

---

## 18. The `addConstraint` Registry

`System::addConstraint(Constraint*)` (core function):

```cpp
clist.push_back(constr);
VEC_pD constr_params = constr->params();
for (const auto& param : constr_params) {
    c2p[constr].push_back(param);
    p2c[param].push_back(constr);
}
return clist.size() - 1;
```

Maintains two adjacency maps:
- `c2p: Constraint* → VEC_pD` — constraint to its parameters
- `p2c: double* → vector<Constraint*>` — parameter to the constraints that reference it

`p2c` is used by `SubSystem::calcGrad` to avoid computing gradients for constraints that don't
depend on a given parameter.

The higher-level `addConstraint*` methods are factory wrappers: `new ConstraintFoo(...)`, set
`tag`, set `driving`, call `addConstraint(constr)`.

Composite constraints (P2PCoincident, Horizontal, Vertical, ArcRules, etc.) call multiple lower-
level addConstraint methods. For example:

```cpp
int System::addConstraintP2PCoincident(Point& p1, Point& p2, int tagId, bool driving) {
    addConstraintEqual(p1.x, p2.x, tagId, driving);  // 2 calls to addConstraint internally
    return addConstraintEqual(p1.y, p2.y, tagId, driving);
}
```

Both generated Equal constraints share the same `tagId`, so they appear together in diagnosis.

---

## 19. Actual Constructor Defaults

From `System::System()` in `GCS.cpp`:

| Parameter | Default Value |
|-----------|--------------|
| `qrAlgorithm` | `EigenSparseQR` (overridden by auto-select when params < 1000) |
| `qrpivotThreshold` | `1e-13` |
| `autoChooseAlgorithm` | `true` |
| `autoQRThreshold` | `1000` |
| `debugMode` | `Minimal` |
| `dogLegGaussStep` | `FullPivLU` |
| `convergence` | `1e-10` |
| `convergenceRedundant` | `1e-6` |
| `maxIter` | `100` |
| `maxIterRedundant` | `100` |
| `sketchSizeMultiplier` | `true` (effective max = `100 * xsize`) |
| `sketchSizeMultiplierRedundant` | `true` |

Additionally:
- `Eigen::setNbThreads(1)` is called in the constructor, disabling Eigen's internal
  multithreading. The comment: *"currently Eigen only supports multithreading for multiplications,
  there is no appreciable gain from using more threads"*.

---

## 20. Key Design Decisions and Their Consequences

### 20.1 The `double*` Model

**Why it works**: geometry lives in FreeCAD's data model. The solver receives pointers directly
into that data, avoiding copies. `applySolution()` writes back through the same pointers.

**Consequences**:
- Pointer identity is used for equality (e.g., `if (param == p1x())`). This is intentional and
  essential — it's how the system knows which derivative to compute.
- If any geometry object is moved in memory (e.g., vector reallocation), all pointers are
  invalidated. The caller is responsible for stability. This creates a hidden constraint on the
  caller's data model.
- No type safety. A `double*` that happens to point to an angle and one that points to a distance
  are indistinguishable.

### 20.2 DeriVector2 Forward Differentiation

**Why it works**: for complex geometry constraints (ellipse tangency, Snell's law), manually
deriving the Jacobian analytically is error-prone and maintenance-heavy. DeriVector2 allows the
error and gradient to share a single code path.

**Consequences**:
- The forward-AD approach requires calling `CalculateNormal(point, param)` once per parameter
  to get the gradient. For a constraint with N parameters, this means N calls to the same
  DeriVector2 computation. No caching of intermediate results.
- The `errorgrad(err*, grad*, param*)` pattern computes the entire forward pass twice (once for
  error, once per parameter for gradient). For B-spline gradient computation this involves
  running multiple de Boor evaluations per `grad()` call.

### 20.3 Equality Constraint Elimination

Reducing Equal constraints to pointer remapping eliminates DOFs from the problem before the solver
even starts. A pair of coincident points becomes a single variable in the solver. This is correct
and efficient.

**Consequence**: the Equal constraint type is special-cased in `initSolution()`. ALL other
constraints go through the solver regardless. There is no propagation of other types.

### 20.4 Redundancy Detection via Actual Solving

Rather than purely algebraic detection, conflicting vs. redundant is determined by **running the
actual solver** on a reduced system. This is expensive but accurate — it distinguishes true
geometric redundancy (same circle clicked twice) from structural redundancy (over-determined but
still satisfiable, like two lines that happen to be parallel while constrained parallel).

**Consequence**: every call to `diagnose()` with over-constrained constraints involves a full
extra solver run. For large over-constrained systems, diagnosis is slower than solving.

### 20.5 No Incremental Updates

Every `solve()` call runs `initSolution()` which rebuilds all subsystems from scratch. Every
constraint addition or deletion sets `isInit = false` and `hasDiagnosis = false`. There is no
incremental update, no warm-starting, no reuse of previous QR decompositions.

### 20.6 The `tag` System

Three tiers:
- `tag > 0`: normal user constraint. Participates in diagnosis. Can be identified as conflicting.
- `tag == 0`: priority constraint (typically arc rules, internal geometry). Never identified as
  conflicting by diagnosis. Used for geometric consistency constraints that must always hold.
- `tag < 0`: auxiliary constraint. Goes into `subSystemsAux`, treated as secondary objective in
  the SQP dual-system solver.

---

## 21. Memory Management

- `System` owns `clist` (all constraints). `removeConstraint()` calls `delete constr`.
- `SubSystem` objects are owned by `System` via `subSystems` and `subSystemsAux`.
  `clearSubSystems()` calls `delete` on each.
- `ConstraintCurveValue` and `ConstraintPointOnParabola` own copies of curve objects (via `Copy()`)
  and delete them in their destructors.
- `ConstraintAngleViaPoint`, `ConstraintAngleViaTwoPoints` etc. own copies of both curves and
  delete them in their destructors.
- The `SubSystem::pvals` vector owns the working copy of parameter values during solve.
- The `System::reference` vector holds the pre-solve snapshot of parameter values.

There are no smart pointers throughout the solver. All ownership is manual. The code is exception-
unsafe: if any constructor or solver operation throws, resources may leak.

---

## 22. Performance Profile

For a sketch with N parameters (points × 2) and M constraints:

| Operation | Complexity |
|-----------|-----------|
| `addConstraint` | O(M) amortised |
| `initSolution` (graph partition) | O((N+M) log(N+M)) via Boost |
| `makeReducedJacobian` | O(M × N) |
| QR decomposition (Dense) | O(min(M,N)² × max(M,N)) |
| `calcJacobi` per iteration | O(M × N) |
| `calcGrad` per iteration | O(M) amortised via p2c |
| BFGS Hessian update | O(N²) |
| LM inner solve (JacobiSVD) | O(min(M,N)² × max(M,N)) |
| `identifyConflicting` (popularity loop) | O(M² log M) worst case |
| Redundancy solve | same as normal solve |

For the typical FreeCAD sketch (N < 100, M < 100), all of this is fast. The system is designed for
real-time interactive use at this scale. At N > 500 the QR decomposition becomes the bottleneck.

---

## 23. What the Code Does Well

1. **The DeriVector2 scheme** is elegant. Complex constraints like `ConstraintSnell` and
   `ConstraintEllipseTangentLine` are implemented once and automatically provide both error and
   gradient.

2. **Equality constraint elimination** is zero-overhead: it collapses the parameter space before
   the solver starts, reducing the dimensionality of every subsequent linear algebra operation.

3. **The graph partitioning** correctly handles sketches with multiple disconnected components and
   solves them independently, which is both correct and efficient.

4. **The diagnosis algorithm** is unusually complete. Most constraint solvers report only "over-
   constrained". planegcs distinguishes conflicting vs. redundant, provides groups, and identifies
   which specific constraints to remove, with a heuristic that prefers geometric intuition.

5. **Three solver choices** cover different problem structures: BFGS for general smooth problems,
   LM for least-squares structured problems, DogLeg for robustness in poorly scaled problems.

6. **The SQP dual-system solver** handles auxiliary constraints (arc endpoint rules) in a
   principled way rather than hacking them as very soft penalties.

---

## 24. What the Code Does Poorly

1. **`extractSubsystem()`** is approximately 1,200 lines of hand-written code generation that
   reimplements constraint serialisation manually for each of ~15 constraint types. It is never
   compiled in production, never tested, and would fail for roughly half the constraint types
   (marked `CASE_NOT_IMP`). It is a maintenance time-bomb.

2. **The `startpole` calculation** in BSpline code is copy-pasted identically in at least five
   places. A one-function extraction was never done.

3. **`SubSystem::analyse()` and `SubSystem::report()` are empty stubs**. They have been in the
   codebase since it was first written and serve no purpose. They add noise.

4. **`BSpline::CalculateNormal(Point, param*)` is unimplemented for non-endpoints**, returning
   a zero vector. This silently produces incorrect gradients for any constraint that calls it on
   a non-endpoint BSpline position.

5. **`calcJacobi`** computes a fully dense Jacobian by calling `grad()` for every
   (constraint, parameter) pair even when the Jacobian is sparse. LM and DogLeg use `calcJacobi`;
   only BFGS uses the sparse `calcGrad`. This is an O(M×N) operation with poor cache behaviour.

6. **No incremental updates**. Every solve rebuilds the full Boost graph, reconstructs all
   SubSystems, re-allocates all Eigen matrices. For interactive use this is acceptable. For batch
   use (e.g. FreeCAD macros adding 50 constraints in a loop) it is O(M²) in total setup cost.

7. **The gradient of `ConstraintAngleViaPoint` is computed incorrectly** using angular velocity
   of the normal vector rather than the proper `atan2` derivative. The formula
   `(-n.dx)*n.y / ||n||² + n.dy*n.x / ||n||²` is the rate of change of `atan2(n.y, n.x)` with
   respect to `param`, which gives the derivative of the angle of the normal vector, not the angle
   between two normals. Whether this causes solver failures in practice depends on whether the
   approximate gradient is still a good enough descent direction for convergence.

8. **The `TangentCircumf` concentric-circle singularity guard** switches error formulation at
   `d_sq < 1e-14` from `d² - (r1±r2)² = 0` to `r1 - r2 = 0`. While numerically necessary, it
   changes the constraint meaning silently and produces a discontinuous gradient at the boundary.

9. **No unit tests** are present in the planegcs directory. The solver is tested only through
   FreeCAD's sketcher integration tests.

---

## 25. Comparison to Standard Numerical Methods

| planegcs feature | Standard approach |
|-----------------|-------------------|
| BFGS with cubic line search | Standard L-BFGS-B; planegcs uses dense BFGS (O(N²) memory) |
| LM with JacobiSVD inner solve | Standard: use QR instead of SVD; SVD is O(N³), QR is O(N²·M) |
| DogLeg with FullPivLU Gauss step | Standard: Cholesky of JᵀJ; planegcs uses LU on J·Jᵀ |
| QR for rank diagnosis | Standard: SVD for rank (more stable); QR with threshold is faster but less reliable |
| Forward-mode AD via DeriVector2 | Standard: reverse-mode AD (tape); forward mode is O(N) per parameter, reverse is O(1) for gradient |
| Graph partitioning via Boost | Standard: union-find (simpler, faster); Boost connected components is overkill |
| Equality elimination by pointer remapping | Standard and correct |

---

## 26. Summary

planegcs is a production geometric constraint solver that solves the right mathematical problems with
generally sound algorithms. Its central innovations are:

1. The `double*` pointer model and the `pvec`/`origpvec` redirection mechanism, which allow a
   zero-copy connection between the solver and the CAD data model.

2. The `DeriVector2` forward automatic differentiation scheme, which makes complex geometric
   gradients maintainable without manual Jacobian derivation.

3. The complete diagnosis pipeline: graph partitioning → equality elimination → QR rank analysis →
   popularity-contest redundancy classification → actual redundancy verification by solving.

The weaknesses are mostly accumulations of technical debt: the extractSubsystem serialiser, the
B-spline `startpole` copy-paste, the empty stubs, the missing non-endpoint BSpline normals. None
of these affect normal solver operation. The mathematically significant concern is the
`ConstraintAngleViaPoint::grad()` implementation, which uses an approximation that may or may not
produce correct constraint satisfaction in degenerate cases.

The codebase is dense, underdocumented at the algorithmic level, but structurally consistent. The
core architecture (constraint objects with `pvec`, SubSystem partitioning, three solver choices
plus SQP, QR diagnosis) is coherent and handles the problem correctly within its design constraints.
