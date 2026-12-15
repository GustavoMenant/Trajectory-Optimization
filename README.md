# Trajectory Optimization

Obstacle-avoiding trajectory planning, solved with a pure Newton method whose Hessian is
approximated by BFGS. Written in C++ with [Eigen](https://eigen.tuxfamily.org).

A vehicle has to go from $A = (0, 0)$ to $B = (10, 10)$ while staying away from three static
obstacles. The path is discretized into $n = 100$ steps, and the 99 intermediate points
$(x_k, y_k)$ are the unknowns. The objective trades off a short, smooth path against the
distance to each obstacle:

$$
\min \; \sum_k \Big[ (x_{k+1} - x_k)^2 + (y_{k+1} - y_k)^2 \Big]
\;+\; \sum_k \sum_j w_j \exp\!\left( -\frac{(x_k - x_{\mathrm{obs},j})^2 + (y_k - y_{\mathrm{obs},j})^2}{2\sigma_j^2} \right)
$$

where $w_j$ is the penalty weight and $\sigma_j$ the safety radius of obstacle $j$.

## Method

Newton's method in its pure form: the step is always the full step, with no line search.

$$
d_k = -B_k^{-1} \, \nabla f(x_k), \qquad x_{k+1} = x_k + d_k
$$

The Hessian is never computed. $B_k$ is built from the gradients with the BFGS update,
using the step $s = x_{k+1} - x_k$ and the gradient change $y = \nabla f(x_{k+1}) - \nabla f(x_k)$:

$$
B_{k+1} = B_k - \frac{B_k s s^\top B_k}{s^\top B_k s} + \frac{y y^\top}{y^\top s}
$$

The update is skipped when $y^\top s \le 10^{-10}$, which keeps $B_k$ positive definite.
The first approximation is $B_0 = 4I$, and the iteration stops when $\lVert \nabla f \rVert < 10^{-6}$
(or after 2000 iterations).

## Project structure

| File | Description |
|---|---|
| `include/Newton.hpp`, `src/Newton.cpp` | Generic solver. It only needs a function that returns the gradient. |
| `src/Trajectory.cpp` | The trajectory problem: obstacles, objective and gradient. Runs the solver and saves the result. |
| `CMakeLists.txt`, `CMakePresets.json` | CMake build (C++20). |
| `vcpkg.json` | Dependency manifest (Eigen). |

## Build and run

**Visual Studio:** open the folder, select a preset and run `Newton`. vcpkg installs Eigen from
`vcpkg.json`.

**Command line** (needs CMake, a C++20 compiler and Eigen 3, for example `apt install libeigen3-dev`
or `brew install eigen`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/Newton
```

If you get Eigen from vcpkg, also pass
`-DCMAKE_TOOLCHAIN_FILE=<vcpkg root>/scripts/buildsystems/vcpkg.cmake`.

## Output

The program prints the progress and the final objective value. With the straight line from A to B
as the starting guess, it converges in 268 iterations to $f = 4.13119$. It also writes
`trajetoria.txt` in the working directory: the 101 points of the path, from A to B, as a list of
`[x, y]` pairs. The file is a valid JavaScript (and JSON) array, so it can be plotted directly
from a browser, for example with p5.js.

```text
[
  [0, 0],
  [0.1866225519, -0.0349083891],
  ...
  [10, 10]
]
```

## Using the solver for another problem

`Newton.hpp` does not know about trajectories:

```cpp
#include "Newton.hpp"

Eigen::VectorXd my_gradient(const Eigen::VectorXd& x) { /* ... */ }

NewtonOptions options;                 // max_iterations, tolerance, initial_hessian_scale, verbose
NewtonResult result = newton_bfgs(my_gradient, x0, options);
// result.x, result.iterations, result.gradient_norm, result.converged
```

## Notes

- There is no line search, so the method is not globally convergent. It finds a local minimum,
  and which one it finds depends on the starting guess and on `initial_hessian_scale`
  ($B_0$). With the default value, the straight-line start leads to a path that goes around
  the obstacles with a margin well beyond their safety radius.
- A commented-out SR1 update is kept in `src/Newton.cpp` for comparison. SR1 has no curvature
  check, and in tests without a line search its final result changed with the compiler
  settings, so BFGS is the default.
