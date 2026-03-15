# Glacier Ice Flow Simulation

Numerical simulation of ice flow in the Arolla glacier using the Finite Element Method (FEM). Solves a simplified form of the Stokes equations to model ice velocity fields under gravitational forcing.

**Authors:** Sebastijan Babic, Felix Almay
**Course:** Numerical Analysis II — Stockholm University (DA5001)

---

## Background

Glacier dynamics can be modelled using the shallow ice approximation of the Stokes equations. This project implements a 2D solver for the horizontal velocity field $v_x$ over a real glacier cross-section:

$$2 \frac{\partial}{\partial x}\left(\eta \frac{\partial v_x}{\partial x}\right) + \frac{1}{2} \frac{\partial}{\partial z}\left(\eta \frac{\partial v_x}{\partial z}\right) = \rho g \frac{\partial h}{\partial x}$$

where $\eta$ is the ice viscosity, $\rho$ the ice density, $g$ gravitational acceleration, and $h$ the surface elevation.

## Methods & Tools

- **FEM solver:** [FEniCSx (dolfinx)](https://fenicsproject.org/) with UFL for variational formulation
- **Mesh:** Real Arolla glacier geometry loaded from XDMF/HDF5 format
- **Parallelism:** MPI via `mpi4py` for distributed computation
- **Visualisation:** PyVista for 3D mesh and field rendering
- **Language:** Python 3

## Project Structure

```
glacier-flow-simulation/
├── src/
│   ├── main_code.py        # Main FEM solver
│   └── helpfunctions.py    # Mesh marking, surface elevation utilities
├── data/
│   ├── arolla.xdmf         # Glacier mesh (XDMF format)
│   └── arolla.h5           # Mesh data (HDF5)
├── results/
│   └── velocity.png        # Computed velocity field output
├── docs/
│   └── report.pdf          # Full project report
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

Install FEniCSx via conda (recommended):

```bash
conda create -n fenicsx-env
conda activate fenicsx-env
conda install -c conda-forge fenics-dolfinx mpi4py pyvista
```

Or see the [FEniCSx installation guide](https://fenicsproject.org/download/).

### Running the solver

```bash
cd src
python main_code.py
# or with MPI:
mpirun -n 4 python main_code.py
```

Make sure `arolla.xdmf` and `arolla.h5` are present in the `data/` folder and that the path in `main_code.py` points to them.

## Results

The solver outputs the horizontal velocity field $v_x$ over the glacier cross-section. Boundary conditions enforce zero velocity at the glacier bed (no-slip condition).

<!-- Add a results image here once generated -->
<!-- ![Velocity field](results/velocity.png) -->

## What's Next

- [ ] Implement the nonlinear viscosity (Glen's flow law, $n = 3$)
- [ ] Extend to full Stokes (include vertical velocity component)
- [ ] Add time-stepping to simulate glacier evolution
- [ ] Compare results against observed surface velocity data

## References

- Greve, R. & Blatter, H. (2009). *Dynamics of Ice Sheets and Glaciers*. Springer.
- [FEniCSx documentation](https://docs.fenicsproject.org/)
