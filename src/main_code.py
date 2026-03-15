''' DA5001 project
    Authors: Felix Almay, Sebastijan Babic
    Date: 2026-01-08 '''

import sys
from mpi4py import MPI
from dolfinx import fem, io, plot, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl
import pyvista
from helpfunctions import mark_bed_surface, get_h

def load_mesh():
    ''' trying to load mesh '''
    comm = MPI.COMM_WORLD
    try:
        with io.XDMFFile(comm, "arolla.xdmf", "r") as xdmf:
            domain = xdmf.read_mesh(name="Grid")
        print("Checked: Mesh loaded successfully.")
        return domain
    except FileNotFoundError as e:
        print("\n[ERROR] Could not load mesh.")
        print(f"Error details: {e}")
        print("Make sure 'arolla.xdmf' AND 'arolla.h5' are in the correct folder")
        print("Also check that arolla.xdmf text actually points to 'arolla.h5'.\n")
        sys.exit()

def set_boundary_conditions(domain, V):
    ''' Set and return Dirichlet bedrock BC '''
    tdim = domain.topology.dim
    fdim = tdim - 1

    boundaries = mark_bed_surface(domain)
    bed_facets = boundaries.find(2)
    bed_dofs = fem.locate_dofs_topological(V, fdim, bed_facets)

    bc_u = fem.dirichletbc(default_scalar_type(0), bed_dofs, V)
    return boundaries, bc_u

def create_solve_problem(V, bc, boundaries):
    ''' Create and solve the problem on the domain 
        2 * ∂x(η * ∂x(vx)) + 0.5 * ∂z(η * ∂z(vx)) = ρ * g * ∂x(h) '''
    u = ufl.TrialFunction(V) # trial function to solve for
    v = ufl.TestFunction(V)  # test function

    # Parameter values from table 1 in the paper
    A = 1e-16 # Rate factor [Pa^(-3)*s^(-1)]
    rho = 910 # Density [kg*m^(-3)]
    g = 9.81  # Gravitational constant [m*s^(-2)]
    n = 3     # Glen's parameter [1]
    eta = 1   # Viscosity [N*s*m^(-2)], set to 1 for linear system
    h = get_h(V, boundaries) # Surface elevation (vertical coordinate)

    f = -rho * g * ufl.Dx(h, 0) # f = -ρg∂x(h)
    

    a = eta * (2 * ufl.Dx(u, 0) * ufl.Dx(v, 0) + 0.5 * ufl.Dx(u, 1) * ufl.Dx(v, 1)) * ufl.dx # a = 2η∂x(vx)∂x(vx) + 0.5η∂z(vx)∂z(vx)
    L = f * v * ufl.dx 

    # Create and solve the problem, save result in uh
    uh = LinearProblem(
        a,
        L,
        bcs=[bc],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="Poisson",
    ).solve()
    return uh

def plot_mesh(grid):
    ''' Plot the mesh '''
    plotter = pyvista.Plotter()
    plotter.add_mesh(grid, show_edges=True)
    plotter.view_xy()
    plotter.show()

def plot_solution(V, uh, filename="velocity_solution.png", zoom=1.0):
    ''' Plot the problem solution with zoom and text, then save to file '''
    # 1. Create the grid from FEniCSx data
    u_topology, u_cell_types, u_geometry = plot.vtk_mesh(V)
    u_grid = pyvista.UnstructuredGrid(u_topology, u_cell_types, u_geometry)
    u_grid.point_data["u"] = uh.x.array.real
    u_grid.set_active_scalars("u")
    
    # 2. Setup Plotter with high resolution
    u_plotter = pyvista.Plotter(window_size=[2000, 1000], off_screen=True)

    # 3. Add the mesh
    u_plotter.add_mesh(u_grid, show_edges=True, cmap="viridis")
    
    # 4. Set View and Zoom
    u_plotter.view_xy()  # View from the "front" (X-Y plane)
    u_plotter.camera.zoom(zoom) # Zoom in: >1 zooms in, <1 zooms out
    
    # 5. Add Descriptive Text
    u_plotter.add_text("Horizontal Velocity Field (Linear Model)", 
                       position=(650, 900),
                       font_size=20, 
                       color="black")

    param_text = "Parameters: eta=1, rho=910, g=9.81"
    u_plotter.add_text(param_text, 
                       position=(750, 850), 
                       font_size=16, 
                       color="grey")
    
    # 6. Save Screenshot
    u_plotter.screenshot(filename)
    
    print(f"Plot saved to {filename}")
    return u_grid

def plot_all(domain, uh, V):
    '''Plot everything '''
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim, tdim)
    topology, cell_types, geometry = plot.vtk_mesh(domain, tdim)
    grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)

    # plot_mesh(grid)
    u_grid = plot_solution(V, uh, filename="velocity.png", zoom=2.0)
    # plot_warped_figure(u_grid)

def plot_warped_figure(u_grid):
    ''' Plot warped figure '''
    warped = u_grid.warp_by_scalar()
    plotter2 = pyvista.Plotter()
    plotter2.add_mesh(warped, show_edges=True, show_scalar_bar=True)
    plotter2.show()

def main():
    ''' Main function '''
    domain = load_mesh()

    # implementing a linear version of equation 15:
    # 2 * ∂x(η * ∂x(vx)) + 0.5 * ∂z(η * ∂z(vx)) = ρ * g * ∂x(h)
    # the idea is as follows:
    # 1. marking boundaries via mark_bed_surface(mesh), ID 1 is ice/atmoshpere, ID 2 is bedrock
    # 2. apply BC, u = 0 to facets with ID 2, i.e. velocity = 0 at bedrock
    # 3. task 4: set eta = 1 to solve a linear system instead of non-linear
    V = fem.functionspace(domain, ("Lagrange", 1))

    # Next we define boundary conditions
    boundaries, bc = set_boundary_conditions(domain, V)

    uh = create_solve_problem(V, bc, boundaries)

    plot_all(domain, uh, V)

if __name__ == "__main__":
    main()
