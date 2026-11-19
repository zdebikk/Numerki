import numpy as np
import matplotlib.pyplot as plt
from MeshingFunctions import *
from ReferenceElement import *
from SystemComputation import *
from AnalyticalInfo import *

# Solution of u_t = Delta(u) in Omega = (0,5)^2
# u(x, 0) = 16, u(x, t) = 116 - 300/(t+3) on dOmega
plt.rcParams['savefig.dpi'] = 300

# Problem parameters
nu = 1.0                         # Diffusivity (u_t = Delta u)
Tf = 10.0                        # Final time (adjust as needed)
domain = np.array([0, 5, 0, 5])  # Omega = (0, 5)^2

# Reference element (Q1: Linear Quadrilaterals) & Mesh
elementType = 0  # 0 = Quadrilaterals
degree = 1       # 1 = Linear (Q1)
refElement = defineRefElement2D(elementType, degree)

nx = 20
ny = nx
h = (domain[1] - domain[0]) / nx
X, T = UniformRectangleMesh(domain, nx, ny, refElement)
nOfNodes = X.shape[0]

# Identify Dirichlet boundary nodes (all 4 edges of (0,5)^2)
x1, x2, y1, y2 = domain[0], domain[1], domain[2], domain[3]
tol = 1e-8
nodes_Left   = np.where(np.abs(X[:, 0] - x1) < tol)[0]
nodes_Right  = np.where(np.abs(X[:, 0] - x2) < tol)[0]
nodes_Bottom = np.where(np.abs(X[:, 1] - y1) < tol)[0]
nodes_Top    = np.where(np.abs(X[:, 1] - y2) < tol)[0]

nodesDir = np.unique(np.block([nodes_Left, nodes_Right, nodes_Bottom, nodes_Top]))
nodesUnk = np.setdiff1d(np.arange(nOfNodes), nodesDir)

# FE system assembly
K, M, MLumped, f = computeSystem_HeatEqn2D(X, T, refElement)

# Reduced matrices for system reduction
K_UU = K[nodesUnk, :][:, nodesUnk]
K_UD = K[nodesUnk, :][:, nodesDir]
f_U  = f[nodesUnk].ravel()

# Diagonal of the reduced lumped mass matrix (M_L_UD = 0 because MLumped is diagonal)
M_L_UU_diag = np.diag(MLumped)[nodesUnk]

# Explicit Euler time discretization
# Stability limit for 2D Q1 with lumped mass: dt <= h^2 / (2 * nu)
timeStep = 0.5 * (h**2 / (2 * nu))  # Safety factor of 0.5
timeIterations = round(Tf / timeStep) + 1
timeStep = Tf / (timeIterations - 1)
timeVec = np.linspace(0, Tf, timeIterations)
print(f"Mesh h = {h:.4f}, Time steps = {timeIterations}, dt = {timeStep:.6f}")

# Allocate solution array
u_SolExp = np.zeros((nOfNodes, timeIterations))

# Initial condition: u(x, 0) = 16
u_SolExp[:, 0] = initial_Cond_2D(X)

# Explicit Euler time integration with lumped mass matrix
for k in np.arange(timeIterations - 1):
    tk = timeVec[k]
    tk1 = timeVec[k + 1]

    # Time-dependent Dirichlet boundary values at t_k
    u_D_k = np.full(len(nodesDir), boundary_Cg(tk))

    # RHS: f_U - nu * (K_UU * u_U^k + K_UD * u_D^k)
    rhs = f_U - nu * (K_UU @ u_SolExp[nodesUnk, k] + K_UD @ u_D_k)

    # Diagonal solve (element-wise division by lumped mass)
    du_dt = rhs / M_L_UU_diag

    # Update interior nodes and prescribe boundary nodes at t_{k+1}
    u_SolExp[nodesUnk, k + 1] = u_SolExp[nodesUnk, k] + timeStep * du_dt
    u_SolExp[nodesDir, k + 1] = boundary_Cg(tk1)

# ==========================================
# Visualization (Temperature Evolution)
# ==========================================
XX = X[:, 0].reshape((ny + 1, nx + 1))
YY = X[:, 1].reshape((ny + 1, nx + 1))

# Plot 4 snapshots across [0, Tf]
snapshot_indices = [
    0,
    timeIterations // 4,
    timeIterations // 2,
    timeIterations - 1
]

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
vmin, vmax = 16, boundary_Cg(Tf)

for ax, idx in zip(axes, snapshot_indices):
    U_grid = u_SolExp[:, idx].reshape((ny + 1, nx + 1))
    cf = ax.contourf(XX, YY, U_grid, levels=20, cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_title(f"t = {timeVec[idx]:.2f} s\n(wall = {boundary_Cg(timeVec[idx]):.1f} °C)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect('equal')

fig.colorbar(cf, ax=axes.ravel().tolist(), label="Temperature (°C)")
plt.suptitle("2D Thin Film Heating (Q1 Elements, Lumped Mass, Explicit Euler)")
plt.show()



# ==========================================
# Temperature Evolution at Center x = (2.5, 2.5)
# ==========================================
center_idx = np.where(
    (np.abs(X[:, 0] - 2.5) < tol) & (np.abs(X[:, 1] - 2.5) < tol)
)[0][0]

u_center = u_SolExp[center_idx, :]
u_wall = boundary_Cg(timeVec)

print(f"At T = {Tf}, u(2.5, 2.5, T) = {u_center[-1]:.4f} °C (Wall = {u_wall[-1]:.2f} °C)")

plt.figure(figsize=(8, 5))
plt.plot(timeVec, u_center, label=r'Center $u(2.5, 2.5, t)$', linewidth=2, color='#d62728')
plt.plot(timeVec, u_wall, '--', label=r'Wall $g(t)$', linewidth=1.5, color='#1f77b4')
plt.xlabel('Time $t$', fontsize=12)
plt.ylabel('Temperature $u$ (°C)', fontsize=12)
plt.title(rf'Temperature Evolution at $\mathbf{{x}} = (2.5, 2.5)$ for $t \in [0, {Tf}]$', fontsize=13)
plt.xlim(0, Tf)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(fontsize=11)
plt.tight_layout()
plt.show()