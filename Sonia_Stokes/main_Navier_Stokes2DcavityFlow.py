import numpy as np
from scipy.sparse import diags
from analyticalInfoCavityFlowStokes import * 
from PlottingFunctions import *
from ReferenceElement import *
from ErrorComputation import *
from MeshingFunctions import *
from SystemComputation import *
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib import cm
from matplotlib.ticker import LinearLocator, FormatStrFormatter
# This library enhances some plot options
from mpl_toolkits.mplot3d import Axes3D
# Plots are shown on a new window, where we can move and zoom
#matplotlib auto  

do_plot = 1

# Problem definition 
domain = np.array([0,1,0,1])
viscosity=0.0005

# Stokes reference element and computational mesh
referenceElementStokes=defineRefElementStokesQ2Q1()
nx = 40; ny = nx; print('Number of elements',np.array([nx,ny]))
#X,T,Xp,Tp = UniformRectangleMeshStokesQ1Q2(domain,nx,ny)
X,T,Xp,Tp = CavityFlowMeshStokesQ1Q2(domain,nx,ny)
if do_plot == 1:
    plotMeshStokesQ2Q1(X,T,Xp,Tp,referenceElementStokes); plt.show()

# FE system assembly
# [K,f,Gt] = computeSystemStokes(X,T,Xp,Tp,referenceElementStokes)
# nOfNodesP=Xp.shape[0]
# A=np.block([[viscosity*K,Gt],[np.transpose(Gt),np.zeros((nOfNodesP,nOfNodesP))]])
# b=np.vstack((f,np.zeros((nOfNodesP,1))))
# plt.spy(A); plt.show()

A,b=computeSystemStokesSparse(viscosity,X,T,Xp,Tp,referenceElementStokes)

# Dirichlet boundary conditions
x1 = domain[0]; x2 = domain[1]; y1 = domain[2]; y2 = domain[3]
tol = 1e-8
nodes_Left = np.where(abs(X[:,0]-x1)<tol)[0]
nodes_Right = np.where(abs(X[:,0]-x2)<tol)[0]
nodes_Bottom = np.where(abs(X[:,1]-y1)<tol)[0]
nodes_Top = np.where(abs(X[:,1]-y2)<tol)[0]
nodesDir = np.unique(np.block([nodes_Left,nodes_Right,nodes_Bottom,nodes_Top]))
nOfNodes=X.shape[0]
dofDir=np.hstack((nodesDir,nodesDir+nOfNodes,nodesDir[0]+2*nOfNodes)) #velocity at all boundary, pressure at 1st node of the boundary because otherwise the system has no unique solution - we can add a constant to the pressure field and the velocity field is not affected, thus lets just anchor it somwhere.
uDx,uDy,pD = exactSolStokes(X[nodesDir,:])
valDir=np.hstack((uDx,uDy,pD[0])); valDir.shape = (len(valDir),1)

# System reduction and solution 
#sol = findSolution_SystemReduction(A,b,dofDir,valDir)
sol = findSolutionSparse_SystemReduction(A,b,dofDir,valDir)
ux=sol[:nOfNodes]; uy=sol[nOfNodes:2*nOfNodes]; p=sol[2*nOfNodes:]
    
#Plots
if do_plot==1:
    surfPlot(p,Xp,Tp)
    plt.title('pressure - FEM')
    plt.show()    
    plt.quiver(X[:,0],X[:,1],ux,uy)
    plt.title('velocity - FEM')
    plt.show()
    #Computation of the stream function and plot of stream lines
    Tboundary=boundaryConnectivityQ2Q1(X,T,Xp,Tp)
    phi = computeStreamFunction(ux,uy,X,T,Tboundary,referenceElementStokes)
    contourPlot(phi,X,T)
    plt.title('Stream lines')
    plt.show()

# 0) loooking at the convergence with streamlines
Tboundary = boundaryConnectivityQ2Q1(X, T, Xp, Tp)   # compute once, before the loop

def streamFunction(s):
    ux = s[:nOfNodes]; uy = s[nOfNodes:2*nOfNodes]
    return np.ravel(computeStreamFunction(ux, uy, X, T, Tboundary, referenceElementStokes))

phis = [streamFunction(sol)]          # iteration 0 = Stokes solution


# 1) Stokes solution = initial guess
sol = findSolutionSparse_SystemReduction(A, b, dofDir, valDir)

tol = 0.5e-8
maxIter = 50
increments = []

for k in range(maxIter):
    # 2) convection matrix with the advecting velocity frozen at the current iterate
    C = computeCmatrixNavierStokesSparse(sol, X, T, Xp.shape[0], referenceElementStokes)
    # 3) linear (Oseen) solve with the same boundary conditions
    solNew = findSolutionSparse_SystemReduction(A + C, b, dofDir, valDir)
    # 4) convergence check
    inc = np.max(np.abs(solNew - sol))
    increments.append(inc)
    sol = solNew
    phis.append(streamFunction(sol))  # store streamlines of this iterate
    print(f'iter {k+1}: |dx|_inf = {inc:.3e}')
    if inc < tol:
        break

# 5) convergence plot
plt.plot(range(1, len(increments)+1), np.log10(increments), '*-')
plt.xlabel('Iterations'); plt.ylabel('log10 |Δx|∞'); plt.show()




# Plot a few iterations with the same contour levels
tri = mtri.Triangulation(X[:, 0], X[:, 1])
levels = np.linspace(phis[-1].min(), phis[-1].max(), 30)
show = sorted(set([0, 1, 2, 3, len(phis)//2, len(phis) - 1]))

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, k in zip(axes.flat, show):
    ax.tricontour(tri, phis[k], levels=levels, colors='b', linewidths=0.7)
    ax.set_aspect('equal')
    ax.set_title('Stokes (iter 0)' if k == 0 else f'Picard iter {k}')
plt.tight_layout(); plt.show()



# the vortices in corners
phi = phis[-1] if 'phis' in dir() else streamFunction(sol)
phi = phi - np.mean(phi[nodesDir])            # put the wall at about 0
s = np.sign(phi[np.argmax(np.abs(phi))])
m = s*phi                                     # main vortex > 0, eddies < 0

main_levels = np.linspace(0, m.max(), 20)[1:]                      # 19 lines in the main vortex
eddy_levels = -np.geomspace(abs(m.min()), abs(m.min())*1e-3, 12)   # 12 lines, log-spaced

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
views = [((0, 1), (0, 1), 'whole cavity'),
         ((0, 0.25), (0, 0.25), 'bottom-left'),
         ((0.7, 1), (0, 0.3), 'bottom-right')]
for ax, (xl, yl, title) in zip(axes, views):
    ax.tricontour(tri, m, levels=main_levels, colors='b', linewidths=0.6)
    if m.min() < 0:
        ax.tricontour(tri, m, levels=eddy_levels, colors='r', linewidths=0.6)
    ax.tricontour(tri, m, levels=[0], colors='k', linewidths=1.2)   # separating streamline
    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_aspect('equal'); ax.set_title(title)
plt.tight_layout(); plt.show()