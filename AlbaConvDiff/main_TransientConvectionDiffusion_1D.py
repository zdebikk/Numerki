import numpy as np
import matplotlib.pyplot as plt
from MeshingFunctions import *
from ReferenceElement import *
from AnalyticalInfo import *
from SystemComputation import *

## Solution of the transient 1D convection-diffusion equation u_t+au_x-nu*u_xx = 0 in (0,1)
nu = 1e-2 # Diffusivity
a  = 1    # Convection velocity 
Tf = 0.6  # Final time

# Reference element definition
degree=1
refElement=defineRefElement1D(degree)

# Computational mesh
domain = np.array([0,1])
nOfElements=100; h = 1/nOfElements
X,T=uniform1dMesh(domain[0],domain[1],nOfElements,degree)
print('Pe =',a*h/(2*nu))

# ODE system assembly
nOfNodes = X.shape[0]
C,K,M,_ = computeSystem_ConvectionDiffusion(X,T)
ML = np.diag(M.sum(axis=1))   # Lumped mass matrix (row sums)
A = a*C+nu*K

f = np.zeros((nOfNodes,1))

#Homogeneous Dirichlet boundary conditions at both ends
nodesDir = np.array([0,nOfNodes-1]); 
nodesUnk = np.setdiff1d(np.arange(nOfNodes),nodesDir)
valDir = np.zeros((len(nodesDir),1))
dtValDir = np.zeros((len(nodesDir),1))

# System reduction 
A_red = A[nodesUnk,:][:,nodesUnk]
M_red = ML[nodesUnk,:][:,nodesUnk]
f_red = f[nodesUnk,:]-A[nodesUnk,:][:,nodesDir]@valDir-ML[nodesUnk,:][:,nodesDir]@dtValDir
M_red_inv = np.diag(1/np.diag(M_red))   # Inverse of the (diagonal) lumped mass matrix

# Euler explicit with lumping
timeStep = 1e-3
timeIterations = round(Tf/timeStep+1); timeStep = Tf/(timeIterations-1)
timeVec = np.linspace(0,Tf,timeIterations); 
print('Time step =',timeStep)
print('Time iterations',timeIterations)
print('Euler explicit: nu*At/h^2=', nu*timeStep*nOfElements**2)
print('Courant number = ',a*timeStep*nOfElements)

# Allocation of the solution at each time-step
u_SolExp = np.zeros((nOfNodes,timeIterations))
# Initial condition
inCond = initial_Cond(X); inCond.shape = (nOfNodes)
u_SolExp[:,0] = inCond
for k in np.arange(timeIterations-1):
    tk = timeVec[k]
    tk1 = timeVec[k+1]
    aux1 = -A_red@u_SolExp[1:nOfNodes-1,k]; aux1.shape = (nOfNodes-2,1)
    f_2 = aux1 + f_red
    aux = M_red_inv@f_2; aux.shape = nOfNodes-2
    u_SolExp[1:nOfNodes-1,k+1] = u_SolExp[1:nOfNodes-1,k] + timeStep*aux

num = 10
for l in np.arange(round(timeIterations/num)):
    plt.plot(X,u_SolExp[:,num*l],'-')
plt.show()

plt.imshow(u_SolExp ,aspect='auto', cmap='viridis')
plt.colorbar()
plt.title('Euler Explicit', fontsize=14, pad=12)
plt.show()