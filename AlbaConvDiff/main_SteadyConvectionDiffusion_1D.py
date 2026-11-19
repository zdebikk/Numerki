import numpy as np
from scipy.sparse import diags
import matplotlib.pyplot as plt
from MeshingFunctions import *
from ReferenceElement import *
from SystemComputation import *
from AnalyticalInfo import *

## Solution of the 1D convection-diffusion equation au_x-nu*u_xx = 1 in (0,1)
nu = 1e-1 # Diffusivity
a  = 1    # Convection velocity 
s  = 1    # source term

#-------------------------------------------------------------------------------------------------------
# Reference element definition
degree=1
refElement=defineRefElement1D(degree)

# Computational mesh
domain = np.array([0,1])
nOfElements=10
h = 1/nOfElements
X,T=uniform1dMesh(domain[0],domain[1],nOfElements,degree)
print('Pe =',a*h/(2*nu))
nOfNodes = X.shape[0]

# System assembly
[C,K,_,f] = computeSystem_ConvectionDiffusion(X,T)
f = s*f; A = a*C+nu*K

#Homogeneous Dirichlet boundary conditions at both ends
nodesDir = np.array([0,nOfNodes-1]); 
nodesUnk = np.setdiff1d(np.arange(nOfNodes),nodesDir)
valDir = np.zeros((len(nodesDir),1))

# System reduction 
A_red = A[nodesUnk,:][:,nodesUnk]
f_red = f[nodesUnk,:]-A[nodesUnk,:][:,nodesDir]@valDir

# System solution
sol = np.linalg.solve(A_red,f_red)
U = np.zeros((nOfNodes,1))
U[nodesUnk,:] = sol; U[nodesDir,:] = valDir
u_Analytic = exactSol(X,a,nu)
plt.plot(X,U,'o-',label = 'Approximate FE'); plt.plot(X,u_Analytic,'-.',label = 'Analytic')
plt.legend();plt.show()