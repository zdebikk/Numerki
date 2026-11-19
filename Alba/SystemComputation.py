import numpy as np
from AnalyticalInfo import *

def computeSystem_HeatEqn1D(X,T):
    nOfNodes = X.shape[0]
    nOfElements = T.shape[0]; nOfElementNodes = T.shape[1]
    K=np.zeros((nOfNodes,nOfNodes)) #full matrix, sparse storage in 2D...
    M=np.zeros((nOfNodes,nOfNodes))
    f=np.zeros((nOfNodes,1))
    #Loop in elements for matrix computation
    for e in np.arange(nOfElements):
        he = X[e+1]-X[e]
        #Elemental matrix for 1D linear element
        Ke = np.array([[1,-1],[-1,1]])*(1/he)
        Me = np.array([[2,1],[1,2]])*(he/6)
        #Matrix assembly
        for i in np.arange(nOfElementNodes):
            for j in np.arange(nOfElementNodes):
                K[T[e,i],T[e,j]]=K[T[e,i],T[e,j]]+Ke[i,j]
                M[T[e,i],T[e,j]]=M[T[e,i],T[e,j]]+Me[i,j]  
        MLumped = np.zeros((nOfNodes,nOfNodes))
        for i in np.arange(nOfNodes):
            MLumped[i,i] = sum(M[i,:]) 
    return K,M,MLumped,f



# copied from Sergi/SystemComputation.py
def applyIsoparametricTransformation(N_ip,Nxi_ip,Neta_ip,Xe,w_ip):
    J = np.array([ [ Nxi_ip@Xe[:,0], Nxi_ip@Xe[:,1]], [Neta_ip@Xe[:,0], Neta_ip@Xe[:,1]]])
    w_ip = w_ip*np.linalg.det(J)
    grad_ref = np.vstack((Nxi_ip, Neta_ip)) 
    grad = np.linalg.solve(J, grad_ref)
    Nx_ip = grad[0,:] 
    Ny_ip = grad[1,:]
    xy_ip = N_ip@Xe
    return Nx_ip, Ny_ip, xy_ip, w_ip


# written
def elementMatrices_HeatEqn2D(Xe, refElement):
    nOfElementNodes = refElement.nOfElementNodes
    nIP = refElement.nIP
    wIP = refElement.integrationWeights
    N = refElement.N
    Nxi = refElement.Nxi
    Neta = refElement.Neta

    Ke = np.zeros((nOfElementNodes, nOfElementNodes))
    Me = np.zeros((nOfElementNodes, nOfElementNodes))
    fe = np.zeros(nOfElementNodes)

    for ip in np.arange(nIP):
        N_ip = N[ip, :]
        Nx_ip, Ny_ip, xy_ip, w_ip = applyIsoparametricTransformation(
            N_ip, Nxi[ip, :], Neta[ip, :], Xe, wIP[ip]
        )
        Ke = Ke + (np.outer(Nx_ip, Nx_ip) + np.outer(Ny_ip, Ny_ip)) * w_ip
        Me = Me + np.outer(N_ip, N_ip) * w_ip

    return Ke, Me, fe


def computeSystem_HeatEqn2D(X, T, refElt):
    nOfNodes = X.shape[0]
    nOfElements = T.shape[0]
    K = np.zeros((nOfNodes, nOfNodes))
    M = np.zeros((nOfNodes, nOfNodes))
    f = np.zeros((nOfNodes, 1))

    for e in np.arange(nOfElements):
        Te = T[e, :]
        Xe = X[Te, :]
        Ke, Me, fe = elementMatrices_HeatEqn2D(Xe, refElt)
        for i in np.arange(len(Te)):
            f[Te[i]] = f[Te[i]] + fe[i]
            for j in np.arange(len(Te)):
                K[Te[i], Te[j]] = K[Te[i], Te[j]] + Ke[i, j]
                M[Te[i], Te[j]] = M[Te[i], Te[j]] + Me[i, j]
    MLumped = np.diag(np.sum(M, axis=1))

    return K, M, MLumped, f