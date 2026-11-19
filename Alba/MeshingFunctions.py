import numpy as np
import sys

def uniform1dMesh(a,b,nOfElements,degree): 
    X = np.linspace(a,b,nOfElements+1)
    X.shape = (nOfElements+1,1)
    if degree == 1:
        aux=np.arange(0,nOfElements)
        aux.shape=(nOfElements,1)
        T=np.block([aux,aux+1])
    else:
        print('Not implemented element')
        sys.exit()   
                 
    return X,T    



# copied from Sergi/MeshingFunctions.py
def UniformRectangleMesh(dom,nx,ny,refElement): 
    elementType = refElement.type
    degree = refElement.degree
    
    x1 = dom[0]; x2 = dom[1]
    y1 = dom[2]; y2 = dom[3]
    
    npx = degree*nx+1
    npy = degree*ny+1
    npt = npx*npy
    x = np.linspace(x1,x2,npx)
    y = np.linspace(y1,y2,npy)
    x,y = np.meshgrid(x,y)
    x.shape = (npt,1)
    y.shape = (npt,1)
    X = np.block([x,y])

    if degree == 1:
        TInit = np.zeros((nx*ny,4),dtype=int)
        for i in np.arange(ny):
            for j in np.arange(nx):
                ielem = i*nx + j
                inode = i*npx + j
                TInit[ielem,:] = [inode, inode+1, inode+npx+1, inode+npx]
        if elementType == 0:
            T = TInit
        elif elementType == 1:
            T = np.concatenate((TInit[:,[3,0,1]],TInit[:,[3,1,2]]))
    elif degree == 2:
        TInit = np.zeros((nx*ny,9),dtype=int)
        for i in np.arange(ny):
            for j in np.arange(nx):
                ielem = i*nx + j
                inode = 2*i*npx + 2*j
                TInit[ielem,:] = [inode, inode+1, inode+2, inode+npx+2,inode+2*npx+2,inode+2*npx+1,inode+2*npx,inode+npx,inode+npx+1]
        if elementType == 0:
            T = TInit
        elif elementType ==1:
            T = np.concatenate((TInit[:,[0,1,2,3,4,8]],TInit[:,[0,8,4,5,6,7]]))
#            T = np.concatenate((TInit[:,[1,2,3,4,5,9]],TInit[:,[1,9,5,6,7,8]]))
    else:
        print('Not implemented element')
        sys.exit()                    
    return X,T    

