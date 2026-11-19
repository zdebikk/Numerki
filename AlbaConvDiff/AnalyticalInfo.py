import numpy as np
def exactSol(x, a, nu):
    return (1/a)*(x - (np.exp(-a*(1-x)/nu) - np.exp(-a/nu))/(1 - np.exp(-a/nu)))
def initial_Cond(x):
     return np.exp(-100*((x-0.4)**2))