# Helper functions for testing shallow water schemes.
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>

import numpy as np

def cosBell(x, L):
    '''
    Returns 
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Parameters:
        x (1darray): The x-locations for calculating the cosine
                     bell
        L (float): The length of the domain
    Returns:
        h : 1darray.
    '''
    return np.where((x >= L/3) & (x <= 2*L/3),
                    0.5*(1 - np.cos(6*np.pi*(x - L/3)/L)), 0.)

def initialRichardson(x):
    "cosBell initial conditions with L=8x10^6"
    return cosBell(x, 8e6)

def initialCos(x):
    "initial conditions with one fourier mode"
    return np.cos(2*np.pi*x/8e6)

def l2error(h, hA):
    '''
    Returns the l2 error norm of h in comparison to exact solution hA.
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Parameters:
        h (1darray): The numerical solution
        hA (1darray): The analytic solution
    Returns
        l2 (float): The l2 error norm
    '''
    hError = h - hA
    l2 = np.sqrt(np.sum(hError**2)/np.sum(hA**2))
    return l2

def initialVelocity(x):
    "zero initial velocity"
    return np.zeros_like(x)