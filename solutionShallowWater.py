###############################################################################
# Date Revised: 17 Dec 2026
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>
# Description: Numerical schemes for solving the 1D shallow-water equations
###############################################################################
import numpy as np
from schemesShallowWater import FBCoLocatedUpdate, FBStaggeredUpdate, implicitStaggeredUpdate
import scipy.linalg as la

def solutionExplicit(uInit, hInit, scheme, nx=40, nt=5, g=10, H=10e3,
                         endTime=8e6/np.sqrt(10e4), xLim=[0,8e6], staggered = True):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Solves the explicit shallow water schemes using periodic boundaries 
    after a specified number of time steps. The final values of h and u 
    are returned.
    Parameters:
        nx (int): The number of points in space
        uInit (callable): Function to set the initial velocity conditions.
        hInit (callable): Function to set the initial water depth conditions.
        scheme (callable): Function to evaluate the scheme.
        nt (int): The number of time steps.
        g (float): The gravitational acceleration
        H (float): The undisturbed water depth
        endTime (float) : The final time
        xLim (tuple): The minimum (xLim[0]) and maximim (xLim[1]) x-values of
                      the domain. xLim[1] is not part of the domain when periodic
        staggered (bool): If staggered == True then the u array is for the 
                          staggered grid points u_{i+1/2}, otherwise it is for 
                          the centered grid points u_i.
    Returns:
        The final values of h and u, as 1darrays. 
    '''
    # Derived parameters
    L = xLim[1] - xLim[0]
    dx = L/nx
    x = np.linspace(xLim[0], xLim[1], nx, endpoint=False)
    dt = endTime/nt
    
    c = np.sqrt(g*H)*dt/dx # Courant number for gravity waves, sqrt(gH)*dt/dx

    # Set the initial conditions
    h0 = hInit(x)
    
    # Set intial velocity depending on whether u is stored on a staggered grid
    # or not
    if staggered == True:
        u0 = uInit(x+0.5*dx)
    else:
        u0 = uInit(x)

    # The solutions to u and h are stored as a list of arrays at different 
    # time steps, uLevels and hLevels. Initially just the initial conditions.
    # The latest time level arrays are always uLevels[-1] and hLevels[-1]
    hLevels = [h0.copy()]
    uLevels = [u0.copy()]
    
    # Update the solution at each time step
    for n in range(nt):
        # Compute the one time step update
        scheme(hLevels, uLevels, dt, dx, H=H, g=g)
    
    return hLevels[-1], uLevels[-1]

def FBStaggered(uInit, hInit, nx=40, nt=5, g=10, H=10e3,
                         endTime=21600*5, xLim=[0,8e6]):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Solves the shallow water equation for the forward-backward scheme on a 
    staggered grid.
    '''
    return solutionExplicit(uInit, hInit, FBStaggeredUpdate, nx, nt, g, H,
                            endTime, xLim, staggered = True)
    
def FBCoLocated(uInit, hInit, nx=40, nt=5, g=10, H=10e3,
                         endTime=21600*5, xLim=[0,8e6]):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Solves the shallow water equation for the forward-backward scheme on a 
    co-located.
    '''
    return solutionExplicit(uInit, hInit, FBCoLocatedUpdate, nx, nt, g, H,
                            endTime, xLim, staggered = False)

def solutionImplicit(uInit, hInit, nx=40, nt=5, g=10, H=10e3,
                         endTime=21600*5, xLim=[0,8e6], alpha = 0.5):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Solves the implicit shallow water schemes using periodic boundaries
    on a staggered grid after a specified number of time steps. The final
    values of h and u are returned.
    Parameters:
        nx (int): The number of points in space
        uInit (callable): Function to set the initial velocity conditions.
        hInit (callable): Function to set the initial water depth conditions.
        scheme (callable): Function to evaluate the scheme.
        nt (int): The number of time steps.
        g (float): The gravitational acceleration
        H (float): The undisturbed water depth
        endTime (float) : The final time
        xLim (tuple): The minimum (xLim[0]) and maximim (xLim[1]) x-values
                      of the domain. xLim[1] is not part of the domain when
                      periodic
        alpha (float): The implicitness parameter, 0 <= alpha <= 1.
        If alpha = 0 then the scheme is explicit, if alpha = 1 then the 
        scheme is fully implicit, and if alpha = 0.5 then the scheme is 
        Crank-Nicolson.
    Returns:
        The final values of h and u, as 1darrays.
    '''
    # Derived parameters
    L = xLim[1] - xLim[0]
    dx = L/nx
    x = np.linspace(xLim[0], xLim[1], nx, endpoint=False)
    dt = endTime/nt
    c = np.sqrt(g*H)*dt/dx # Courant number for gravity waves, dt*u/dx
    
    # Set the initial conditions
    h0 = hInit(x)
    u0Shift = uInit(x+0.5*dx) #staggered grid points for u
    
    # The solution, phi, is stored as a list of arrays at different time
    # steps, phiLevels. Initially just the initial conditions. The latest
    # time level array is always phiLevels[-1]. Note that u is stored on
    # a staggered grid.
    hLevels = [h0.copy()]
    uLevelsShift = [u0Shift.copy()]
    
    # Implicit matrix for the chosen alpha value
    M = ((1 + 2*(alpha*c)**2) * np.eye(nx) 
             - ((alpha*c)**2) * np.eye(nx, k=1) 
             - ((alpha*c)**2) * np.eye(nx, k=-1))

    # periodic boundary conditions
    M[0, -1] = -(alpha*c)**2
    M[-1, 0] = -(alpha*c)**2
    
    # LU factorisation
    lu, piv = la.lu_factor(M)
    
    # Update the values of hLevels and uLevelsShift at each time step
    for n in range(nt):
        # One-step scheme update
        implicitStaggeredUpdate(hLevels, uLevelsShift,
                                dt, dx, lu, piv, H, g, alpha)
    
    return hLevels[-1], uLevelsShift[-1]

def CrankNicolson(uInit, hInit, nx=40, nt=5, g=10, H=10e3,
                          endTime=21600*5, xLim=[0,8e6]):
    '''
    Cranks-Nicolson scheme for the shallow water equations
    on a staggered grid.
    '''
    return solutionImplicit(uInit, hInit, nx, nt, g, H,
                         endTime, xLim, alpha = 0.5)