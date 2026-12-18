# Numerical schemes for solving the 1D shallow-water equations, after 1 time step.
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>

import numpy as np
import scipy.linalg as la

def FBCoLocatedUpdate(hLevels, uLevels, dt, dx, H = 10e3, g = 10):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Solves the shallow water equation using an explicit co-located method, 
    for one time step. hLevels and uLevels are updated. Nothing is returned.
    Parameters:
        hLevels ([1darray]): A list length one containing a 1darray which is
                         the latest value of h, to be updated.
        uLevels ([1darray]): A list length one containing a 1darray which is
                         the latest value of u, to be updated.
        H (float): Undisturbed water depth
        g (float): Acceleration due to gravity
        dt (float): The size of the time step
        dx (float): The distance between grid points
    Returns:
        None
    '''
    # add another time level to the list, copying from the most recent
    hLevels.append(hLevels[-1].copy())
    uLevels.append(uLevels[-1].copy())
    
    # Labels for h and u at time levels n and n+1
    hOld = hLevels[0]
    hNew = hLevels[1]
    uOld = uLevels[0]
    uNew = uLevels[1]
    
    # courant numbers associted with H and g
    cH = H*dt/dx
    cg = g*dt/dx
    
    # Update h first for all points
    nx = len(hOld)
    for i in range(nx):
        #update for the FB colocated scheme
        hNew[i] = hOld[i] - 0.5*cH*(uOld[(i+1)%nx] - uOld[(i-1)%nx])
        
    # Now, update u using the new values of h
    for i in range(nx):
        #update for the FB colocated scheme for u
        uNew[i] = uOld[i] - 0.5*cg*(hNew[(i+1)%nx] - hNew[(i-1)%nx])  
    
    # Remove the old values of h and u
    hLevels.pop(0)
    uLevels.pop(0)
    return None

def FBStaggeredUpdate(hLevels, uLevelsShift, dt, dx, H = 10e3, g = 10):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Solves the shallow water equation using an explicit method on a staggered
    grid, for one time step. hLevels and uLevelsShift are updated. Nothing is 
    returned. The uLevelsShift array contains the values of u at the staggered
    grid points, so the values uOld[i], uNew[i] etc. in python correspond to 
    u_{i+1/2} in the equations.
    Parameters:
        hLevels ([1darray]): A list length one containing a 1darray which is
                         the latest value of h, to be updated.
        uLevelsShift ([1darray]): A list length one containing a 1darray which
                         contain the latest values of u_{i+1/2}, to be updated.
        H (float): Undisturbed water depth
        g (float): Acceleration due to gravity
        dt (float): The size of the time step
        dx (float): The distance between grid points
    Returns:
        None
    '''
    # add another time level to the list, copying from the most recent
    hLevels.append(hLevels[-1].copy())
    uLevelsShift.append(uLevelsShift[-1].copy())
    
    # Labels for h and u at time levels n and n+1
    hOld = hLevels[0]
    hNew = hLevels[1]
    uOld = uLevelsShift[0]
    uNew = uLevelsShift[1]
    
    cH = H*dt/dx
    cg = g*dt/dx
    
    # Update h first for all points
    nx = len(hOld)
    for i in range(nx):
        # Here uOld[i] represents u_{i+1/2} and 
        # uOld[(i-1)%nx] represents u_{i-1/2}
        # Update for FB scheme
        hNew[i] = hOld[i] - cH*(uOld[i] - uOld[(i-1)%nx])
        
    # Now, update u using the new values of h
    for i in range(nx):
        # Here uNew[i]/uOld[i] represent u_{i+1/2}
        # Update for FB scheme
        uNew[i] = uOld[i] - cg*(hNew[(i+1)%nx] - hNew[i])
    
    # Remove the old values of h and u
    hLevels.pop(0)
    uLevelsShift.pop(0)
    return None

def implicitStaggeredUpdate(hLevels, uLevelsShift, dt, dx, lu, piv,
                        H = 10e3, g = 10, alpha = 0.5):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Solves the shallow water equation using a semi-implicit method on a 
    staggered grid, the implicit scheme for one time step. hLevels and 
    uLevelsShift are updated. Nothing is returned. The uLevelsShift 
    array contains the values of u at the staggered grid points, so the 
    values uOld[i], uNew[i] etc. in python correspond to u_{i+1/2} in 
    the equations.
    Parameters:
        hLevels ([1darray]): A list length one containing a 1darray which is
                         the latest value of h, to be updated.
        uLevelsShift ([1darray]): A list length one containing a 1darray 
                         which contain the latest values of u_{i+1/2}, to be 
                         updated.
        H (float): Undisturbed water depth
        g (float): Acceleration due to gravity
        dt (float): The size of the time step
        dx (float): The distance between grid points
        lu (ndarray): The LU factorization of the implicit matrix
        piv (ndarray): The pivot indices for the LU factorisation
        alpha (float): The implicit parameter, 0 <= alpha <= 1. 
                        If alpha = 0 then the scheme is explicit,
                        if alpha = 1 then the scheme is fully implicit.
    Returns:
        None
    '''
    
    # add another time level to the list, copying from the most recent
    hLevels.append(hLevels[-1].copy())
    uLevelsShift.append(uLevelsShift[-1].copy())
    
    # Labels for h and u at time levels n and n+1
    hOld = hLevels[0]
    hNew = hLevels[1]
    uOld = uLevelsShift[0]
    uNew = uLevelsShift[1]
    
    # Explicit part of u
    uExplicit = uOld - (1-alpha)*dt*g/dx*(np.roll(hOld,-1) - hOld)

    # RHS of matrix equation
    hRHS = hOld - dt*H/dx*((1-alpha)*(uOld - np.roll(uOld,1)) + 
                            alpha*(uExplicit - np.roll(uExplicit,1)))

    
    # Update h, solving the eliptic equation using LU factorisation
    hNew[:] = la.lu_solve((lu, piv), hRHS)

    # Back substitution to update u
    uNew[:] = uExplicit - alpha*dt*g/dx*(np.roll(hNew,-1) - hNew)
    
    # Remove the old values of h and u
    hLevels.pop(0)
    uLevelsShift.pop(0)
    return None