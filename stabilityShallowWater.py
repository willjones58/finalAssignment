###############################################################################
# Date Revised: 17 Dec 2026
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>
# Description: Test the stability of shallow water schemes with varying Courant
# numbers.
###############################################################################
import matplotlib.pyplot as plt
import numpy as np
from helpersShallowWater import l2error


def stabilityShallowWater(uInit, hInit, schemes, outFile_h, outFile_u, nt,
                          nx=40, g=10, H=10e3, endTime=8e6/np.sqrt(10e4),
                          xLim = [0,8e6], yLimH = [None,None],
                          yLimU = [None,None]):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Evaluates the l2 error of multiple shallow water schemes for varying
    Courant numbers by varying nt, with nx constant
    Parameters:
        nx (int): The numbers of points in space.
        uInit (callable): Function to set the initial velocity conditions.
        hInit (callable): Function to set the initial water depth conditions.
        schemes (callable): Schemes to evaluate.
        nt (1darray): An array containing the different numbers of time steps.
        g (float): The gravitational acceleration
        H (float): The undisturbed water depth
        endTime (float) : The final time
        outFile (string): The name of the output file.
        xLim (tuple): The minimum (xLim[0]) and maximim (xLim[1]) x-values of
                      the domain. xLim[1] is not part of the domain
                      when periodic
        yLim (tuple): The minimum (yLim[0]) and maximum (yLim[1]) y values of
                      the graph. If [None,None] is specified then default
                      limits are used.
    Returns:
        None
    '''
    
    # Colours for each line
    cols = ['#D55E00', '#56B4E9', '#009E73', '#CC79A7',
            '#E69F00', "#F0E442", '#0072B2']
    
    # derived parameters
    L = xLim[1] - xLim[0]
    dx = L/nx
    dt = endTime/nt
    x = np.linspace(xLim[0], xLim[1], nx, endpoint=False)
    xStaggered = x + 0.5*dx    

    c = np.sqrt(g*H)*dt/dx # Courant numbers for gravity waves
    
    # Characteristic velocity scale
    uScale = np.sqrt(g/H)*np.max(np.abs(hInit(x)))
         
    # Figures for h and u
    plt.figure(1, clear = True)
    plt.figure(2, clear = True)
    
    for i, (scheme, staggered) in enumerate(schemes):
        # Set up an array to store the l2 erorrs for each nt
        errors_h = np.zeros(len(nt))
        errors_u = np.zeros(len(nt))
        
        # Select the appropriate velocity coordinates
        if staggered:
            uXValues = xStaggered
        else:
            uXValues = x

        # Evaluate the numerical scheme for each value of nt
        for j in range(len(nt)):
            
            # compute the solution for the current scheme and courant number
            hFinal, uFinal = scheme(uInit, hInit, nx, nt[j], g, H,
                                        endTime, xLim)
            
            # Calculate the error for this courant number and store it in the
            # errors array
            errors_h[j] = l2error(hFinal, hInit(x))
            
            uExact = uInit(uXValues)
            errors_u[j] = (np.sqrt(np.mean((uFinal-uExact)**2))/uScale)
                
        plt.figure(1)
        plt.semilogy(c, errors_h, cols[i], label = scheme.__name__)
        plt.figure(2)
        plt.semilogy(c, errors_u, cols[i], label = scheme.__name__)

    plt.figure(1)
    plt.ylim(yLimH)
    plt.xlabel(r'$c$')
    plt.ylabel(r'$\ell_2 (h)$')
    plt.grid(which='both')
    plt.legend()
    plt.savefig("plots/"+outFile_h, bbox_inches='tight')
    
    plt.figure(2)
    plt.ylim(yLimU)
    plt.xlabel(r'$c$')
    plt.ylabel(r'$\ell_2 (u)$')
    plt.grid(which='both')
    plt.legend()
    plt.savefig("plots/"+outFile_u,  bbox_inches='tight')