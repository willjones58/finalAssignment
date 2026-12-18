###############################################################################
# Date Revised: 17 Dec 2026
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>
# Description: Tests the order of convergence of shallow water schemes
###############################################################################
import matplotlib.pyplot as plt
import numpy as np
from helpersShallowWater import l2error

def orderOfConvergence(uInit, hInit, schemes, outFile, nx, ntFactor = 2,
                       g=10, H=10e3, endTime=8e6/np.sqrt(10e4),
                          xLim = [0,8e6]):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Plots the orders of convergence of shallow water schemes using 
    periodic boundaries
        uInit (callable): Function to set the initial velocity conditions.
        hInit (callable): Function to set the initial water depth conditions.
        schemes (callable): Schemes to evaluate.
        nx (1darray): An array containing the different numbers of spatial
                        points.
        ntFactor (1darray): nt = ntFactor*nx so that the Courant number
                            is fixed.
        g (float): The gravitational acceleration
        H (float): The undisturbed water depth
        endTime (float) : The final time
        outFile (string): The name of the output file.
        xLim (tuple): The minimum (xLim[0]) and maximim (xLim[1]) x-values of
                      the domain. xLim[1] is not part of the domain when
                      periodic
    Returns:
        None
    '''
    # Colours for each line
    cols = ['#D55E00', '#56B4E9', '#009E73', '#CC79A7',
            '#E69F00', "#F0E442", '#0072B2']

    # Set nt = k*nx so that the Courant number is fixed.
    nt = ntFactor*nx

    # derived parameters
    L = xLim[1] - xLim[0]
    dx = L/nx
        
    # Gravity-wave Courant number. Since nt = nt_factor*nx, nx cancels.
    c = np.sqrt(g*H)*endTime/(ntFactor*L)
    
    #set up figure
    plt.figure()

    # iterate through the schemes
    for i, (scheme, staggered) in enumerate(schemes):
        
        # Set up an array to store the l2 erorrs for each value of dx
        errors_h = np.zeros(len(nx))
        
        # Copmute the l2 error for each resolution
        for j in range(len(nx)):
            
            # Values of x for the current resolution
            x = np.linspace(xLim[0], xLim[1], nx[j], endpoint=False)

            # compute the solution for the current scheme and courant number
            hFinal, uFinal = scheme(uInit, hInit, nx[j], nt[j], g, H,
                                        endTime, xLim)
            
            # Calculate the error in H for this resolution and store 
            # it in the errors_h array
            errors_h[j] = l2error(hFinal, hInit(x))
        
        # Plot the errors for this scheme against dx
        plt.loglog(dx, errors_h, 'o-', c = cols[i],
                   linewidth=1.25, markersize=2,
                   label = scheme.__name__)

    #plot a line of reference for second order convergence
    plt.loglog(dx,(1e-12)*dx**2, '--', linewidth = 1, c = "#414141",
            label = r'$\ell_2 = \mathcal{O}(\Delta x^2)$')

    plt.grid(which = "both")
    plt.xlabel(r'$\Delta x$')
    plt.ylabel(r'$\ell_2$')
    plt.legend()
    plt.savefig("plots/"+outFile)

