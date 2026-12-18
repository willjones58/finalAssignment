###############################################################################
# Date Revised: 17 Dec 2026
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>
# Description: Snapshot of shallow water schemes
###############################################################################
import matplotlib.pyplot as plt
import numpy as np

def snapshotShallowWater(uInit, hInit, schemes, outFile_h, outFile_u,
                           nx=40, nt=5, g=10, H=10e3,
                           endTime=8e6/np.sqrt(10e4),
                           xLim=[0, 8e6], yLim=[None, None]):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Compares snapshots of results of shallow water schemes using periodic
    boundaries
    Parameters:
        nx (int): The number of points in space
        uInit (callable): Function to set the initial velocity conditions.
        hInit (callable): Function to set the initial water depth conditions.
        schemes (list): List of functions to evaluate the schemes.
        nt (int): The number of time steps.
        g (float): The gravitational acceleration
        H (float): The undisturbed water depth
        endTime (float) : The final time
        xLim (tuple): The minimum (xLim[0]) and maximim (xLim[1]) x-values 
                      of the domain. xLim[1] is not part of the domain when
                      periodic
        yLim (tuple): The minimum (yLim[0]) and maximum (yLim[1]) y values of
                      the graph. If [None,None] is specified then default 
                      limits are used.
    Returns:
        None.
    '''
    # Colours for each line
    cols = ['#D55E00', '#56B4E9', '#009E73', '#CC79A7',
            '#E69F00', "#F0E442", '#0072B2']
    
    # derived parameters
    L = xLim[1] - xLim[0]
    dx = L/nx
    
    # points in space
    x = np.linspace(xLim[0], xLim[1], nx, endpoint=False)
    # for schemes that return the velocity on a staggered grid
    # we compute the staggered points in space
    xStaggered = x + 0.5*dx    
    
    # Figure 1: Water depth (h)
    plt.figure(1, clear = True)
    plt.plot(x, hInit(x), 'k', label="Analytic", linewidth=2)

    # Figure 2: Velocity (u)
    plt.figure(2, clear = True)
    plt.plot(x, uInit(x), 'k', label="Analytic", linewidth=2)

    # Iterate over the schemes and their staggered indicator
    for i, (scheme, staggered) in enumerate(schemes):
        
        # Compute the solution for each scheme
        hFinal, uFinal = scheme(uInit, hInit, nx, nt,
                                    g, H, endTime, xLim)
        
        # plot the solution for h
        plt.figure(1)
        plt.plot(x, hFinal, cols[i], label = scheme.__name__)
        
        # Select the appropriate velocity coordinates
        if staggered:
            # if uFinal is on a staggered grid
            # the x coordinates take the appropriate position
            uXValues = xStaggered
        else:
            # otherwise centered x coordinates
            uXValues = x
        
        # plot the solution for u against the appropriate x values
        plt.figure(2)
        plt.plot(uXValues, uFinal, cols[i], label = scheme.__name__)
        
    plt.figure(1)
    plt.xlim(xLim)
    plt.ylim(yLim)
    plt.xlabel('x')
    plt.ylabel('h')
    plt.legend()
    plt.savefig("plots/"+outFile_h, bbox_inches='tight')

    plt.figure(2)
    plt.xlim(xLim)
    plt.xlabel('x')
    plt.ylabel('u')
    plt.legend()
    plt.savefig("plots/"+outFile_u, bbox_inches='tight')