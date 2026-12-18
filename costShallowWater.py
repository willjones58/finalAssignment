###############################################################################
# Date Revised: 17 Dec 2026
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>
# Description: Test the computational cost of shallow water schemes with
# varying Courant numbers.
###############################################################################
import time
import matplotlib.pyplot as plt
import numpy as np

def costShallowWater(uInit, hInit, schemes, outFile,
                                nt, nx=40, g=10, H=10e3,
                                endTime=8e6/np.sqrt(10e4),
                                xLim=[0,8e6], repeats=5):
    '''
    Author: William Jones <w.j.jones@pgr.reading.ac.uk>
    Plots the computational costs against the Courant numbers with the time
    step varying for shallow water schemes using periodic boundaries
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
                      the domain. xLim[1] is not part of the domain when 
                      periodic
        repeats (int): The number of times to repeat the computation for each
                       Courant number. The median time is used for plotting.
    Returns:
        None
    '''
    # set up colours for each line
    cols = ['#D55E00', '#56B4E9', '#009E73', '#CC79A7',
            '#E69F00', "#F0E442", '#0072B2']

    # Derived parameters
    L = xLim[1] - xLim[0]
    dx = L/nx
    dt = endTime/nt

    # Gravity-wave Courant numbers
    c = np.sqrt(g*H)*dt/dx

    #start the figure
    plt.figure()

    # iterate through the schemes
    for i, (scheme, staggered) in enumerate(schemes):

        # set up an array to store the computation times for
        # each nt and each repeat
        costs = np.zeros((len(nt), repeats))

        # iterate through the different numbers of time steps
        for j in range(len(nt)):
            
            #iterate through the repeats and store the computation
            # time for each
            for r in range(repeats):
                
                # time one full run
                start = time.perf_counter()

                hFinal, uFinal = scheme(
                    uInit, hInit, nx, nt[j], g, H,
                    endTime, xLim
                )

                # store the elapsed time
                costs[j,r] = time.perf_counter() - start

        # Median execution time
        medianCost = np.median(costs, axis=1)

        # plot the median cost against courant number for this
        # scheme
        plt.semilogy(c, medianCost, cols[i], label=scheme.__name__)

    plt.xlabel('c')
    plt.ylabel('Computation time (seconds)')
    plt.legend()
    plt.savefig("plots/"+outFile, bbox_inches='tight')