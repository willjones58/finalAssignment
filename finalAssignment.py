###############################################################################
# Date Revised: 17 Dec 2026
# Author: William Jones <w.j.jones@pgr.reading.ac.uk>
# Description: Produces results for the final assignment
###############################################################################
import os
import numpy as np
from convergenceShallowWater import orderOfConvergence
from costShallowWater import costShallowWater
from snapshotShallowWater import snapshotShallowWater
from solutionShallowWater import FBCoLocated, FBStaggered, CrankNicolson
from helpersShallowWater import initialRichardson, initialVelocity, initialCos
from stabilityShallowWater import stabilityShallowWater

# First make sure that the plots folder exists
if not os.path.exists("plots"):
    os.makedirs("plots")

# Lists of explicit function to solve the shallow water equations, 
# and whether they are staggered or not
schemesBasic = [
    (FBCoLocated, False),
    (FBStaggered, True)
]

# including the implicit Crank-Nicolson scheme
schemesAlt = [
    (FBCoLocated, False),
    (FBStaggered, True),
    (CrankNicolson, True)
]

###############################################################################
# Section 3

# Produce snapshots of the numerical solutions to the shallow water equation
# for the explicit schemes, c = 0.5
snapshotShallowWater(initialVelocity, initialRichardson, schemesBasic,
                        "explicitSnapshot_h.pdf",
                        "explicitSnapshot_u.pdf",
                        nx=40, nt=80, g=10, H=10e3,
                        endTime= 8e6/np.sqrt(10e4),
                        xLim=[0, 8e6])

###############################################################################
# Section 5.1
# Produce snapshots of the numerical solutions to the shallow water equation
# for the implicit schemes compared to implicit schemes, c = 0.5

snapshotShallowWater(initialVelocity, initialRichardson, schemesAlt, 
                        "implicitSnapshot_h.pdf",
                        "implicitSnapshot_u.pdf",
                        nx=40, nt=80, g=10, H=10e3,
                        endTime= 8e6/np.sqrt(10e4),
                        xLim=[0, 8e6])

###############################################################################
# Section 5.2
# Plot the order of convergence of the schemes
# 10 integers that are approximately evenly spaced on the log-scale,
# in the interval [31,251]
nx = np.array([10**(1+0.1*i) for i in range(5,15)], dtype = int)

orderOfConvergence(initialVelocity, initialRichardson, schemesAlt, 
                   "convergence.pdf", nx, ntFactor = 2,
                    g=10, H=10e3, endTime=8e6/np.sqrt(10e4),
                    xLim = [0,8e6])

###############################################################################
# Section 5.3
# Plot the error against c

# Values of nt that give Courant numbers approximately equal to the series 
# (0.1,0.2,...,4.0), ensuring that nt is an integer
nt = np.unique(np.array([40/(0.1*i) for i in range(1,41)], dtype = int))

stabilityShallowWater(initialVelocity, initialRichardson, schemesAlt, 
                          "stabilityError_h.pdf",
                          "stabilityError_u.pdf",
                          nt,
                          nx=40, g=10, H=10e3, endTime=8e6/np.sqrt(10e4),
                          xLim = [0,8e6], yLimH = [1e-2,1], yLimU = [1e-2,1])

# stability for a single fourier mode
stabilityShallowWater(initialVelocity, initialCos, schemesAlt, 
                          "stabilityErrorOneMode_h.pdf",
                          "stabilityErrorOneMode_u.pdf",
                          nt,
                          nx=40, g=10, H=10e3, endTime=8e6/np.sqrt(10e4),
                          xLim = [0,8e6],
                          yLimH = [1e-5,1e-1], yLimU = [1e-3,1])

###############################################################################
# The computational cost of the schemes for varying time steps,
# with a fixed number of spatial points, so that the Courant number varies.
# Repeats each run 20 times and computes the median time taken for each scheme
# and Courant number.

costShallowWater(initialVelocity, initialRichardson, schemesAlt,
                    "computationCost.pdf", nt, nx=40,
                    g=10, H=10e3, endTime=8e6/np.sqrt(10e4),
                    xLim=[0,8e6], repeats=20)

###############################################################################