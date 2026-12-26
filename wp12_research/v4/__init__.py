"""A V4: neural generative degradation dynamics (Project14_A_V4_Neural_Generative_Degradation_Dynamics.md, parts I to IV).

V3.1 stays as it is and runs under its own configuration; it is the control. V4 replaces what happens between the released readings and the
wear path of a tool, and nothing else: the visible prefix, the queries, the sealed records and the scorer are those of V3.1.

    history      eligible graph contexts before (h-) and after (h+) every release group
    state        what a particle is, how it starts, and what is fixed for one life
    dynamics     drift, diffusion, rate, regimes: one step from the left state
    memory       the 32 coordinates that remember; the V3.2 bridge; the causal neural CDE of the proposal
    increments   three positive laws of the wear increment: A4.1 Gamma, A4.2 flow, A4.3 rate with jumps
    splines      monotone rational-quadratic maps with exact inverse and Jacobian
    posterior    the learned proposal and its exact density
    emissions    the joint law of one release group
    filter       weighted particles, resampling, checkpoints and replay
    paths        future wear, first passage and the matched-anchor comparison
    objectives   every loss of II.6
    alternatives regime experts, flow matching, diffusion and direct survival, the rivals

Exposure is in ks inside and in s outside. Wear is in um. Networks run in single precision; wear, densities and weights in double.
"""

VERSION = "4"
