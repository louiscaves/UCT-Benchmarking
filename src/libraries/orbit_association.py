# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 08:50:35 2025

@author: Gabriel Lundin
"""

import pandas as pd
import numpy as np
import time
from scipy.optimize import linear_sum_assignment

def orbit_association(truth, est, propagator):
    """
    Associates a list of candidate state vectors with a list of reference ones via linear sum assignment.
    This is globally optimized, so the lowest possible error assignments are performed for all candidates.
    
    Args:
        truth (Pandas DataFrame): A dataframe of reference state vectors containing a "satNo" field. 
        est (Pandas DataFrame): A dataframe of candidate state vectors.
        propagator (function): An orbit propagator to propagate state vectors.
            Inputs: 6D state, 6x6 cov matrix, initial time, final time, satellite parameters (list of [mass,area,dragCoeff,solarRadPresCoeff])
            Outputs: 6D state, 6x6 cov matrix
        
    Returns:
        associated_states (Pandas DataFrame): The associated states from "est" with a filled "satNo" field 
                                              and an "error" field with the error between it and its associated state.
        results (dict): A dict containing information on the association process.
        bogus_states (Pandas DataFrame): If there are more candidate states than reference states, this contains 
                                         the non-associated states. If there are equal or more reference states, this is empty. 
    """

    # Start timer
    start_time = time.perf_counter()

    # Number of states
    n_est = len(est)
    n_truth = len(truth)

    # Initialize results dictionary
    results = {"Expected State Count": n_truth}

    # State vector columns
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']

    # Convert to arrays for computation speed
    est_epochs = pd.to_datetime(est['epoch'].values)
    est_states = est[state_cols].values

    truth_epochs = pd.to_datetime(truth['epoch'].values)
    truth_states = truth[state_cols].values
    truth_covs = truth['cov_matrix'].values
    truth_satnos = truth['satNo'].values

    # Satellite physical parameters
    mass  = truth['mass'].values
    area  = truth['crossSection'].values
    drag  = truth['dragCoeff'].values
    solar = truth['solarRadPressCoeff'].values

    # Initialize cost matrix for assignment [n_est x n_truth]
    cost_matrix = np.zeros((n_est, n_truth))

    # Loop through each reference object
    for j in range(n_truth):
        t_state = truth_states[j]
        t_cov   = truth_covs[j]
        t_epoch = truth_epochs[j]

        # Satellite parameters to be passed into the propagator
        satPars = [mass[j], area[j], drag[j], solar[j]]

        # Attempt propagation of reference state to all candidate epochs
        try:
            propagated_states = np.array([
                propagator(t_state, t_cov, t_epoch, e, 0, satPars) for e in est_epochs
            ])
        except:
            print(j)
            continue

        # Compute Euclidean error between candidate and propagated reference states
        deltas = est_states - propagated_states
        errors = np.linalg.norm(deltas, axis=1)

        # Fill column j of cost matrix with errors relative to reference object j
        cost_matrix[:, j] = errors

    # Solve assignment problem using the Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Prepare associated and bogus (unmatched) output dataframes
    associated_states = []
    bogus_states = []

    matched_indices = set(row_ind)

    for i in range(n_est):
        e_row = est.iloc[i].copy()

        if i in matched_indices:
            # Matched with reference state
            j = col_ind[np.where(row_ind == i)[0][0]]
            e_row['satNo'] = truth_satnos[j]
            e_row['mass'] = mass[j]
            e_row['crossSection'] = area[j]
            e_row['dragCoeff'] = drag[j]
            e_row['solarRadPressCoeff'] = solar[j]
            e_row['error'] = cost_matrix[i, j]
            e_row['uct']   = False
            associated_states.append(e_row)
        else:
            # No associated reference state
            e_row['uct'] = True
            bogus_states.append(e_row)

    # Convert result lists to DataFrames
    associated_states = pd.DataFrame(associated_states)
    bogus_states = pd.DataFrame(bogus_states)

    # Populate results dictionary
    results['Associated State Count']     = len(associated_states)
    results['Non-Associated State Count'] = len(bogus_states)
    results['Undiscovered Truth States']  = n_truth - len(associated_states)
    results['Time Elapsed']               = time.perf_counter() - start_time

    return associated_states, results, bogus_states
