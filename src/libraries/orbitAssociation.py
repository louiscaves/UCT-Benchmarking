# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 08:50:35 2025

@author: Gabriel Lundin
"""

import pandas as pd
import numpy as np
import time
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor, as_completed

def _compute_cost_column(j, truth_state, truth_cov, t_epoch, satPars, est_epochs, est_states, propagator):
    try:
        propagated_states = np.array([
            propagator(truth_state, truth_cov, t_epoch, e, 0, satPars) for e in est_epochs
        ])
        deltas = est_states - propagated_states
        errors = np.linalg.norm(deltas, axis=1)
        return j, errors
    except Exception as e:
        print(f"[ERROR] Propagation failed for truth index {j}: {e}")
        return j, np.full(est_states.shape[0], np.inf)

def orbitAssociation(truth, est, propagator):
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

    # Parallel propagation and cost computation
    with ProcessPoolExecutor() as executor:
        futures = [
            executor.submit(
                _compute_cost_column,
                j,
                truth_states[j],
                truth_covs[j],
                truth_epochs[j],
                [mass[j], area[j], drag[j], solar[j]],
                est_epochs,
                est_states,
                propagator
            ) for j in range(n_truth)
        ]

        for future in as_completed(futures):
            j, errors = future.result()
            cost_matrix[:, j] = errors

    # Solve assignment problem using the Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Prepare associated and bogus (unmatched) output dataframes
    associated_states = []
    bogus_states = []

    matched_indices = set(row_ind)


    # Create a fast lookup dictionary from estimated state index to truth state index
    # This replaces repeated np.where() calls in the loop with constant-time access
    assignment = dict(zip(row_ind, col_ind))

    for i in range(n_est):
        e_row = est.iloc[i].copy()

        if i in assignment:
            # Matched with reference state (truth index is assignment[i])
            j = assignment[i]
            e_row['satNo'] = truth_satnos[j]
            e_row['mass'] = mass[j]
            e_row['crossSection'] = area[j]
            e_row['dragCoeff'] = drag[j]
            e_row['solarRadPressCoeff'] = solar[j]
            e_row['error'] = cost_matrix[i, j]
            e_row['uct'] = False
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
