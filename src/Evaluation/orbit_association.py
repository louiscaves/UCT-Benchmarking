# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 08:50:35 2025

@author: Gabriel Lundin
"""

import pandas as pd, numpy as np, time

from scipy.optimize import linear_sum_assignment

def orbit_association(truth, est, propagator):
    """
    Associates a list of candidate state vectors with a list of reference ones via linear sum assignment.
    This is globally optimized, so the lowest possible error assignments are performed for all estimates.
    
    Args:
        truth (Pandas DataFrame): A dataframe of truth state vectors containing a "satNo" field. 
        est (Pandas DataFrame): A dataframe of estimated state vectors.
        propagator (function): An orbit propagator to propagate state vectors.
            Inputs: 6D state, 6x6 cov matrix, initial time, propagation length
            Outputs: 6D state, 6x6 cov matrix
        
    Returns:
        associated_states (Pandas DataFrame): The associated states from "est" with a filled "satNo" field and an "error" field with the error between it and its associated state.
        results (dict): A dict containing information on the association process.
        bogus_states (Pandas DataFrame): If there are more estimated states than truth states, this contains the non-associated states. If there are equal or more truth states, this is empty. 
    """
    
    
    start_time = time.perf_counter()
    
    n_est = len(est)
    n_truth = len(truth)
    
    results = {"Expected State Count": n_truth}
    state_cols = ['xpos', 'ypos', 'zpos', 'xvel', 'yvel', 'zvel']
    
    #Convert to arrays for computation speed
    est_epochs = pd.to_datetime(est['epoch'].values)
    est_states = est[state_cols].values
    
    truth_epochs = pd.to_datetime(truth['epoch'].values)
    truth_states = truth[state_cols].values
    truth_covs = truth['cov_matrix'].values
    truth_satnos = truth['satNo'].values

    # satellite parameters
    mass = truth['mass'].values
    area = truth['crossSection'].values
    drag = truth['dragCoeff'].values
    solar = truth['solarRadPressCoeff'].values
    #drag = truth['dragCoefficient'].values
    #solar = truth['solarCoefficient'].values

    # Cost matrix for assignment
    cost_matrix = np.zeros((n_est, n_truth))
    for j in range(n_truth):
       t_state = truth_states[j]
       t_cov = truth_covs[j]
       t_epoch = truth_epochs[j]

       #dt_vec = np.array([(e - t_epoch).total_seconds() for e in est_epochs])
       # define satellite parameters for propagation function
       satPars = [mass[j],area[j],drag[j],solar[j]]

       try:
        propagated_states = np.array([
            propagator(t_state, t_cov, t_epoch, e, 0, satPars) for e in est_epochs
        ])
       except:
          print(j)
          continue

       deltas = est_states - propagated_states
       errors = np.linalg.norm(deltas, axis=1)
       cost_matrix[:, j] = errors

    # Linear sum assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    associated_states = []
    bogus_states = []
    
    matched_indices = set(row_ind)
    for i in range(n_est):
        e_row = est.iloc[i].copy()
        if i in matched_indices:
            j = col_ind[np.where(row_ind == i)[0][0]]
            e_row['satNo'] = truth_satnos[j]
            e_row['error'] = cost_matrix[i, j]
            e_row['uct'] = False
            associated_states.append(e_row)
        else:
            e_row['uct'] = True
            bogus_states.append(e_row)
    
    associated_states = pd.DataFrame(associated_states)
    bogus_states = pd.DataFrame(bogus_states)
    
    results['Associated State Count'] = len(associated_states)
    results['Non-Associated State Count'] = len(bogus_states)
    results['Undiscovered Truth States'] = n_truth - len(associated_states)
    results['Time Elapsed'] = time.perf_counter() - start_time
    
    return associated_states, results, bogus_states