# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 11:45:50 2025

@author: Gabriel Lundin
"""

import pandas as pd
import numpy as np


def downsample(ref_obs, dataset, objp, samplep, bins=10, rand=None):
    '''
    Downsamples data by a set percentage.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        objp (float) Percentage of objects to downsample.
        samplep (float): Downsample percentage (1.0: no downsampling, 0.0: remove all data).
        bins (int): Number of bins for time downsampling. Defaults to 10.
        rand (float): Random seed for reproducability. Defaults to None.

    Outputs:
        ref_obs, dataset: Downsampled DataFrames.
    '''

    # Set seed if specified
    if rand is not None:
        np.random.seed(rand)

    # Select sats to downsample
    satIDs = ref_obs["satNo"].dropna().unique()
    sampled_satIDs = np.random.choice(
        satIDs, size=int(len(satIDs)*objp), replace=False)
    sampled_satID_set = set(sampled_satIDs)  # Faster lookup

    # Add temp time binnings
    ref_obs['time_bin'] = pd.qcut(ref_obs["obTime"], q=bins, duplicates='drop')

    # Sort obs for performance
    grouped_obs = ref_obs.groupby('satNo', sort=False, observed=True)

    # Perform sampling
    keep_obs = []
    removed_ids = []
    for sat, sat_df in grouped_obs:
        if sat in sampled_satID_set:
            # Group by (satNo, time_bin), sample each group
            sampled = sat_df.groupby('time_bin', group_keys=False, observed=True).apply(
                lambda g: g.sample(frac=samplep, random_state=rand)
            )
            keep_obs.append(sampled)

            removed_idx = sat_df.index.difference(sampled.index)
            removed_ids.extend(sat_df.loc[removed_idx, 'id'].tolist())
        else:
            keep_obs.append(sat_df)
    ref_obs = pd.concat(keep_obs).reset_index(drop=True)

    # Remove same obs from dataset
    dataset = dataset.loc[~dataset['id'].map(set(removed_ids).__contains__)]

    # Remove sample column
    ref_obs = ref_obs.drop('time_bin', axis=1)
    return ref_obs, dataset


def lowerOrbitCoverage(ref_obs, dataset, objp, coveragep, rand=None):
    '''
    Reduces orbital coverage to a set percentage.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        objp (float) Percentage of objects which should contain low-coverage orbits.
        coveragep (float): Max orbital coverage for the chosen objects.
        rand (float): Random seed for reproducability. Defaults to None.

    Outputs:
        ref_obs, dataset: Downsampled DataFrames.
    '''
    return


def increaseTrackDistance(ref_obs, dataset, ref_orbits, objp, trackp, rand=None):
    '''
    Inceases gaps between tracks to obtain a minimum gap.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        ref_orbits (Pandas DataFrame): Associated dataframe of orbit state vectors.
        objp (float) Percentage of objects which should contain a long period gap.
        trackp (float): Desired gap size (in percentage of period).
        rand (float): Random seed for reproducability. Defaults to None.

    Outputs:
        ref_obs, dataset: Downsampled DataFrames.
    '''
    
    # Set seed if specified
    if rand is not None:
        np.random.seed(rand)
        np.random.default_rng(rand)
    
    mu=3.986004418e5
    
    first_orbit_states = ref_orbits.sort_values(['satNo']).groupby('satNo', observed=True).first()
    
    r_vecs = first_orbit_states[['xpos', 'ypos', 'zpos']].to_numpy()
    v_vecs = first_orbit_states[['xvel', 'yvel', 'zvel']].to_numpy()
    
    r_norms = np.linalg.norm(r_vecs, axis=1)
    v_norms = np.linalg.norm(v_vecs, axis=1)
    
    a = 1 / ((2 / r_norms) - (v_norms**2 / mu))
    T = np.where(a > 0, 2 * np.pi * np.sqrt(a**3 / mu), np.nan)
    
    periods = pd.Series(T, index=first_orbit_states.index)   # satNo indexed

    # Sort entire dataframe by satNo and obTime (only once)
    sorted_obs = ref_obs.sort_values(['satNo', 'obTime'])

    # Compute time diff within each satellite group
    sorted_obs['time_diff'] = sorted_obs.groupby('satNo', observed=True)['obTime'].diff()

    # Get max gap per satellite
    max_gaps = sorted_obs.groupby('satNo', observed=True)['time_diff'].max()

    gap_df = pd.DataFrame({
        'period': periods,
        'max_gap': max_gaps
    }).dropna()

    gap_df['target_gap'] = gap_df['period'] * trackp
    gap_df['target_gap'] = pd.to_timedelta(gap_df['target_gap'], unit='s')
    gap_df['sufficient_gap'] = gap_df['max_gap'] >= gap_df['target_gap']

    # 4. Determine sats to prune to reach objp fraction
    sufficient_sats = set(gap_df[gap_df['sufficient_gap']].index)
    insufficient_sats = set(gap_df[~gap_df['sufficient_gap']].index)

    total_sats = len(sufficient_sats) + len(insufficient_sats)
    desired_num_wide = int(np.ceil(objp * total_sats))

    num_to_prune = max(0, desired_num_wide - len(sufficient_sats))
    num_to_prune = min(num_to_prune, len(insufficient_sats))

    if num_to_prune > 0:
        sats_to_prune = set(np.random.choice(list(insufficient_sats), size=num_to_prune, replace=False))
    else:
        sats_to_prune = set()

    sats_to_skip = (insufficient_sats - sats_to_prune) | sufficient_sats

    dropped_ids = []

    grouped_obs = ref_obs.groupby('satNo', group_keys=False, observed=True)
    for sat, sat_df in grouped_obs:
        if sat in sats_to_skip:
            continue

        target_gap = gap_df.loc[sat, 'target_gap'] if sat in gap_df.index else np.nan
        if pd.isna(target_gap) or len(sat_df) < 2:
            continue

        total_span = sat_df['obTime'].max() - sat_df['obTime'].min()
        if total_span < target_gap:
            continue

        # Sort once here (per satellite)
        sorted_df = sat_df.sort_values('obTime').reset_index()
        sorted_df['time_diff'] = sorted_df['obTime'].diff()
        max_gap_idx = sorted_df['time_diff'].idxmax()

        if pd.isna(max_gap_idx := max_gap_idx) or sorted_df.loc[max_gap_idx, 'time_diff'] >= target_gap:
            continue

        gap_end_pos = max_gap_idx
        gap_start_pos = gap_end_pos - 1

        t_start = sorted_df.at[gap_start_pos, 'obTime']
        t_end = sorted_df.at[gap_end_pos, 'obTime']

        left = gap_start_pos
        right = gap_end_pos

        while (left >= 0 or right < len(sorted_df)) and (t_end - t_start < target_gap):
            can_drop_left = left > 0
            can_drop_right = right < len(sorted_df) - 1

            if not can_drop_left and not can_drop_right:
                break

            left_delta = (
                sorted_df.at[right, 'obTime'] -
                sorted_df.at[left - 1, 'obTime']
                if can_drop_left else pd.Timedelta(0)
            )
            right_delta = (
                sorted_df.at[right + 1, 'obTime'] -
                sorted_df.at[left, 'obTime']
                if can_drop_right else pd.Timedelta(0)
            )

            if right_delta >= left_delta and can_drop_right:
                dropped_ids.append(sorted_df.at[right, 'id'])
                right += 1
            elif can_drop_left:
                dropped_ids.append(sorted_df.at[left, 'id'])
                left -= 1

            t_start = sorted_df.at[left, 'obTime']
            t_end = sorted_df.at[right, 'obTime']

    dropped_id_set = set(dropped_ids)
    mask_ref = ~ref_obs['id'].map(dropped_id_set.__contains__)
    ref_obs = ref_obs.loc[mask_ref].reset_index(drop=True)

    mask_dataset = ~dataset['id'].map(dropped_id_set.__contains__)
    dataset = dataset.loc[mask_dataset]

    return ref_obs, dataset

