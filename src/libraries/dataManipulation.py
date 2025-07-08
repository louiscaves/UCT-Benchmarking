# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 11:45:50 2025

@author: Gabriel Lundin
"""

import pandas as pd
import numpy as np
import heapq

from libraries.orbitCoverage import orbitCoverage

def binTracks(ref_obs, ref_sv):
    '''
    Bins a set of observations into pseudo "tracks" for TLE generation.
    
    Args:
        ref_obs (Pandas DataFrame): Dataframe of observations to bin.
        ref_sv (Pandas DataFrame): Associated list of reference orbital state vectors.
    
    Returns:
        List: List of binned Dataframes in sat num, df tuple pairs.
        Array: Track metrics - [total, kept, discarded, invalid]
    '''
    mu = 3.986004418e5  # Gravitational parameter (km^3/s^2)
    
    metrics = [0, 0, 0, 0]
    
    # --------------------------------------------------------------------
    # Compute period of each satellite via classical mechanics
    # --------------------------------------------------------------------
    
    # Sort the state vectors by satellite
    first_orbit_states = ref_sv.sort_values(['satNo']).groupby('satNo', observed=True).first()
    
    # Extract position and velocity vectors
    r_vecs = first_orbit_states[['xpos', 'ypos', 'zpos']].to_numpy()
    v_vecs = first_orbit_states[['xvel', 'yvel', 'zvel']].to_numpy()
    
    # Compute norms of position and velocity vectors
    r_norms = np.linalg.norm(r_vecs, axis=1)
    v_norms = np.linalg.norm(v_vecs, axis=1)
    
    # Compute semi-major axis (a) using vis-viva equation
    a = 1 / ((2 / r_norms) - (v_norms**2 / mu))
    
    # Compute orbital period (in seconds), or NaN if orbit is unbound
    T = np.where(a > 0, 2 * np.pi * np.sqrt(a**3 / mu), np.nan)
    
    # Create a Series mapping satNo to its orbital period
    periods = dict(zip(first_orbit_states.index, T))
    
    # --------------------------------------------------------------------
    # Bin observations by object, sensor
    # --------------------------------------------------------------------
    
    # Split into two DataFrames: with and without sensor listed
    with_id = ref_obs[ref_obs['idSensor'].notna()]
    without_id = ref_obs[ref_obs['idSensor'].isna()]
    
    grouped_with_id = with_id.groupby(['idSensor', 'satNo'])
    # If no sensor, group by location
    grouped_without_id = without_id.groupby(['senlat', 'senlon', 'senalt', 'satNo'])
    
    bins = []
    
    # Record bins
    for key, group in grouped_with_id:
        if group.shape[0] >= 3:
            bins.append((key[1],group))
        else:
            metrics[3] += 1
    
    for key, group in grouped_without_id:
        if group.shape[0] >= 3:
            bins.append((key[3],group))
        else:
            metrics[3] += 1
            
    # --------------------------------------------------------------------
    # Split tracks using period measurements
    # --------------------------------------------------------------------
    tracks = []
    
    for sat, obs in bins:
        P = pd.Timedelta(seconds=0.9*periods[sat])
        # Sort and compute time gaps
        obs_sorted = obs.sort_values('obTime').reset_index(drop=True)
        time_diffs = obs_sorted['obTime'].diff()
        # Create group IDs: increment group every time there's a large gap
        track_ids = (time_diffs > P).cumsum()
        # Record tracks
        for _, track in obs_sorted.groupby(track_ids):
            if len(track) >= 3:
                tracks.append((sat,track.reset_index(drop=True)))
                metrics[1] += 1
            else:
                metrics[2] += 1
            metrics[0] += 1
        
    return tracks, metrics

def generateTrackTLEs(ref_obs, ref_sv):
    pass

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
        rng = np.random.default_rng(rand)
    else:
        rng = np.random.default_rng()

    # Select sats to downsample
    satIDs = ref_obs["satNo"].dropna().unique()
    sampled_satIDs = rng.choice(
        satIDs, size=int(len(satIDs)*objp), replace=False)
    sampled_satID_set = set(sampled_satIDs)  # Faster lookup

    # Add temp time binnings
    ref_obs['time_bin'] = pd.qcut(ref_obs["obTime"], q=bins, duplicates='drop')

    # Sort obs for performance
    grouped_obs = {sat: df for sat, df in ref_obs.groupby('satNo', observed=True)}

    # Perform sampling
    keep_obs = []
    removed_ids = []
    for sat, sat_df in grouped_obs.items():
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

def _orbElems(ref_orbits):
    mu = 3.986004418e5  # Gravitational parameter (km^3/s^2)
    
    # Sort orbits by satNo
    df = ref_orbits.sort_values('epoch').groupby('satNo', observed=True).first().reset_index()

    # Generate pos and vel vectors + norms
    r = df[['xpos', 'ypos', 'zpos']].to_numpy()
    v = df[['xvel', 'yvel', 'zvel']].to_numpy()
    sat_nos = df['satNo'].to_numpy()

    r_norm = np.linalg.norm(r, axis=1)
    v_norm = np.linalg.norm(v, axis=1)

    # Specific angular momentum h = r × v
    h = np.cross(r, v)
    h_norm = np.linalg.norm(h, axis=1)

    # Eccentricity vector
    e_vec = (np.cross(v, h) / mu) - (r / r_norm[:, None])
    e = np.linalg.norm(e_vec, axis=1)

    # Semi-major axis
    a = 1 / ((2 / r_norm) - (v_norm**2 / mu))

    # Inclination [deg]
    i = np.degrees(np.arccos(h[:, 2] / h_norm))

    # Node vector n = k × h
    k = np.array([0, 0, 1])
    n_vec = np.cross(np.tile(k, (h.shape[0], 1)), h)
    n_norm = np.linalg.norm(n_vec, axis=1)

    # RAAN [deg]
    RAAN = np.degrees(np.arccos(np.clip(n_vec[:, 0] / n_norm, -1, 1)))
    RAAN[n_vec[:, 1] < 0] = 360 - RAAN[n_vec[:, 1] < 0]
    RAAN[n_norm == 0] = 0.0  # Equatorial

    # Argument of Perigee [deg]
    dot_ne = np.einsum('ij,ij->i', n_vec, e_vec)
    arg_perigee = np.degrees(np.arccos(np.clip(dot_ne / (n_norm * e), -1, 1)))
    mask = e_vec[:, 2] < 0
    arg_perigee[mask] = 360 - arg_perigee[mask]
    arg_perigee[(n_norm == 0) | (e < 1e-8)] = 0.0 # Circular or equitorial

    # True Anomaly [deg]
    dot_er = np.einsum('ij,ij->i', e_vec, r)
    true_anom = np.degrees(np.arccos(np.clip(dot_er / (e * r_norm), -1, 1)))
    true_anom[np.einsum('ij,ij->i', r, v) < 0] = 360 - true_anom[np.einsum('ij,ij->i', r, v) < 0]
    true_anom[e < 1e-8] = 0.0 # Circular

    # Eccentric Anomaly (in radians)
    E = 2 * np.arctan(np.tan(np.radians(true_anom / 2)) * np.sqrt((1 - e) / (1 + e)))
    E = np.mod(E, 2 * np.pi)

    # Mean Anomaly [deg]
    M = np.degrees(E - e * np.sin(E)) % 360

    # Package results into dictionary
    orbital_elements = {
        sat: {
            "Semi-Major Axis": a[idx],
            "Eccentricity": e[idx],
            "Inclination": i[idx],
            "RAAN": RAAN[idx],
            "Argument of Perigee": arg_perigee[idx],
            "Mean Anomaly": M[idx]
        }
        for idx, sat in enumerate(sat_nos)
    }
    
    return orbital_elements

def _triangle_area(p1, p2, p3) -> float:
    return 0.5 * abs(
        p1['x'] * (p2['y'] - p3['y']) +
        p2['x'] * (p3['y'] - p1['y']) +
        p3['x'] * (p1['y'] - p2['y'])
    )

def _full_polygon_area(points) -> float:
    return 0.5 * abs(sum(
        points[i]['x'] * points[(i + 1) % len(points)]['y'] -
        points[(i + 1) % len(points)]['x'] * points[i]['y']
        for i in range(len(points))
    ))

def lowerOrbitCoverage(ref_obs, dataset, ref_orbits, objp, coveragep, rand=None):
    '''
    Reduces orbital coverage to a set percentage.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        ref_orbits (Pandas DataFrame): Associated dataframe of orbit state vectors.
        objp (float) Percentage of objects which should contain low-coverage orbits.
        coveragep (float): Max orbital coverage for the chosen objects.
        rand (float): Random seed for reproducability. Defaults to None.

    Outputs:
        ref_obs, dataset: Downsampled DataFrames.
        err: Returns 1 if function failed, else 0.
    '''
    
    # Set seed if specified
    if rand is not None:
        np.random.seed(rand)
        rng = np.random.default_rng(rand)
    else:
        rng = np.random.default_rng()
    
    # Compute orbital elements of each satellite via classical mechanics
    orb_elems = _orbElems(ref_orbits)

    # --------------------------------------------------------------------
    # Compute current orbit coverage and check current coverages
    # --------------------------------------------------------------------
    
    # Pre-group ref_obs by satNo
    grouped_obs = {sat: df for sat, df in ref_obs.groupby('satNo', observed=True)}
    satIDs = list(grouped_obs.keys())
    
    # Compute initial coverage and store points
    coverages = {}
    points = {}
    
    for sat, sat_df in grouped_obs.items():
        if len(sat_df) >= 3:
            coverages[sat], points[sat] = orbitCoverage(sat_df, orb_elems.get(sat))
        else:
            # Cannot define coverage, 2 points is considered low coverage anyway
            coverages[sat] = 0
            points[sat] = None
        
    # Check how many satellites currently meet the threshold
    coverage_series = pd.Series(coverages)
    low_coverage_sats = coverage_series[coverage_series <= coveragep].index
    high_coverage_sats = coverage_series[coverage_series > coveragep].index
    
    total_sat_count = len(satIDs)
    required_low_coverage_sats = int(np.ceil(objp*total_sat_count))
    
    # Return without change if already meets requirements
    if len(low_coverage_sats) >= required_low_coverage_sats:
        return ref_obs, dataset

    # --------------------------------------------------------------------
    # Downsample to obtain required coverage
    # --------------------------------------------------------------------
    
    # Track successfully pruned satellites
    successfully_pruned = set()
    attempted_sats = set()
    dropped_ids = []
    
    # Work with a mutable list of remaining high coverage satellites
    remaining_candidates = list(high_coverage_sats)
    
    while len(successfully_pruned) < required_low_coverage_sats - len(low_coverage_sats):
        if not remaining_candidates:
            print("Warning: Could not meet desired coverage reduction. Returning original inputs.")
            return ref_obs, dataset, 1
    
        # Randomly select a satellite that hasn’t been tried yet
        sat = rng.choice(remaining_candidates)
        remaining_candidates.remove(sat)
        attempted_sats.add(sat)
    
        sat_df = grouped_obs[sat]
        if points[sat] is None or len(points[sat]) < 3:
            continue  # skip unusable satellites
    
        max_area = (np.pi * orb_elems[sat]['Semi-Major Axis'] ** 2)
        n = len(points[sat])
        point_list = points[sat].to_dict('records')
    
        # Build doubly linked list
        nodes = [
            {
                'point': pt,
                'index': i,
                'prev': (i - 1) % n,
                'next': (i + 1) % n
            }
            for i, pt in enumerate(point_list)
        ]
        removed = [False] * n
        heap = []
    
        def _push(i):
            if removed[i] or removed[nodes[i]['prev']] or removed[nodes[i]['next']]:
                return
            a = nodes[nodes[i]['prev']]['point']
            b = nodes[i]['point']
            c = nodes[nodes[i]['next']]['point']
            area = _triangle_area(a, b, c)
            heapq.heappush(heap, (-area, i))
    
        for i in range(n):
            _push(i)
    
        remaining = n
        total_removed = 0
        area = _full_polygon_area(point_list)
        current_dropped = []
    
        while area > coveragep * max_area and remaining > 3:
            while heap:
                neg_area, i = heapq.heappop(heap)
                if not removed[i]:
                    break
            else:
                break
    
            area_loss = -neg_area
            area -= area_loss
            removed[i] = True
            current_dropped.append(nodes[i]['point']['id'])
            total_removed += 1
            remaining -= 1
    
            pi = nodes[i]['prev']
            ni = nodes[i]['next']
            nodes[pi]['next'] = ni
            nodes[ni]['prev'] = pi
    
            _push(pi)
            _push(ni)
    
        if area <= coveragep * max_area and remaining >= 3:
            dropped_ids.extend(current_dropped)
            successfully_pruned.add(sat)
        # else: failure to reduce — try another satellite
      
    # Use set for fast membership testing
    dropped_id_set = set(dropped_ids)
    
    # Mask to keep only non-dropped observations
    mask_ref = ~ref_obs['id'].map(dropped_id_set.__contains__)
    ref_obs = ref_obs.loc[mask_ref].reset_index(drop=True)
    
    # Similarly, update dataset
    mask_dataset = ~dataset['id'].map(dropped_id_set.__contains__)
    dataset = dataset.loc[mask_dataset]
    
    return ref_obs, dataset, 0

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
        rng = np.random.default_rng(rand)
    else:
        rng = np.random.default_rng()
    
    mu = 3.986004418e5  # Gravitational parameter (km^3/s^2)
    
    # --------------------------------------------------------------------
    # Compute period of each satellite via classical mechanics
    # --------------------------------------------------------------------
    
    # Sort the state vectors by satellite
    first_orbit_states = ref_orbits.sort_values(['satNo']).groupby('satNo', observed=True).first()
    
    # Extract position and velocity vectors
    r_vecs = first_orbit_states[['xpos', 'ypos', 'zpos']].to_numpy()
    v_vecs = first_orbit_states[['xvel', 'yvel', 'zvel']].to_numpy()
    
    # Compute norms of position and velocity vectors
    r_norms = np.linalg.norm(r_vecs, axis=1)
    v_norms = np.linalg.norm(v_vecs, axis=1)
    
    # Compute semi-major axis (a) using vis-viva equation
    a = 1 / ((2 / r_norms) - (v_norms**2 / mu))
    
    # Compute orbital period (in seconds), or NaN if orbit is unbound
    T = np.where(a > 0, 2 * np.pi * np.sqrt(a**3 / mu), np.nan)
    
    # Create a Series mapping satNo to its orbital period
    periods = pd.Series(T, index=first_orbit_states.index)
    
    # --------------------------------------------------------------------
    # Compute the maximum time gap between observations per satellite
    # --------------------------------------------------------------------
    
    # Sort observations by satellite and time
    sorted_obs = ref_obs.sort_values(['satNo', 'obTime'])
    
    # Compute time differences between consecutive observations
    sorted_obs['time_diff'] = sorted_obs.groupby('satNo', observed=True)['obTime'].diff()
    
    # Get the maximum observed time gap for each satellite
    max_gaps = sorted_obs.groupby('satNo', observed=True)['time_diff'].max()
    
    # Create a DataFrame with orbital period and max observed gap
    gap_df = pd.DataFrame({
        'period': periods,
        'max_gap': max_gaps
    }).dropna()
    
    # Compute the target gap as a fraction of orbital period
    gap_df['target_gap'] = pd.to_timedelta(gap_df['period']*trackp, unit='s')
    
    # Determine whether each satellite already has a sufficient gap
    gap_df['sufficient_gap'] = gap_df['max_gap'] >= gap_df['target_gap']
    
    # --------------------------------------------------------------------
    # Select satellites that need pruning to meet desired percentage (objp)
    # --------------------------------------------------------------------
    
    # Satellites with/without sufficient observation gaps
    sufficient_sats = set(gap_df[gap_df['sufficient_gap']].index)
    insufficient_sats = set(gap_df[~gap_df['sufficient_gap']].index)
    
    # Calculate how many satellites should have widened gaps
    total_sats = len(sufficient_sats) + len(insufficient_sats)
    desired_num_wide = int(np.ceil(objp*total_sats))
    
    # Determine how many additional satellites need gap widening
    num_to_prune = max(0, desired_num_wide - len(sufficient_sats))
    num_to_prune = min(num_to_prune, len(insufficient_sats))  # Don't exceed available sats
    
    # Randomly select insufficient satellites to prune
    if num_to_prune > 0:
        sats_to_prune = set(rng.choice(list(insufficient_sats), size=num_to_prune, replace=False))
    else:
        sats_to_prune = set()
    
    # Combine the remaining insufficient and sufficient sats to skip pruning
    sats_to_skip = (insufficient_sats - sats_to_prune) | sufficient_sats
    
    dropped_ids = []  # To collect the IDs of removed observations
    
    # --------------------------------------------------------------------
    # Prune observations for selected satellites to widen gaps
    # --------------------------------------------------------------------
    
    # Process each satellite group
    grouped_obs = {sat: df for sat, df in ref_obs.groupby('satNo', observed=True)}
    for sat, sat_df in grouped_obs.items():
        if sat in sats_to_skip:
            continue  # Skip sats already sufficient or not selected for pruning
        # Get the target gap for this satellite
        target_gap = gap_df.loc[sat, 'target_gap'] if sat in gap_df.index else np.nan
        if pd.isna(target_gap) or len(sat_df) < 2:
            continue  # Skip invalid or too small groups
    
        # Skip if satellite's total time span is already too short
        total_span = sat_df['obTime'].max() - sat_df['obTime'].min()
        if total_span < target_gap:
            continue
    
        # Sort satellite's observations by time
        sorted_df = sat_df.sort_values('obTime').reset_index()
    
        # Find the index of the largest time gap
        sorted_df['time_diff'] = sorted_df['obTime'].diff()
        max_gap_idx = sorted_df['time_diff'].idxmax()
    
        # Skip if the largest gap already meets the target
        if pd.isna(max_gap_idx := max_gap_idx) or sorted_df.loc[max_gap_idx, 'time_diff'] >= target_gap:
            continue
    
        # Define the initial bounding observations for the current largest gap
        gap_end_pos = max_gap_idx
        gap_start_pos = gap_end_pos - 1
    
        t_start = sorted_df.at[gap_start_pos, 'obTime']
        t_end = sorted_df.at[gap_end_pos, 'obTime']
    
        # Initialize pointers to expand the gap
        left = gap_start_pos
        right = gap_end_pos
    
        # Expand gap by dropping observations on either side until the target is met
        while (left >= 0 or right < len(sorted_df)) and (t_end - t_start < target_gap):
            can_drop_left = left > 0
            can_drop_right = right < len(sorted_df) - 1
    
            if not can_drop_left and not can_drop_right:
                break  # No more points to drop
    
            # Compute hypothetical new gaps if dropping left or right
            left_delta = (
                sorted_df.at[right, 'obTime'] - sorted_df.at[left - 1, 'obTime']
                if can_drop_left else pd.Timedelta(0)
            )
            right_delta = (
                sorted_df.at[right + 1, 'obTime'] - sorted_df.at[left, 'obTime']
                if can_drop_right else pd.Timedelta(0)
            )
    
            # Drop the point that results in the larger gap
            if right_delta >= left_delta and can_drop_right:
                dropped_ids.append(sorted_df.at[right, 'id'])
                right += 1
            elif can_drop_left:
                dropped_ids.append(sorted_df.at[left, 'id'])
                left -= 1
    
            # Update the bounds of the widened gap
            t_start = sorted_df.at[left, 'obTime']
            t_end = sorted_df.at[right, 'obTime']
    
    # --------------------------------------------------------------------
    # Remove pruned observations from ref_obs and dataset
    # --------------------------------------------------------------------
    
    # Use set for fast membership testing
    dropped_id_set = set(dropped_ids)
    
    # Mask to keep only non-dropped observations
    mask_ref = ~ref_obs['id'].map(dropped_id_set.__contains__)
    ref_obs = ref_obs.loc[mask_ref].reset_index(drop=True)
    
    # Similarly, update dataset
    mask_dataset = ~dataset['id'].map(dropped_id_set.__contains__)
    dataset = dataset.loc[mask_dataset]
    
    return ref_obs, dataset


