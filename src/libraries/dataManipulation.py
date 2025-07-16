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
        List: List of binned Dataframes in (satNo, period in sec, df) tuple pairs.
        Array: Track metrics - [total, kept, discarded, invalid]
    '''
    mu = 3.986004418e5  # Standard gravitational parameter (km^3/s^2)
    metrics = [0, 0, 0, 0]  # [total, kept, discarded, invalid]

    # --------------------------------------------------------------------
    # Compute orbital periods for each satellite
    # --------------------------------------------------------------------
    # Use only the first state vector per satellite
    first_sv = ref_sv.drop_duplicates('satNo', keep='first')

    # Extract position and velocity vectors
    r_vecs = first_sv[['xpos', 'ypos', 'zpos']].to_numpy()
    v_vecs = first_sv[['xvel', 'yvel', 'zvel']].to_numpy()

    # Compute magnitudes of r and v vectors
    r_norms = np.linalg.norm(r_vecs, axis=1)
    v_norms = np.linalg.norm(v_vecs, axis=1)

    # Semi-major axis from vis-viva equation
    a = 1 / ((2 / r_norms) - (v_norms**2 / mu))

    # Orbital periods in seconds (NaN if hyperbolic/unbound)
    T = np.where(a > 0, 2 * np.pi * np.sqrt(a**3 / mu), np.nan)

    # Map satNo → period
    periods = dict(zip(first_sv['satNo'], T))

    # --------------------------------------------------------------------
    # Create efficient group keys for binning observations
    # --------------------------------------------------------------------
    # Instead of modifying the original DataFrame in-place, track temporary columns
    added_cols = ['grp_type', 'grp_key', 'grp_code']
    ref_obs_wip = ref_obs  # Work directly to avoid full memory copy

    # Determine if observations have a sensor ID or just location
    sensor_mask = ref_obs_wip['idSensor'].notna()

    # Mark grouping type: 'id' for sensor-based, 'loc' for location-based
    ref_obs_wip['grp_type'] = np.where(sensor_mask, 'id', 'loc')

    # Build fast, hashable group key as a string
    ref_obs_wip['grp_key'] = np.where(
        sensor_mask,
        ref_obs_wip['idSensor'].astype(str) + '_' + ref_obs_wip['satNo'].astype(str),
        ref_obs_wip['senlat'].astype(str) + '_' +
        ref_obs_wip['senlon'].astype(str) + '_' +
        ref_obs_wip['senalt'].astype(str) + '_' +
        ref_obs_wip['satNo'].astype(str)
    )

    # Convert to categorical and use integer group codes for performance
    ref_obs_wip['grp_key'] = ref_obs_wip['grp_key'].astype('category')
    ref_obs_wip['grp_code'] = ref_obs_wip['grp_key'].cat.codes

    # --------------------------------------------------------------------
    # Group by generated group code
    # --------------------------------------------------------------------
    bins = []
    grouped = ref_obs_wip.groupby('grp_code', sort=False)

    for _, group in grouped:
        if len(group) < 3:
            metrics[3] += 1  # Too short to be a track
            continue
        sat = group['satNo'].iloc[0]
        bins.append((sat, group))

    # --------------------------------------------------------------------
    # Split each bin into tracks based on time gaps
    # --------------------------------------------------------------------
    tracks = []
    for sat, obs in bins:
        # Get orbital period in seconds for this satellite
        P = periods.get(sat)
        if not P or not np.isfinite(P):
            metrics[3] += 1  # No valid period
            continue

        # Define the time gap threshold (90% of orbital period)
        threshold = pd.Timedelta(seconds=0.9 * P)

        # Sort observations by time (stable sort)
        obs_sorted = obs.sort_values('obTime', kind='mergesort')

        # Compute time differences and identify large gaps
        time_diffs = obs_sorted['obTime'].diff().gt(threshold)

        # Use cumulative sum of large gaps to assign track IDs
        track_ids = time_diffs.cumsum()

        # Group into tracks and filter
        for _, track in obs_sorted.groupby(track_ids, sort=False):
            metrics[0] += 1  # total tracks
            if len(track) >= 3:
                metrics[1] += 1  # kept
                tracks.append((sat, P, track.reset_index(drop=True)))
            else:
                metrics[2] += 1  # discarded (too short)

    # --------------------------------------------------------------------
    # Drop temporary columns to avoid modifying input
    # --------------------------------------------------------------------
    ref_obs.drop(columns=[col for col in added_cols if col in ref_obs.columns], inplace=True, errors='ignore')

    return tracks, metrics

"""
def downsample(ref_obs, dataset, objp, samplep, chosen_sats=None, bins=10, rand=None):
    '''
    Downsamples data by a set percentage.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        objp (float) Percentage of objects to downsample.
        samplep (float): Downsample percentage (1.0: no downsampling, 0.0: remove all data).
        bins (int): Number of bins for time downsampling. Defaults to 10.
        chosen_sats (List): List of satellites to consider for downsampling. Defaults to None, which allows sat-agnostic downsampling.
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
    all_satIDs = ref_obs["satNo"].dropna().unique()
    if chosen_sats is not None:
        satIDs = np.array([sat for sat in all_satIDs if sat in set(chosen_sats)])
    else:
        satIDs = all_satIDs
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
"""

def _downsampleAbsolute(ref_obs, dataset, ref_orbits, objp, obs_max, rand, rng, chosen_sats=None, bins=10):
    '''
    Downsamples data to a maximum obs count.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        ref_orbits (Pandas DataFrame): Associated dataframe of orbit state vectors.
        objp (float): Percentage of objects to downsample.
        obs_max (int): Max observation count for the chosen objects.
        rand, rng (float): Random seed for reproducibility.
        bins (int): Number of bins for time downsampling. Defaults to 10.
        chosen_sats (List): List of satellites to consider for downsampling. Defaults to None.

    Outputs:
        ref_obs, dataset: Downsampled DataFrames.
    '''
    
    orb_elems = _orbElems(ref_orbits)
    orbital_periods = {sat: elems['Period'] for sat, elems in orb_elems.items() if np.isfinite(elems['Period'])}

    # Remove sats with 2 or fewer obs (don't count)
    counts = ref_obs['satNo'].value_counts()
    culled_obs = ref_obs[ref_obs['satNo'].isin(counts[counts > 2].index)].copy()
    skipped_obs = ref_obs[ref_obs['satNo'].isin(counts[counts <= 2].index)]

    # Select target satellites
    all_satIDs = culled_obs["satNo"].dropna().unique()
    if chosen_sats is not None:
        satIDs = np.array([sat for sat in all_satIDs if sat in set(chosen_sats)])
    else:
        satIDs = all_satIDs
        
    # Add temp time binnings
    culled_obs['time_bin'] = pd.qcut(culled_obs["obTime"], q=bins, duplicates='drop')

    # Sort obs for performance
    grouped_obs = {sat: df for sat, df in culled_obs.groupby('satNo', observed=True)}

    # Determine observation counts for all sats
    sat_obs_counts = {sat: len(obs_df) for sat, obs_df in grouped_obs.items()}
    
    # Satellites already below or equal to obs_max stay as is
    already_low_sats = [sat for sat, count in sat_obs_counts.items() if count <= obs_max]
    
    # Candidates for downsampling (still above threshold)
    remaining_sats = [sat for sat, count in sat_obs_counts.items() if count > obs_max]
    
    # Compute how many we still need to downsample
    total_target = int(np.ceil(objp * len(satIDs)))
    remaining_needed = max(0, total_target - len(already_low_sats))
    
    # Sort the remaining sats by *fewest obs first*
    remaining_sats_sorted = sorted(
        remaining_sats,
        key=lambda s: sat_obs_counts[s]
    )
    
    # Pick the lowest-count ones
    sampled_sats = remaining_sats_sorted[:remaining_needed]
    
    # Union with already-low sats (which won't actually be downsampled)
    sampled_satID_set = set(sampled_sats + already_low_sats)
    
    def safe_sample(group, k, period_sec, relax=False):
        if k >= len(group):
            return group
        if relax:
            return group.sample(n=k, random_state=rand)
        time_sorted = group.sort_values('obTime')
        thresh = pd.Timedelta(seconds=0.1 * period_sec)
        diffs = time_sorted['obTime'].diff().abs().fillna(pd.Timedelta(seconds=0))
        dense = 1 / diffs.clip(lower=thresh).dt.total_seconds()
        prob = dense / dense.sum()
        return time_sorted.sample(n=k, weights=prob, random_state=rand)

    # Downsample
    keep_obs = []
    removed_ids = []
    for sat, sat_df in grouped_obs.items():
        if sat in sampled_satID_set and len(sat_df) > obs_max:
            # Group by (satNo, time_bin)
            binned = sat_df.groupby('time_bin', group_keys=False, observed=True)

            # Determine how many obs to keep per bin (initial even split)
            n_bins = binned.ngroups
            base_per_bin = obs_max // n_bins
            remainder = obs_max % n_bins
            
            period_sec = orbital_periods.get(sat, 5400)
        
            # Sort by time ONCE
            time_sorted = sat_df.sort_values('obTime')
        
            # Assign time bins in one vectorized call
            time_bins = pd.qcut(time_sorted['obTime'], q=bins, duplicates='drop')
        
            # Compute target per bin
            bin_counts = time_bins.value_counts(sort=False)
            n_bins = len(bin_counts)
            base_per_bin = obs_max // n_bins
            remainder = obs_max % n_bins
        
            # Compute desired sample count per bin (evenly + remainder spread)
            target_per_bin = (
                pd.Series(base_per_bin, index=bin_counts.index)
                + pd.Series([1] * remainder + [0] * (n_bins - remainder), index=bin_counts.index)
            )
        
            # Compute observation density (vectorized)
            diffs = time_sorted['obTime'].diff().dt.total_seconds().fillna(period_sec)
            thresh = 0.1 * period_sec
            dense = 1.0 / diffs.clip(lower=thresh)
        
            # Normalize weights globally
            weights = dense / dense.sum()
        
            # Combine into one DataFrame
            time_sorted = time_sorted.assign(time_bin=time_bins, weight=weights)
        
            # Now sample per bin vectorized:
            sampled = (
                time_sorted
                .groupby('time_bin', group_keys=False, observed=True)
                .apply(lambda g: g.sample(
                    n=min(int(target_per_bin[g.name]), len(g)),
                    weights=g['weight'],
                    random_state=rand
                ))
            )

            keep_obs.append(sampled)

            removed_idx = sat_df.index.difference(sampled.index)
            removed_ids.extend(sat_df.loc[removed_idx, 'id'].tolist())
        else:
            keep_obs.append(sat_df)

    ref_obs = pd.concat(keep_obs + [skipped_obs]).reset_index(drop=True)

    # Remove same obs from dataset
    dataset = dataset.loc[~dataset['id'].map(set(removed_ids).__contains__)]

    # Remove sample column
    #ref_obs = ref_obs.drop('time_bin', axis=1)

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
    
    T = np.where(a > 0, 2 * np.pi * np.sqrt(a**3 / mu), np.nan)

    # Package results into dictionary
    orbital_elements = {
        sat: {
            "Semi-Major Axis": a[idx],
            "Eccentricity": e[idx],
            "Inclination": i[idx],
            "RAAN": RAAN[idx],
            "Argument of Perigee": arg_perigee[idx],
            "Mean Anomaly": M[idx],
            "Period": T[idx]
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

def _lowerOrbitCoverage(ref_obs, dataset, ref_orbits, objp, coveragep, rng, chosen_sats = None):
    '''
    Reduces orbital coverage to a set percentage.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        ref_orbits (Pandas DataFrame): Associated dataframe of orbit state vectors.
        objp (float) Percentage of objects which should contain low-coverage orbits.
        coveragep (float): Max orbital coverage for the chosen objects.
        rng (float): Random seed for reproducability.
        chosen_sats (List): List of satellites to consider for coverage downsampling. Defaults to None, which allows sat-agnostic downsampling.

    Outputs:
        ref_obs, dataset: Downsampled DataFrames.
        err: Returns 1 if function failed, else 0.
    '''
    
    # Compute orbital elements of each satellite via classical mechanics
    orb_elems = _orbElems(ref_orbits)

    # --------------------------------------------------------------------
    # Compute current orbit coverage and check current coverages
    # --------------------------------------------------------------------
    
    # Pre-group ref_obs by satNo
    # Remove sats with 2 or fewer obs (don't count)   
    sorted_obs = ref_obs.groupby('satNo', observed=True).filter(lambda g: len(g) > 2)
    grouped_obs = {sat: df for sat, df in sorted_obs.groupby('satNo', observed=True)}
    satIDs = list(grouped_obs.keys())
    if chosen_sats is not None:
        chosen_sats = set(chosen_sats)
        satIDs = [sat for sat in satIDs if sat in chosen_sats]
    
    # Compute initial coverage and store points
    coverages = {}
    points = {}
    
    for sat, sat_df in grouped_obs.items():
        if len(sat_df) >= 3:
            coverages[sat], points[sat] = orbitCoverage(sat_df, orb_elems.get(sat))
            points[sat]['time'] = points[sat]['id'].map(sat_df.set_index('id')['obTime'])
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
        return ref_obs, dataset, 0

    # --------------------------------------------------------------------
    # Downsample to obtain required coverage
    # --------------------------------------------------------------------
    
    # Track successfully pruned satellites
    successfully_pruned = set()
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
        
        sat_period = orb_elems[sat]['Period']
        gap_thresh = pd.Timedelta(seconds=0.1 * sat_period)
        relax = False
    
        def _push(i):
            if removed[i] or removed[nodes[i]['prev']] or removed[nodes[i]['next']]:
                return
            a = nodes[nodes[i]['prev']]['point']
            b = nodes[i]['point']
            c = nodes[nodes[i]['next']]['point']
            t_prev = pd.to_datetime(a['time'])
            t_curr = pd.to_datetime(b['time'])
            t_next = pd.to_datetime(c['time'])
            if not relax and ((t_next - t_curr > gap_thresh) or (t_curr - t_prev > gap_thresh)):
                return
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
                if not relax:
                    relax = True
                    heap.clear()
                    for j in range(n):
                        _push(j)
                    continue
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

def _increaseTrackDistance(ref_obs, dataset, ref_orbits, objp, trackp, rng, chosen_sats=None):
    '''
    Inceases gaps between tracks to obtain a minimum gap.

    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        ref_orbits (Pandas DataFrame): Associated dataframe of orbit state vectors.
        objp (float) Percentage of objects which should contain a long period gap.
        trackp (float): Desired gap size (in percentage of period).
        rng (float): Random seed for reproducability.
        chosen_sats (List): List of satellites to consider for track downsampling. Defaults to None, which allows sat-agnostic downsampling.

    Outputs:
        ref_obs, dataset: Downsampled DataFrames.
        err: Returns 1 if function failed, else 0.
    '''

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
    
    # Remove sats with 2 or fewer obs (don't count)
    counts = sorted_obs['satNo'].value_counts()
    sorted_obs = sorted_obs[sorted_obs['satNo'].isin(counts[counts > 2].index)]
    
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
    if chosen_sats is not None:
        chosen_sats = set(chosen_sats)
        gap_df = gap_df.loc[gap_df.index.intersection(chosen_sats)]
    
    # Satellites with/without sufficient observation gaps
    sufficient_sats = set(gap_df[gap_df['sufficient_gap']].index)
    insufficient_sats = set(gap_df[~gap_df['sufficient_gap']].index)
    
    # Calculate how many satellites should have widened gaps
    total_sats = len(sufficient_sats) + len(insufficient_sats)
    desired_num_wide = int(np.ceil(objp*total_sats))
    
    # Determine how many additional satellites need gap widening
    num_to_prune = max(0, desired_num_wide - len(sufficient_sats))
    num_to_prune = min(num_to_prune, len(insufficient_sats))  # Don't exceed available sats
    
    # --------------------------------------------------------------------
    # Prune observations for selected satellites to widen gaps
    # --------------------------------------------------------------------
    
    dropped_ids = []  # To collect the IDs of removed observations
    
    # Process satellites dynamically until the desired number is met
    grouped_obs = {sat: df for sat, df in ref_obs.groupby('satNo', observed=True)}
    remaining_candidates = list(insufficient_sats)
    successfully_pruned = set()
    
    while len(successfully_pruned) < num_to_prune:
        if not remaining_candidates:
            print("Warning: Could not achieve desired number of satellites with widened gaps. Returning original inputs.")
            return ref_obs, dataset, 1
        
        # Pick a random satellite to try pruning
        sat = rng.choice(remaining_candidates)
        remaining_candidates.remove(sat)
        sat_df = grouped_obs[sat]
    
        # Get the target gap
        target_gap = gap_df.loc[sat, 'target_gap']
        if pd.isna(target_gap) or len(sat_df) < 2:
            continue
    
        total_span = sat_df['obTime'].max() - sat_df['obTime'].min()
        if total_span < target_gap:
            continue
    
        sorted_df = sat_df.sort_values('obTime').reset_index()
        times_np = sorted_df['obTime'].values.astype('datetime64[ns]')
        target_gap_np = target_gap.to_numpy()
        
        # Initialize sliding window algorithm
        min_count = float('inf')
        best_start_idx = None
        best_end_idx = None
        
        # Find minimal count window of exact length target_gap
        for i in range(len(times_np)):
            start_time = times_np[i]
        
            # If even the newest observation is within target_gap, we can stop
            if (times_np[-1] - start_time) < target_gap_np:
                break
        
            # Find the last index within [start_time, start_time + target_gap_np]
            end_time = start_time + target_gap_np
            j = np.searchsorted(times_np, end_time, side='right')  # include obs equal to end_time
        
            count = j - i  # how many obs fall inside this window
        
            if count < min_count:
                min_count = count
                best_start_idx = i
                best_end_idx = j

        to_remove = sorted_df.iloc[best_start_idx:best_end_idx]
        
        # Ensure at least 2 remain after removal
        if len(sorted_df) - len(to_remove) < 3:
            continue  # Cannot perform window increase
        
        # Record success
        total_span = sorted_df['obTime'].max() - sorted_df['obTime'].min()

        dropped_ids.extend(to_remove['id'].tolist())
        successfully_pruned.add(sat)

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
    
    return ref_obs, dataset, 0

def downsampleData(ref_obs, dataset, ref_orbits, orbit_coverage, track_length, obs_count, bins=10, rand=None):
    '''  
    Does best downsampling of a observation dataset given specified parameters.
    
    Args:
        ref_obs (Pandas DataFrame): Dataframe of reference observations.
        dataset (Pandas DataFrame): Associated dataframe of decorrelated observations.
        ref_orbits (Pandas DataFrame): Associated dataframe of orbit state vectors.
        orbit_coverage (Dict): Dictionary of coverage downsample requests in the following form:
            - 'sats': List of sat IDs (leave as None if all requested)
            - 'p_bounds': Tuple of lower and upper percentages in decimal
            - 'p_coverage': Requested max coverage in decimal
        track_length (Dict): Dictionary of track downsample requests in the following form:
            - 'sats': List of sat IDs (leave as None if all requested)
            - 'p_bounds': Tuple of lower and upper percentages in decimal
            - 'p_track': Requested track length in multiples of period
        obs_count (Dict): Dictionary of observation downsample requests in the following form:
            - 'sats': List of sat IDs (leave as None if all requested)
            - 'p_bounds': Tuple of lower and upper percentages in decimal
            - 'obs_max': Requested maximum obs count
        bins (int): Number of bins for time downsampling. Defaults to 10.
        rand (float): Random seed for reproducability. Defaults to None.
        
    Returns:
        ref_obs, dataset: Downsampled DataFrames.
        p_reached: Dictionary containing percentages reached.
    '''
    
    # Set seed if specified
    if rand is not None:
        np.random.seed(rand)
        rng = np.random.default_rng(rand)
    else:
        rng = np.random.default_rng()
        
    # Coverage
    ref_obs, dataset, _ = _lowerOrbitCoverage(ref_obs, dataset, ref_orbits, orbit_coverage['p_bounds'][0], orbit_coverage['p_coverage'], rng, orbit_coverage['sats'])
    # Gaps
    ref_obs, dataset, _ = _increaseTrackDistance(ref_obs, dataset, ref_orbits, track_length['p_bounds'][0], track_length['p_track'], rng, track_length['sats'])
    # Max count
    ref_obs, dataset = _downsampleAbsolute(ref_obs, dataset, ref_orbits, obs_count['p_bounds'][0], obs_count['obs_max'], rand, rng, obs_count['sats'])
    
    # --------------------------------------------------------------------
    # Determine final metrics
    # --------------------------------------------------------------------
    counts = ref_obs['satNo'].value_counts()
    total = ref_obs.loc[
        ref_obs['satNo'].isin(counts[counts > 2].index),
        'satNo'
    ].nunique()
    
    grouped_obs = {sat: df for sat, df in ref_obs.groupby('satNo', observed=True)}
    orb_elems = _orbElems(ref_orbits)
    satIDs = ref_obs["satNo"].dropna().unique()
    
    coverages = {}
    for sat, sat_df in grouped_obs.items():
        if len(sat_df) >= 3:
            coverages[sat], _ = orbitCoverage(sat_df, orb_elems.get(sat))
        else:
            # Cannot define coverage, 2 points is considered low coverage anyway
            coverages[sat] = 0
    cov = sum(v <= orbit_coverage['p_coverage'] for v in coverages.values())
    
    sorted_obs = ref_obs.sort_values(['satNo', 'obTime'])
    sorted_obs['time_diff'] = sorted_obs.groupby('satNo', observed=True)['obTime'].diff()
    max_gaps = sorted_obs.groupby('satNo', observed=True)['time_diff'].max()
    periods = pd.Series({sat: elems['Period'] for sat, elems in orb_elems.items()})
    periods_td = pd.to_timedelta(periods, unit='s')
    gap_exceeds = max_gaps >= (track_length['p_track'] * periods_td)
    gap = gap_exceeds.sum()
    
    count = len([sat for sat in satIDs if len(grouped_obs.get(sat, [])) <= obs_count['obs_max']])
    
    p_reached = (cov/total, gap/total, count/total)
    
    return ref_obs, dataset, p_reached

