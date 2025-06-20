import numpy as np
import pandas as pd
import os
import json

def ObservationSorting(obs_fp, obs_spec_fp):

    '''
    The following function filters an observations dataframe so thatonly the target ids for a given X are listed
    Inputs:
    obs_fp - file path (csv) of all observations to be sorted
    obs_spec_fp - file path (JSON) of target observations for a specific state vector
    '''
    
    """
    # Get the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Build a full path to the CSV file and JSON file
    obs_path = os.path.join(script_dir, obs_fp)
    obs_spec_path = os.path.join(script_dir, obs_spec_fp)

    # load the JOSN
    with open(obs_spec_path, 'r') as f:
        data_obs = json.load(f)
    """

    # Read files and create data frames
    obs_df = obs_fp #pd.read_csv(obs_path)
    obs_spec_df = obs_spec_fp #pd.DataFrame([data_obs])

    # Pull state and obs IDS from the obs specific data frame
    x = obs_spec_df["xpos"].to_numpy()
    y = obs_spec_df["ypos"].to_numpy()
    z = obs_spec_df["zpos"].to_numpy()
    xdot = obs_spec_df["xvel"].to_numpy()
    ydot = obs_spec_df["yvel"].to_numpy()
    zdot = obs_spec_df["zvel"].to_numpy()
    t_X = obs_spec_df["epoch"]
    obs_spec_ids = obs_spec_df["sourcedData"].iloc[0]
    obs_spec_ids = ['d384415e-fa17-4405-9588-f54a4d51619f', '4b3415c6-ee4a-4142-b189-7b7e4b2e8bc7']
    X = np.array([x, y, z, xdot, ydot, zdot]).reshape(-1, 1)

    # Filter the dataframe to pull the target id measurements
    obs_df_filtered = obs_df[obs_df['id'].isin(obs_spec_ids)]

    # return state
    return X, t_X, obs_df_filtered


def ObservationResiduals(X, t_X, satParams, obs_df, propFunc):
    '''
    The following function propagates X to a list of observation and determines their residuals (great circle distance on unit sphere)
    Inputs:
    X - 6x1 State vector
    tx - datetime object for X
    satParams - list of form [mass, area, CD, CS]
    obs_df - panda dataframe of observations
    propFunc - propagator function to use (MonteCarloPropagation)
    '''
    # Pull epoch, ra, and dec from data frame and convert to numpy arrays
    ids = obs_df["id"]
    epochs = pd.to_datetime(obs_df["obTime"])
    alphas = obs_df["ra"].to_numpy()
    deltas = obs_df["declination"].to_numpy()

    # Convert to nx3 numpy array in the form, epoch, ra, dec
    obs = np.vstack([alphas, deltas]).T

    # Initialize residuals array
    res = np.empty((0, 1))

    # Initialize RMSE
    rmse = 0

    # Call propagator to propagate state to each observation epoch
    for i, row in enumerate(obs):

        # Sort current measurement
        t_obs = epochs[i]
        alpha_obs, delta_obs = row

        # Covert ra and dec to radians
        alpha_obs = np.deg2rad(alpha_obs)
        delta_obs = np.deg2rad(delta_obs)

        # Call propagator to find new state at obs epoch
        X_obs_est = propFunc(X, 0, t_X, t_obs, 0, satParams)

        # Convert to RA and Dec
        x, y, z = X_obs_est[0:3]
        r = np.sqrt(x**2 + y**2 + z**2)
        alpha_obs_est = np.atan2(y, x) % (2*np.pi)
        delta_obs_est = np.arcsin(z / r)

        # Determine great circle residual (unit circle)
        res_temp = abs(np.arccos(np.sin(delta_obs)*np.sin(delta_obs_est) + np.cos(delta_obs)*np.cos(delta_obs_est)*np.cos(alpha_obs - alpha_obs_est)))

        # Compute the RMSE running sum
        rmse += res_temp**2

        # Stack data onto array
        new_row = np.array([res_temp])
        res = np.vstack([res, new_row])

    # Finalize rmse (rads)
    rmse = np.sqrt(rmse / obs.shape[0])

    # Detemine mean and std of residuals
    mu = np.mean(res[:])
    sigma = np.std(res[:])

    # Outputs:
    # res - nx2 nunmpy array containing the epoch and corresponding great circle residual in each column
    # rmse - rmse of all residuals for a given X
    # mu - mean of all residuals for a given X
    # sigma - standard deviation of all residuals for a given X

    # Create output dictionary
    res_df = {
        'id': ids.tolist(),
        'Epoch': epochs.tolist(),
        'Residuals': res,
        'RSME': rmse,
        'Mean': mu,
        'std': sigma
        }
    
    # Output the array of residuals, rmse, mean, and std
    return res_df


X, t_X, df = ObservationSorting('truth_obs.csv', 'UCToutput_LSAS.txt')
res_df = ObservationResiduals(X, t_X, 0, df, 0)
print(res_df["Residuals"])
print(res_df["id"])


