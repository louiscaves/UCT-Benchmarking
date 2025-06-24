import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def retrieveResiduals(args):

    # Separate args
    row, ref_obs, propFunc, flag = args

    # Pull epochand state from the dataframes
    t_X = row["epoch"]
    X = np.array([row["xpos"], row["ypos"], row["zpos"], 
                  row["xvel"], row["yvel"], row["zvel"]])
    
    # Initialize the satellite parameters
    m, A, CD, CS = 1000.0, 10.0, 0, 0

    # Initialize filtered ref observations data frame
    ref_obs_filtered = pd.DataFrame()

    # Mode 1: compare ref observations with associated orbits
    if flag:

        # Determine sat params
        m = row["mass"]
        A = row["crossSection"]
        CD = row["dragCoeff"]
        CS = row["solarRadPressCoeff"]

        # Determine satNo for current state
        satNo = row["satNo"]

        # Filter reference obs based on satNo
        ref_obs_filtered = ref_obs[ref_obs['satNo'].isin([satNo])]

    # Mode 2: compare ref observations with entire UCTP output
    else:

        # Pull observation ids for the given state from UCTP output
        uctp_ids = row["sourcedData"]

        # Filter ref observations based on uctp ids
        ref_obs_filtered = ref_obs[ref_obs['id'].isin(uctp_ids)]

    # Sort the observations by chronological order (for efficient propagation)
    ref_obs_filtered = ref_obs_filtered.sort_values(by="obTime").reset_index(drop=True)

    # Define the satellite prameters list for use in propagator
    satParams = [m, A, CD, CS]

    # Pull epoch, ra, and dec from filtered ref observation dataframe
    ids = ref_obs_filtered["id"]
    epochs = pd.to_datetime(ref_obs_filtered["obTime"]).reset_index(drop=True)
    alphas = ref_obs_filtered["ra"].to_numpy()
    deltas = ref_obs_filtered["declination"].to_numpy()

    # Convert to nx2 numpy array in the form ra, dec
    obs = np.vstack([alphas, deltas]).T

    # Initialize residuals array
    res = np.empty((0, 1))

    # Initialize RMSE
    rmse = 0

    # Loop through each observation associated with the current iterations state
    for j, row2 in enumerate(obs):

        # Sort current observation
        t_obs = epochs[j]
        alpha_obs, delta_obs = row2

        # Covert ra and dec to radians
        alpha_obs = np.deg2rad(alpha_obs)
        delta_obs = np.deg2rad(delta_obs)

        # Propagate the state to the current iteration's observation
        X_obs_est = propFunc(X, 0, t_X, t_obs, 0, satParams)
        #X_obs_est = np.array([2, 4, 5, 7, 8, 9]).reshape(-1, 1)

        # Convert propagated state to RA and Dec
        x, y, z = X_obs_est[0:3]
        r = np.sqrt(x**2 + y**2 + z**2)
        alpha_obs_est = np.arctan2(y, x) % (2*np.pi)
        delta_obs_est = np.arcsin(z / r)

        # Determine great circle residual (unit circle)
        res_temp = abs(np.arccos(np.sin(delta_obs)*np.sin(delta_obs_est) + np.cos(delta_obs)*np.cos(delta_obs_est)*np.cos(alpha_obs - alpha_obs_est)))

        # Compute the RMSE running sum
        rmse += res_temp**2

        # Stack data onto array
        new_row = np.array([res_temp])
        res = np.vstack([res, new_row])

        # Define new state at current observation time
        t_X = t_obs
        X = X_obs_est

    # Finalize rmse (rads) for current state
    if obs.shape[0] > 0:
        rmse = np.sqrt(rmse / obs.shape[0]) 

    # Detemine mean and std of residuals for current state
    mu = np.mean(res)
    sigma = np.std(res)
    
    # Force rmse to float type 
    if isinstance(rmse, np.ndarray):
        rmse = rmse[0]

    # Create dictionary of residuals and stats for current state and append to other iterations
    return {
        'id': ids.tolist(),
        'Epoch': epochs.tolist(),
        'Residuals': res.squeeze().tolist(),
        'RMSE': rmse,
        'Mean': mu,
        'std': sigma
    }

def fitMetrics(ref_obs, mode_df, propFunc, flag):
    '''
    The following function determines the fit metrics between propagated 
    observations and a list of reference states. The residuals are determined 
    based on the projection of the great circle distance on the unit circle.
    
    Inputs:
    ref_obs - Dataframe of reference observations
    mode_df - Either the associated_orbits or 
    propFunc - propagator
    flag - Boolean to represent the mode_df used
        --> True  :  use associated_orbits dataframe
        --> False :  use the uctp_output dataframe

    Outputs:
    fit_results - results dataframe containing the ids, epochs, residuals, 
                    rmse, mean, and std for each state tested
    '''
    
    # Define input args for row specifc calc
    args_list = [(row, ref_obs, propFunc, flag) for _, row in mode_df.iterrows()]
    
    # Use parallel processing to find residuals relative to each state concurrently
    with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        fit_results = list(executor.map(retrieveResiduals, args_list))

    # Output the total residuals data frame
    return pd.DataFrame(fit_results)

'''
ref_obs = pd.read_csv('ref_obs.csv')
#uctp_output = pd.read_csv('../data/uctpOutput.csv')
associated_orbits = pd.read_csv('associated_orbits.csv')

#uctp_output['sourcedData'] = uctp_output['sourcedData'].apply(lambda x: np.array(ast.literal_eval(x)))


flag = True
fit_residuals = fitMetrics(ref_obs, associated_orbits, 0, flag)
#print(fit_residuals["Residuals"])
#print(fit_residuals["id"])
'''
