import numpy as np
import pandas as pd
import ast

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
    
    # Initialize the residuals dictionary
    fit_results = []

    # Loop through each state for the associated orbits or UCTP output dataframes
    for i, row in mode_df.iterrows():

        # Pull epochand state from the dataframes
        t_X = row["epoch"]
        x = row["xpos"]
        y = row["ypos"]
        z = row["zpos"]
        xdot = row["xvel"]
        ydot = row["yvel"]
        zdot = row["zvel"]
        X = np.array([x, y, z, xdot, ydot, zdot]) #.reshape(-1, 1)
        print(X)
        
        # Initialize the satellite parameters
        m = 1000.0
        A = 10.0
        CD = 0
        CS = 0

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

        # Finalize rmse (rads) for current state
        rmse = np.sqrt(rmse / obs.shape[0])

        # Detemine mean and std of residuals for current state
        mu = np.mean(res)
        sigma = np.std(res)
        
        if isinstance(rmse,np.ndarray):
            rmse = rmse[0]

        # Create dictionary of residuals and stats for current state and append to other iterations
        fit_results.append({
            'id': ids.tolist(),
            'Epoch': epochs.tolist(),
            'Residuals': res.squeeze().tolist(),
            'RMSE': rmse,
            'Mean': mu,
            'std': sigma})
        
    # Output the total residuals data frame
    return pd.DataFrame(fit_results)


'''
ref_obs = pd.read_csv('./refObs.csv')
uctp_output = pd.read_csv('./uctpOutput.csv')
associated_orbits = pd.read_csv('./associatedOrbits.csv')

uctp_output['sourcedData'] = uctp_output['sourcedData'].apply(lambda x: np.array(ast.literal_eval(x)))


flag = False
fit_residuals = fitMetrics(ref_obs, uctp_output, 0, flag)
print(fit_residuals["Residuals"])
print(fit_residuals["id"])
'''
