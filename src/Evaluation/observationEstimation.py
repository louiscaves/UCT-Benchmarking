import numpy as np
#from MonteCarloPropagationFunction import MonteCarloPropagation

def ObservationResiduals(X, tx, obs):
    
    # Initialize propagated ra and dec array
    res = np.empty((0, 2))

    # Initialize RMSE
    rmse = 0

    # Call propagator to propagate state to each observation epoch
    for row in obs:

        # Sort current measurement
        t_obs, alpha_obs, delta_obs = row

        # Sort epochs
        t0 = min(tx, t_obs)
        tf = max(tx, t_obs)

        # Call propagator to find new state at obs epoch
        #X_obs_est = MonteCarloPropagation(X, 0, t0, tf, 0, satelliteMass = 0, satelliteArea = 0, CD = 0, CS = 0)
        X_obs_est = np.array([1, 1, 1, 2, 2, 2])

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
        new_row = np.array([t_obs, res_temp])
        res = np.vstack([res, new_row])

    # Finalize rmse (rads)
    rmse = np.sqrt(rmse / obs.shape[0])

    # Detemine mean and std of residuals
    mu = np.mean(res[:, 1])
    sigma = np.std(res[:, 1])
    
    # std, mean of residuals, rsme
    return res, rmse, mu, sigma
    
res, rmse, mu, sigma = ObservationResiduals(np.array([4, 2, -2]), 5, np.array([[1, np.pi, -np.pi/4],[2, 2*np.pi/3, -np.pi/3],[3, np.pi/3, np.pi/3]]))
print(res)
print(rmse)
print(mu)
print(sigma)

