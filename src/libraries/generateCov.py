import numpy as np
import pandas as pd
import ast

from orekit.pyhelpers import JArray_double2D

# Import Orekit
import orekit
from orekit.pyhelpers import setup_orekit_curdir
from org.orekit.utils import PVCoordinates
from org.orekit.orbits import EquinoctialOrbit, OrbitType, PositionAngleType
from org.orekit.time import AbsoluteDate, DateComponents, TimeComponents, TimeScalesFactory
from org.orekit.frames import FramesFactory
from org.orekit.bodies import CelestialBodyFactory
from orekit import JArray_double

orekit.initVM()
setup_orekit_curdir()
FRAME = FramesFactory.getEME2000()
earth = CelestialBodyFactory.getEarth()
MU_EARTH = earth.getGM()

from org.hipparchus.geometry.euclidean.threed import Vector3D

def _safe_parse_array(x):
    if isinstance(x, (np.ndarray, list)):
        return x
    elif isinstance(x, str):
        return ast.literal_eval(x)
    return np.nan

def _lower_triangular_to_symmetric(lower_vals):
    if not isinstance(lower_vals, (list, np.ndarray)) or len(lower_vals) != 21:
        return np.nan
    mat = np.zeros((6, 6))
    idx = 0
    for row in range(6):
        for col in range(row + 1):
            val = lower_vals[idx]
            mat[row, col] = val
            if row != col:
                mat[col, row] = val
            idx += 1
    return mat

def _datetime_to_orekit_date(dt):
    date = DateComponents(dt.year, dt.month, dt.day)
    time = TimeComponents(dt.hour, dt.minute, dt.second + dt.microsecond * 1e-6)
    utc = TimeScalesFactory.getUTC()
    return AbsoluteDate(date, time, utc)

def _convert_eq_to_cartesian(row):
    try:
        if not row['isEq']:
            return row['cov_matrix']  # Leave unchanged

        # Extract state vector and time (convert km → m)
        r = np.array([row['xpos'], row['ypos'], row['zpos']]) * 1e3
        v = np.array([row['xvel'], row['yvel'], row['zvel']]) * 1e3
        epoch = _datetime_to_orekit_date(row['epoch'])

        r_vec = Vector3D(float(r[0]), float(r[1]), float(r[2]))
        v_vec = Vector3D(float(v[0]), float(v[1]), float(v[2]))
        pv = PVCoordinates(r_vec, v_vec)
        orbit = EquinoctialOrbit(pv, FRAME, epoch, MU_EARTH)

        # Create an empty Array2DRowRealMatrix using its dimensions constructor
        J = J = JArray_double2D(6,6)

        orbit.getJacobianWrtParameters(PositionAngleType.MEAN, J)
        
        J2 = np.zeros((6,6))
        
        for i in range(6):
            temp = JArray_double.cast_(J[i])
            for j in range(6):
                J2[i,j] = temp[j]

        # cov_matrix is in km units: convert to meters
        S = np.diag([1e3] * 6)  # km → m
        cov_m = S @ row['cov_matrix'] @ S.T

        # Apply transformation
        cov_cart_m = J2 @ cov_m @ J2.T

        # Convert back to km
        S_inv = np.diag([1e-3] * 6)
        cov_cart_km = S_inv @ cov_cart_m @ S_inv.T

        return cov_cart_km
    except Exception as e:
        print(f"[ERROR] Covariance conversion failed for row: {e}")
        return np.nan

def generateCov(vectors):
    """
    Generates 6x6 Cartesian covariance matrices using multiprocessing.

    Args:
        vectors (Pandas DataFrame): DataFrame of state vectors from UDL.

    Returns:
        Pandas DataFrame: The inputted DataFrame with an additional "cov_matrix" column.      
    """
    
    # Since UDL has 2 different methods of using covs, filter correctly
    try:
        eqCov = vectors['eqCov'].apply(_safe_parse_array)
        eqCov.name = 'cov'
    except KeyError:
        eqCov = pd.Series([None] * len(vectors), index=vectors.index, name='cov')
    
    try:
        cov = vectors['cov'].apply(_safe_parse_array)
    except KeyError:
        cov = pd.Series([None] * len(vectors), index=vectors.index)
        
    vectors['cov_matrix'] = cov.fillna(eqCov)
    vectors['isEq'] = ~vectors['cov'].notna()
    
    vectors['cov_matrix'] = vectors['cov_matrix'].apply(_lower_triangular_to_symmetric)
    vectors['cov_matrix'] = vectors.apply(_convert_eq_to_cartesian, axis=1)
    
    vectors = vectors.drop(labels='isEq',axis=1)
    return vectors