"""
Created on Mon July 2 2025

@author: Binyamin J. Stivi
"""

import os, sys, subprocess

# Change the working directory in case it was messed up
os.chdir(os.path.dirname(os.path.abspath(__file__)))


import numpy as np
import pandas as pd
import time as time
import base64
from libraries.dataManipulation import binTracks
#from dataManipulation import binTracks


#import ipywidgets
start_time = time.time()

#initialize orekit and JVM
import orekit
orekit.initVM()

from orekit.pyhelpers import setup_orekit_curdir, absolutedate_to_datetime
setup_orekit_curdir()

from org.orekit.frames import FramesFactory, TopocentricFrame
from org.orekit.estimation.measurements import GroundStation, ObservableSatellite
from org.orekit.estimation.measurements import AngularRaDec, AngularAzEl
from org.orekit.bodies import OneAxisEllipsoid, GeodeticPoint, CelestialBodyFactory
from org.orekit.estimation.iod import IodLambert, IodGibbs, IodGooding, IodGauss 
from org.orekit.time import TimeScalesFactory, AbsoluteDate, DateComponents, TimeComponents
from org.orekit.utils import IERSConventions, Constants, PVCoordinates, PVCoordinatesProvider, AbsolutePVCoordinates
from org.hipparchus.geometry.euclidean.threed import Vector3D, SphericalCoordinates
from org.orekit.orbits import KeplerianOrbit, CartesianOrbit, OrbitType
from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
from org.orekit.propagation import SpacecraftState
from org.orekit.orbits import KeplerianOrbit
from org.orekit.propagation.analytical.tle.generation import FixedPointTleGenerationAlgorithm
from math import radians, pi, degrees, sin, cos, sqrt, acos
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt



def TLEGeneration(ref_obs,ref_sv):
    """
    Takes observations and states and makes crude TLEs out of them
    
    Parameters:
        ref_obs dataframe containing all the observations
        ref_sv dataframe containing all the state vectors
        
    Returns:
       df_output dataframe containing all TLEs
    """


    ################# GRAB FRAMES, DATA, AND GENERATE EARTH BODY
    UTC = TimeScalesFactory.getUTC()                               # Define UTC time scale.
    ECI = FramesFactory.getEME2000()                               # Define ECI reference frame.
    GCRF = FramesFactory.getGCRF()
    ICRF = FramesFactory.getICRF()
    ECEF = FramesFactory.getITRF(IERSConventions.IERS_2010, True)  # Define ECEF reference frame.
    TEME = FramesFactory.getTEME()                                 # Define TEME reference frame. 
    ITRF = ECEF

    R_earth  = Constants.WGS84_EARTH_EQUATORIAL_RADIUS             # Radius of earth
    Mu_earth = Constants.WGS84_EARTH_MU                            # Gravitational parameter of earth
    f_earth  = Constants.WGS84_EARTH_FLATTENING                    # Earth flattening value

    earth = OneAxisEllipsoid(R_earth, f_earth, ITRF)                  # Create earth here.

    #ref_obs = pd.read_csv('./data/ref_obs.csv')
    #ref_obs['obTime'] = pd.to_datetime(ref_obs['obTime'] )
    #ref_sv = pd.read_csv('./data/ref_orbits.csv')
    #ref_sv['epoch'] = pd.to_datetime(ref_sv['epoch'] )

    #df = pd.read_csv('./data/ref_obs.csv')



    binned, _ = binTracks(ref_obs, ref_sv)


    df_output = pd.DataFrame(columns=['NORAD_ID', 'TLE1', 'TLE2',
                                    'meanMotion', 'semiMajorAxis', 'eccentricity', 
                                    'inclination', 'raan', 'epoch', 'bStar', 'meanMotionDot',
                                    'meanMotionDDot', 'origObjectId'
                                    ])

    GEO_check = 82800 # 23 hours in seconds 

    ################### GENERATE STATIC TLE TEMPLATE
    templateLine1 = "1 99999U 23001A   25160.00000000  .00000000  00000-0  00000-0 0  9999"
    templateLine2 = "2 99999  98.0000 000.0000 0001000 000.0000 000.0000 15.00000000  9999"
    # Create TLE template
    templateTLE = TLE(templateLine1, templateLine2)

    fixedPoint = FixedPointTleGenerationAlgorithm() # convert propagated state to TLE

    ########### START OF LOOP
    for j in range(len(binned)):
        satno = binned[j][0]
        period = binned[j][1] # Grab Observation Window
        dataframe = binned[j][2]

        if period > GEO_check:
            min_ob_win = 21600 # 6 hours
        else:
            min_ob_win = 60
        

        ################ Get the first, middle, and end of Observation window
        obs_num= list(range(dataframe.shape[0]))

        z = obs_num[-1]
        y = obs_num[len(obs_num) // 2]
        x = obs_num[0]
        loop = [x,y,z]
        ft = dataframe.iloc[[x, y, z]]


        ################## GRAB TIME OF OBSERVATIONS
        utc = TimeScalesFactory.getUTC()
        dates = []
        for i in range(len(loop)):
            date = pd.to_datetime(ft.at[loop[i],'obTime'])
            absdate = AbsoluteDate(date.year, date.month, date.day,
                                date.hour, date.minute, date.second + date.microsecond / 1e6,
                                utc)
            dates.append(absdate)

        ############ CHECK TO SEE IF OBSERVATION WINDOW IS LONG ENOUGH
        delta_t_seconds = dates[2].durationFrom(dates[0])  # date2 - date1
        #print(delta_t_seconds)
        
        n = 0 
        while delta_t_seconds < min_ob_win:
            #Window is too short
            #print('Window is short!')
            ######### COMBINE 2 WINDOWS TO MAKE A LONGER WINDOW
            #Check to see if another window is available
            n += 1
            if j+n >= len(binned):
                break # PPrevents going over the indexing

            sat_check = binned[j+n][0]
            if j != len(binned) and satno == sat_check:
                dataframe = pd.concat([dataframe,binned[j+n][2] ], axis = 0)
                dataframe = dataframe.sort_values('obTime').reset_index(drop=True)
                #print('Dataframes Stacked')

                ################ Get the first, middle, and end of Observation window
                obs_num= list(range(dataframe.shape[0]))
                z = obs_num[-1]
                y = obs_num[len(obs_num) // 2]
                x = obs_num[0]
                loop = [x,y,z]
                ft = dataframe.iloc[[x, y, z]]

                ################## GRAB TIME OF OBSERVATIONS
                utc = TimeScalesFactory.getUTC()
                dates = []
                for i in range(len(loop)):
                    date = pd.to_datetime(ft.at[loop[i],'obTime'])
                    absdate = AbsoluteDate(date.year, date.month, date.day,
                                        date.hour, date.minute, date.second + date.microsecond / 1e6,
                                        utc)
                    dates.append(absdate)
                delta_t_seconds = dates[2].durationFrom(dates[0])  # date2 - date1
                #print(delta_t_seconds)
            else:
                continue
        #print('dataframe made')
        
        #print(ft.origObjectId)

        obs_sat = ObservableSatellite(1) 

        ############## GRAB AZIMUTH, ELEVATION, AND SIGMA FOR BOTH
        azimuth = []
        elevation =[]
        ground_station = []
        for i in range(len(loop)):
            ################## GRAB STATION POSITION
            LAT = radians(ft.at[loop[i],'senlat'])
            LON = radians(ft.at[loop[i],'senlon'])
            ALT = float(ft.at[loop[i],'senalt'] * 1000)

            ########## CREATE GROUND STATION  AND SATELLITE FOR OREKIT
            ITRF = FramesFactory.getITRF(IERSConventions.IERS_2010, True)  # Define ECEF reference frame.
            station_coord = GeodeticPoint(LAT, LON, ALT)

            station_frame = TopocentricFrame(earth, station_coord, "Marie_" + str(i))

            # Create the ground station.
            ground_station.append(GroundStation(station_frame)) 
            azimuth.append(float(ft.at[loop[i],'azimuth']))
            elevation.append(float(ft.at[loop[i],'elevation']))



        ############### FORMAT ANGLUAR VALUES FOR OREKIT

        # Median sigma of 0.3750 arc seconds. Comes from Alex's research:
        # Check "Smear Explanation, Results, Documentation" on google drive

        sigma = [0.000001818051304,0.000001818051304] #Sigma in Radians
        #sigma = [1.0,1.0] #Sigma in Radians

        baseW  = [1.0, 1.0]

 
        AzEl1 = AngularAzEl(ground_station[0], dates[0], 
                            [float(np.radians(azimuth[0])), float(np.radians(elevation[0]))], sigma, baseW, obs_sat)
        AzEl2 = AngularAzEl(ground_station[1],  dates[1], 
                            [float(np.radians(azimuth[1])), float(np.radians(elevation[1]))], sigma, baseW, obs_sat)
        AzEl3 = AngularAzEl(ground_station[2],  dates[2], 
                            [float(np.radians(azimuth[2])), float(np.radians(elevation[2]))], sigma, baseW, obs_sat)


        ##################### CALCULATE IOD
        Mu = Constants.WGS84_EARTH_MU # Gravitational parameter of Earth
        gooding = IodGooding(Mu)
        try:
            IOD = gooding.estimate(ECI, AzEl1, AzEl2, AzEl3)
            Results = IOD.getPVCoordinates()
        except orekit.JavaError as e:
            print('no IOD Found')
            continue

        # Grab Osc. Keplerian elements
        cartesianOrbit = CartesianOrbit(Results, ECI, dates[1], Mu)
        keplerElements = OrbitType.KEPLERIAN.convertType(SpacecraftState(cartesianOrbit, 1.0).getOrbit())
        #print(keplerElements)
        #print(cartesianOrbit)

        #GENERATE TLE using OREKIT 
        IOD_STATE = SpacecraftState(IOD)
        try:
            IOD_TLE = TLE.stateToTLE(IOD_STATE, templateTLE, fixedPoint)
        except orekit.JavaError as e:
            print('IOD was unusable')
            continue

        ########### ADD RESULTS TO OUTPUT
        ID = str(satno) + str(dates[0]) + str(dates[2])
        ID_encode = base64.b64encode(ID.encode('utf-8'))
        ID_string = ID_encode.decode('utf-8')
        df_output.loc[j,'origObjectId'] = ID_string
        df_output.loc[j,'NORAD_ID'] = satno   
        df_output.loc[j,'TLE1'] = TLE.getLine1(IOD_TLE)
        df_output.loc[j,'TLE2'] = TLE.getLine2(IOD_TLE)
        df_output.loc[j,'meanMotion'] = TLE.getMeanMotion(IOD_TLE)
        df_output.loc[j,'semiMajorAxis'] = TLE.computeSemiMajorAxis(IOD_TLE)
        df_output.loc[j,'eccentricity'] = TLE.getE(IOD_TLE)
        df_output.loc[j,'inclination'] = TLE.getI(IOD_TLE)
        df_output.loc[j,'raan'] = TLE.getRaan(IOD_TLE)
        df_output.loc[j,'epoch'] = TLE.getDate(IOD_TLE)
        df_output.loc[j,'bStar'] = TLE.getBStar(IOD_TLE)
        df_output.loc[j,'meanMotionDot'] = TLE.getMeanMotionFirstDerivative(IOD_TLE)
        df_output.loc[j,'meanMotionDDot'] = TLE.getMeanMotionSecondDerivative(IOD_TLE)


    return df_output





###################### COMAPRE RESULTS WITH UDL
'''
data = pd.read_csv('./data/ref_orbits.csv')
Truth_position = Vector3D(float(data.at[0,'xpos'] * 1000), float(data.at[0,'ypos'] * 1000), float(data.at[0,'zpos'] * 1000))
Truth_velocity = Vector3D(float(data.at[0,'xvel'] * 1000), float(data.at[0,'yvel'] * 1000), float(data.at[0,'zvel'] * 1000))
truth_pv = PVCoordinates(Truth_position, Truth_velocity)


date = pd.to_datetime(data.at[0,'epoch'])
absdate = AbsoluteDate(date.year, date.month, date.day,
                    date.hour, date.minute, date.second + date.microsecond / 1e6,
                    utc)



cartesianOrbit_true = CartesianOrbit(truth_pv, ECI, absdate, Mu)
keplerElements_true = OrbitType.KEPLERIAN.convertType(SpacecraftState(cartesianOrbit_true, 1.0).getOrbit())
print(keplerElements_true)
'''