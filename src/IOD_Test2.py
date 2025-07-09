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
from libraries.dataManipulation import binTracks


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
from org.orekit.estimation.iod import IodLambert, IodGibbs, IodGooding
from org.orekit.time import TimeScalesFactory, AbsoluteDate, DateComponents, TimeComponents
from org.orekit.utils import IERSConventions, Constants, PVCoordinates, PVCoordinatesProvider, AbsolutePVCoordinates
from org.hipparchus.geometry.euclidean.threed import Vector3D, SphericalCoordinates
from org.orekit.data import DataProvidersManager, ZipJarCrawler
from org.orekit.orbits import KeplerianOrbit, CartesianOrbit, OrbitType
from org.orekit.propagation.analytical.tle import TLE, TLEPropagator
from org.orekit.propagation import SpacecraftState

from math import radians, pi, degrees, sin, cos, sqrt, acos
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ref_obs = pd.read_csv('./data/ref_obs.csv')
ref_obs['obTime'] = pd.to_datetime(ref_obs['obTime'] )
ref_sv = pd.read_csv('./data/ref_orbits.csv')
ref_sv['epoch'] = pd.to_datetime(ref_sv['epoch'] )



df = pd.read_csv('./data/ref_obs.csv')


binned, _ = binTracks(ref_obs, ref_sv)


for i in range(len(binned)):
    satno = binned[i][0]
    period = binned[i][1]
    dataframe = binned[i][2]


# Get the first, middle, and end of Observation window
obs_num= list(range(15,45))

z = obs_num[-1]
y = obs_num[len(obs_num) // 2]
x = obs_num[0]
loop = [x,y,z]
ft = df.iloc[[x, y, z]]




################# GRAB FRAMES AND GENERATE EARTH BODY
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

earth = OneAxisEllipsoid(R_earth, f_earth, ITRF)               # Create earth here.

################## GRAB STATION POSITION
LAT = radians(ft.at[y,'senlat'])
LON = radians(ft.at[y,'senlon'])
ALT = float(ft.at[y,'senalt'] * 1000)


################## GRAB TIME OF OBSERVATIONS
utc = TimeScalesFactory.getUTC()
dates = []
for i in range(len(loop)):
    date = pd.to_datetime(ft.at[loop[i],'obTime'])
    absdate = AbsoluteDate(date.year, date.month, date.day,
                        date.hour, date.minute, date.second + date.microsecond / 1e6,
                        utc)
    dates.append(absdate)

    

########## CREATE GROUND STATION  AND SATELLITE FOR OREKIT
ITRF = FramesFactory.getITRF(IERSConventions.IERS_2010, True)  # Define ECEF reference frame.
station_coord = GeodeticPoint(LAT, LON, ALT)

station_frame = TopocentricFrame(earth, station_coord, "Marie")

# Create the ground station.
ground_station = GroundStation(station_frame)

obs_sat = ObservableSatellite(1) 


############## GRAB AZIMUTH, ELEVATION, AND SIGMA FOR BOTH
azimuth = []
elevation =[]
for i in range(len(loop)):
    azimuth.append(float(ft.at[loop[i],'azimuth']))
    elevation.append(float(ft.at[loop[i],'elevation']))



############### FORMAT ANGLUAR VALUES FOR OREKIT

# Median sigma of 0.3750 arc seconds. Comes from Alex's research:
# Check "Smear Explanation, Results, Documentation" on google drive

sigma = [0.000001818051304,0.000001818051304] #Sigma in Radians
sigma = [1.0,1.0] #Sigma in Radians

baseW  = [1.0, 1.0]


AzEl1 = AngularAzEl(ground_station, dates[2], 
                     [float(np.radians(azimuth[2])), float(np.radians(elevation[2]))], sigma, baseW, obs_sat)
AzEl2 = AngularAzEl(ground_station,  dates[1], 
                     [float(np.radians(azimuth[1])), float(np.radians(elevation[1]))], sigma, baseW, obs_sat)
AzEl3 = AngularAzEl(ground_station,  dates[0], 
                     [float(np.radians(azimuth[0])), float(np.radians(elevation[0]))], sigma, baseW, obs_sat)


##################### CALCULATE IOD
Mu = Constants.WGS84_EARTH_MU # Gravitational parameter of Earth
gooding = IodGooding(Mu)
IOD = gooding.estimate(ECI, AzEl1, AzEl2, AzEl3)
Results = IOD.getPVCoordinates()
print(Results)

cartesianOrbit = CartesianOrbit(Results, ECI, dates[1], Mu)
keplerElements = OrbitType.KEPLERIAN.convertType(SpacecraftState(cartesianOrbit, 1.0).getOrbit())
print(keplerElements)



###################### COMAPRE RESULTS WITH UDL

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