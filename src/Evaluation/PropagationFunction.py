# Function to propagate state vector and covariance using Monte Carlo Simulation with a specified number of sample points
## Inputs:
# stateVector: 6x1 numpy array [x,y,z,vx,vy,vz] in J2000 ECI Frame
# covariance: 6x6 numby array, value is arbitrary if N=0
# initialEpoch: datetime object giving epoch of state vector and covariance
# finalEpoch: datetime object giving epoch to propagate state vector to
# N: number of sample points for Monte Carlo simulation (default=0), no covariance output for N=0
# satelliteParameters: list of [satellite mass,crossSectionalArea,dragCoefficient,solarCoefficient]
# 
## Outputs
# finalStateVector: 6x1 numpy array, state vector at final epoch
# finalCovariance (ifN>1): 6x6 numpy array, covariance of sample points at finalEpoch
# 
## Dependencies
# numpy
# datetime
# orekit - function will initialize orekit VM and load current parameters

#def  MonteCarloPropagation(stateVector,covariance,initialEpoch,finalEpoch,N=0,satelliteMass=1000,crossSectionalArea=13.873,dragCoefficient=0.0,solarCoefficient=0.0345417):
def  MonteCarloPropagation(stateVector,covariance,initialEpoch,finalEpoch,N=0,satelliteParameters = [1000,13.873,0.0,0.0345417]):
        
    import numpy as np
    from datetime import datetime

    #unpack parameters list
    satelliteMass, crossSectionalArea, dragCoefficient, solarCoefficient = satelliteParameters
    # Typecast inputs to floats
    satelliteMass = float(satelliteMass)
    crossSectionalArea = float(crossSectionalArea)
    dragCoefficient = float(dragCoefficient)
    solarCoefficient = float(solarCoefficient)
    # Convert km to meters if necessary (if radius < 100,000)
    if np.linalg.norm(stateVector[0:3]) < 100000:
        stateVector = stateVector * 1000
        covariance = 1e9 * covariance
        convertFlag = True

    # Set up orekit enviornment, import orekit classes
    import orekit
    from orekit.pyhelpers import setup_orekit_curdir

    orekit.initVM()
    setup_orekit_curdir(from_pip_library=True)

    # orekit class imports
    from org.orekit.frames import FramesFactory
    from org.orekit.orbits import CartesianOrbit
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    from org.orekit.utils import Constants, PVCoordinates
    from org.orekit.propagation import SpacecraftState
    from org.orekit.propagation.numerical import NumericalPropagator
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from orekit import JArray_double
    from org.orekit.orbits import OrbitType
    from org.orekit.utils import IERSConventions
    from org.orekit.forces.gravity import NewtonianAttraction
    from org.orekit.forces.gravity import ThirdBodyAttraction
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.models.earth import ReferenceEllipsoid
    from org.orekit.forces.radiation import SolarRadiationPressure, IsotropicRadiationSingleCoefficient
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData
    from org.orekit.models.earth.atmosphere import NRLMSISE00
    from org.orekit.forces.drag import IsotropicDrag
    from org.orekit.forces.drag import DragForce

    # Unused inports (consider removing)
    '''from org.orekit.orbits import PositionAngleType
    from org.orekit.utils import DoubleArrayDictionary
    from org.hipparchus.linear import Array2DRowRealMatrix
    from org.hipparchus.linear import Array2DRowRealMatrix, MatrixUtils # Import MatrixUtils for identity matrix
    from org.orekit.propagation import StateCovarianceMatrixProvider
    from org.orekit.propagation import StateCovariance
    from org.orekit.propagation.integration import AdditionalDerivativesProvider
    from org.orekit.propagation import AdditionalDataProvider'''
    

    # Convert Python datetime to orekit AbsoluteDate
    utc = TimeScalesFactory.getUTC()
    initialAbsDate = AbsoluteDate(
    initialEpoch.year, 
    initialEpoch.month, 
    initialEpoch.day, 
    initialEpoch.hour, 
    initialEpoch.minute, 
    initialEpoch.second + initialEpoch.microsecond / 1e6,  # convert microseconds to fractional seconds
    utc
    )

    finalAbsDate = AbsoluteDate(
    finalEpoch.year, 
    finalEpoch.month, 
    finalEpoch.day, 
    finalEpoch.hour, 
    finalEpoch.minute, 
    finalEpoch.second + finalEpoch.microsecond / 1e6,  # convert microseconds to fractional seconds
    utc
    )


    # define constant(s) and reference frame from orekit
    mu = Constants.WGS84_EARTH_MU
    inertial_frame = FramesFactory.getEME2000() # Or GCRF, J2000, etc.

    #Rotating Reference Earth
    # Preferred: ITRF for WGS84 ellipsoid
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)

    earth = OneAxisEllipsoid(Constants.WGS84_EARTH_EQUATORIAL_RADIUS,
                         Constants.WGS84_EARTH_FLATTENING,
                         itrf)

    # Set up numerical integrator (tolerances can be changed to arguments if needed)
    minStep = 0.0001
    maxStep = 1000.0
    initStep = 60.0
    positionTolerance = 1.0

    # Create Vector3D objects for position and velocity
    initial_position = Vector3D(float(stateVector[0]), float(stateVector[1]), float(stateVector[2]))
    initial_velocity = Vector3D(float(stateVector[3]), float(stateVector[4]), float(stateVector[5]))
    initial_pv = PVCoordinates(initial_position, initial_velocity)
    initial_orbit = CartesianOrbit(initial_pv, inertial_frame, initialAbsDate, mu)
    initial_state = SpacecraftState(initial_orbit,float(satelliteMass))

    # Set tolerances and define integrator type
    tolerances = NumericalPropagator.tolerances(positionTolerance, 
                                            initial_orbit, 
                                            initial_orbit.getType())
    
    integrator = DormandPrince853Integrator(minStep, maxStep, 10e-14, 10e-12)
    '''JArray_double.cast_(tolerances[0]),
        JArray_double.cast_(tolerances[1]))
    integrator.setInitialStepSize(initStep)'''
    
    propagator_num = NumericalPropagator(integrator)
    propagator_num.setOrbitType(OrbitType.CARTESIAN)

    # Define Force Model
    # Earth gravity + harmonics
    gravityProvider = GravityFieldFactory.getNormalizedProvider(120, 120)
    propagator_num.addForceModel(HolmesFeatherstoneAttractionModel(FramesFactory.getITRF(IERSConventions.IERS_2010, True), gravityProvider))
    # Add third-body perturbations
    sun = CelestialBodyFactory.getSun()
    moon = CelestialBodyFactory.getMoon()
    propagator_num.addForceModel(ThirdBodyAttraction(sun))
    propagator_num.addForceModel(ThirdBodyAttraction(moon))
    # Atmospheric Drag
    cswl = CssiSpaceWeatherData("SpaceWeather-All-v1.2.txt")
    atmosphere = NRLMSISE00(cswl, sun, earth)
    isotropic_drag = IsotropicDrag(crossSectionalArea, dragCoefficient)
    drag_force = DragForce(atmosphere, isotropic_drag)
    propagator_num.addForceModel(drag_force)
    # Solar Radiation Pressure
    srp = SolarRadiationPressure(
        CelestialBodyFactory.getSun(),
        earth,
        IsotropicRadiationSingleCoefficient(crossSectionalArea, solarCoefficient)
    )
    propagator_num.addForceModel(srp)

    # Propagate mean state vector
    propagator_num.setInitialState(initial_state)
    finalMeanState = propagator_num.propagate(finalAbsDate)
    pvT = finalMeanState.getPVCoordinates()
    finalStateVector = np.concatenate((np.array(pvT.getPosition().toArray()),np.array(pvT.getVelocity().toArray())))
    # Convert back to km if initial state was given in km
    if convertFlag:
        finalStateVector = 1e-3 * finalStateVector


    # Propagate Monte Carlo Sample points
    if N>1:
        # Sample Points from Initial distribution
        MCpoints = np.random.multivariate_normal(stateVector,covariance,N)
        MCstates = []
        failedProps = 0
        for state_vector in MCpoints:
            try:
                # Set initial state for each sample point
                initial_position = Vector3D(float(state_vector[0]), float(state_vector[1]), float(state_vector[2]))
                initial_velocity = Vector3D(float(state_vector[3]), float(state_vector[4]), float(state_vector[5]))
                initial_pv = PVCoordinates(initial_position, initial_velocity)
                initial_orbit = CartesianOrbit(initial_pv, inertial_frame, initialAbsDate, mu)
                initial_state = SpacecraftState(initial_orbit,float(satelliteMass))
                propagator_num.setInitialState(initial_state)

                # Propagate state and recover state vectors
                finalMCstate = propagator_num.propagate(finalAbsDate)
                pvT = finalMCstate.getPVCoordinates()
                MCstates.append(np.concatenate((np.array(pvT.getPosition().toArray()),np.array(pvT.getVelocity().toArray()))))
            except orekit.JavaError as e:
                failedProps +=1
                continue
        print(failedProps)
        if not MCstates: # Check if MCstates is empty
            #print("All propagations failed")
            finalCovariance = 0
        else:
            finalCovariance = np.cov(np.array(MCstates).transpose())

        # Conver Covariance if necessary
        if convertFlag:
            finalCovariance = 1e-9 * finalCovariance
        # Return final state vector and covariance
        return finalStateVector, finalCovariance
    else:
        return finalStateVector


if __name__ =="__main__":
    from datetime import datetime
    import numpy as np
    testCase=3

    # Arbitrary Values from Orekit Example Files
    if testCase==1:
        initialEpoch = datetime(2025,6,11,12,0,0)
        finalEpoch = datetime(2025,6,11,13,0,0)

        initialState = np.array([7000e3,0,0,0,7500,0])
        initialCov =  np.array([
            [10.0, 0.0, 0.0, 0.0, 0.0, 0.0],   # dx uncertainty (e.g., 10 m^2 variance)
            [0.0, 10.0, 0.0, 0.0, 0.0, 0.0],   # dy
            [0.0, 0.0, 10.0, 0.0, 0.0, 0.0],   # dz
            [0.0, 0.0, 0.0, 0.001, 0.0, 0.0],  # dvx uncertainty (e.g., 0.001 (m/s)^2 variance)
            [0.0, 0.0, 0.0, 0.0, 0.001, 0.0],  # dvy
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.001]   # dvz
        ])

    # Values from UDL, satNo 1328
    if testCase==2:
        initialEpoch = datetime(2025,6,8,8,10,17,342000)
        finalEpoch = datetime(2025,6,8,9,10,17,342000)

        initialState = np.array([-7365971.28111,-1331399.7084,1514249.14205,1976.71138257,-5225.284848027,4472.66176583])
        initialCov =  1e9*np.array([
            [2.79656e-12, -1.66714e-12, 1.3131e-13, 4.48328e-13, -5.45997e-9, -4.98079e-12],   # dx uncertainty (e.g., 10 m^2 variance)
            [-1.66714e-12, 1.15089e-12, 1.37069e-13, -2.02594e-15, 4.86833e-10, 7.70187e-13],   # dy
            [1.3131e-13, 1.37069e-13, 4.68529e-13, 4.36053e-13, -4.55737e-9, -3.56265e-12],   # dz
            [4.48328e-13, -2.02594e-15, 4.36053e-13, 5.70924e-13, -5.5708e-9, -4.50443e-12],  # dvx uncertainty (e.g., 0.001 (m/s)^2 variance)
            [-5.45997e-9, 4.86833e-10, -4.55737e-9, -5.5708e-9, 0.0000647153, 5.25295e-8],  # dvy
            [-4.98079e-12, 7.70187e-13, -3.56265e-12, -4.50443e-12, 5.25295e-8, 4.28811e-11]   # dvz
        ])
        solarCoefficient = 0.0277269
        dragCoefficient = 0.067718
        satelliteMass = 55
        crossSection = 2.996
    

    # Values from Ben's test function satNo 22314
    if testCase == 3:
        initialEpoch=datetime(2024,6,17,22,8,42,425880)
        finalEpoch=datetime(2024,6,18,7,27,12,129134)
        initialState=np.array([-41105.92780995852e3, -9050.561409355181e3, -1809.49929235732e3,0.671176665193438e3,-2.910029484561473e3, -0.741988755546521e3])
        initialCov =  1e9*np.array([
            [2.79656e-12, -1.66714e-12, 1.3131e-13, 4.48328e-13, -5.45997e-9, -4.98079e-12],   # dx uncertainty (e.g., 10 m^2 variance)
            [-1.66714e-12, 1.15089e-12, 1.37069e-13, -2.02594e-15, 4.86833e-10, 7.70187e-13],   # dy
            [1.3131e-13, 1.37069e-13, 4.68529e-13, 4.36053e-13, -4.55737e-9, -3.56265e-12],   # dz
            [4.48328e-13, -2.02594e-15, 4.36053e-13, 5.70924e-13, -5.5708e-9, -4.50443e-12],  # dvx uncertainty (e.g., 0.001 (m/s)^2 variance)
            [-5.45997e-9, 4.86833e-10, -4.55737e-9, -5.5708e-9, 0.0000647153, 5.25295e-8],  # dvy
            [-4.98079e-12, 7.70187e-13, -3.56265e-12, -4.50443e-12, 5.25295e-8, 4.28811e-11]   # dvz
        ])
        satelliteMass = 2511.4
        crossSection = 13.873
        dragCoefficient = 0.0
        solarCoefficient = 0.0345417
        satPar = [satelliteMass,crossSection,dragCoefficient,solarCoefficient]




    finalState = MonteCarloPropagation(initialState,initialCov,initialEpoch,finalEpoch,0, satPar)
    print(finalState)
    #print(finalCov)

    #finalState2,finalCov= MonteCarloPropagation(initialState,initialCov,initialEpoch,finalEpoch,10, satelliteMass, crossSection, dragCoefficient, solarCoefficient)
    #print(finalState2)
    #print(finalCov)


