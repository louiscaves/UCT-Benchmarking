# Function to incorporate scoring logic

from libraries.orbitCoverage import orbitCoverage
from libraries.propagator import orbit2OE, datetime2AbsDate


def basicScoring(dataset_partnumber, allObs, satData):
    """
    Score satellite observations based on orbital coverage, observation count, and observation timing.

    Parameters:
    - allObs (pd.DataFrame): Observation records with satellite numbers and timestamps.
    - satData (pd.DataFrame): Satellite metadata including TLE lines and HAMR classification.
    - dataset_partnumber (str): Encoded string defining target dataset characteristics.

    Returns:
    - true_flag (str): The tier flag (T1, T2, T3, T4) indicating needed actions for dataset generation.
    - orbElems (dict): Dictionary of orbital elements and derived metrics keyed by satellite number.
    """

    import numpy as np
    import pandas as pd

    uniqueSats = allObs['satNo'].unique()
    results = []

    for sat in uniqueSats:
        if np.isnan(sat):
            continue

        # Filter observations for the current satellite
        satObs = allObs[allObs['satNo'] == sat].copy()
        numObs = len(satObs)

        # Skip if satellite is not in TLE database
        if sat not in satData['satNo'].values:
            continue

        # Extract TLE lines and compute orbital elements
        line1, line2 = satData.loc[satData['satNo'] == 1328, ['line1', 'line2']].values[0]
        orbElems = orbit2OE(line1, line2)

        # Calculate orbital coverage
        coverage, _ = orbitCoverage(satObs, orbElems)
        coverage = float(coverage)
        period = orbElems['Period']

        # Compute max track gap in observation times (normalized by period)
        satObs['obTime'] = pd.to_datetime(satObs['obTime'], format='%Y-%m-%dT%H:%M:%S.%fZ')
        satObs = satObs.sort_values(by='obTime')
        timeDeltas = satObs['obTime'].diff()
        maxGap = timeDeltas.max()

        if not np.isnan(period):
            maxGap = float(maxGap.total_seconds() / period)
        else:
            maxGap = np.nan

        # Classify orbit regime based on semi-major axis
        try:
            a = orbElems['Semi-Major Axis']
        except:
            a = np.nan

        if a < 7871:
            regime = 'LEO'
        elif a > 40000:
            regime = 'GEO'
        elif np.isnan(a):
            regime = 'N/A'
        else:
            regime = 'MEO'

        # Save results
        results.append({
            'satNo': int(sat),
            'numObs': numObs,
            'orbitCoverage': coverage,
            'maxGap': maxGap,
            'regime': regime,
            'orbitalElements': orbElems
        })

    results_df = pd.DataFrame(results)

    # Build orbital elements dictionary for export
    orbElems = {}
    for sat in results:
        oe = sat['orbitalElements']
        satNo = sat['satNo']
        orbElems[satNo] = {
            'Semi-Major Axis': oe['Semi-Major Axis'],
            'Eccentricity': oe['Eccentricity'],
            'Inclination': oe['Inclination'],
            'RAAN': oe['RAAN'],
            'Argument of Perigee': oe['Argument of Perigee'],
            'Mean Anomaly': oe['Mean Anomaly'],
            'Period': oe['Period'],
            'Number of Obs': sat['numObs'],
            'Orbital Coverage': sat['orbitCoverage'],
            'Max Track Gap': sat['maxGap'],
        }

    # === Scoring Summary Metrics ===

    # Identify HAMR targets
    HAMRs = satData[satData.HAMR == 'TRUE'].satNo.tolist()
    numHAMRS = results_df[results_df.satNo.isin(HAMRs)]
    numObj = len(uniqueSats)

    # Orbital coverage thresholds
    stdCovg = 0.01
    lowCovg = 0.001
    stdCovgSats = results_df[results_df.orbitCoverage > stdCovg].satNo.tolist()
    numstdCovg = len(stdCovgSats)
    lowCovgSats = results_df[
        (results_df.orbitCoverage > lowCovg) & (results_df.orbitCoverage < stdCovg)
    ].satNo.tolist()
    numLowCovg = len(lowCovgSats)

    # Track gap categories
    longGap = 2  # threshold: 2 periods
    longGapSats = results_df[results_df.maxGap > longGap].satNo.tolist()
    numLongGap = len(longGapSats)
    stdGapSats = results_df[results_df.maxGap < longGap].satNo.tolist()
    numStdGap = len(stdGapSats)

    # Observation count bins
    lowObsCount = 50
    highObsCount = 150
    lowObsSats = results_df[results_df.numObs <= lowObsCount].satNo.tolist()
    numLowObs = len(lowObsSats)
    stdObsSats = results_df[
        (results_df.numObs > lowObsCount) & (results_df.numObs < highObsCount)
    ].satNo.tolist()
    numStdObs = len(stdObsSats)
    highObsSats = results_df[results_df.numObs >= highObsCount].satNo.tolist()
    numhighObs = len(highObsSats)

    # === Decode dataset part number ===
    partNumber = dataset_partnumber
    targetObjects = partNumber.ObjType
    targetObjPerc = int(partNumber.ObjDist)
    orbitRegime = partNumber.Regime
    eventClass = partNumber.Event
    sensorType = partNumber.SensorType
    targetOrbitCoverage = partNumber.PercentOrb
    targetTrackGap = partNumber.TrackGapPer
    targetObsCount = partNumber.ObsCount
    objectCount = partNumber.ObjCount
    fitSpan = int(partNumber.TimeWindow)



    # Desired object count
    if objectCount == 'S':
        targetNumObj = 40
    elif objectCount == 'H':
        targetNumObj = 80
    elif objectCount == 'L':
        targetNumObj = 10

    # Initialize scoring flags
    T1 = T2covg = T2Gap = T2Obs = T3covg = T3Gap = T3Obs = T4 = False

    # Flag T4: not enough objects available
    enoughObj = numObj > targetNumObj
    if not enoughObj:
        T4 = True

    # === Orbital Coverage Analysis ===
    lowRatio = numLowCovg / targetNumObj
    stdRatio = numstdCovg / targetNumObj

    if targetOrbitCoverage == 'A':  # "All" low coverage
        covgGood = (lowRatio > 0.9) and (stdRatio > (1 - lowRatio))
        if not covgGood:
            T2covg = (lowRatio > 0.9) and enoughObj
            if T2covg:
                dwnCovg = targetNumObj * 0.9 - numLowCovg

    elif targetOrbitCoverage == 'S':  # Split coverage
        covgGood = (lowRatio > 0.5) and (stdRatio > 0.5)
        if not covgGood:
            T2covg = (lowRatio < 0.5) and enoughObj
            if T2covg:
                dwnCovg = targetNumObj * 0.5 - numLowCovg
            T3covg = (stdRatio < 0.5) and enoughObj
            if T3covg:
                dwnSim = targetNumObj * 0.5 - numstdCovg

    elif targetOrbitCoverage == 'N':  # "None" low coverage
        covgGood = (lowRatio > (1 - stdRatio)) and (stdRatio > 0.9)
        if not covgGood:
            T3covg = (stdRatio < 0.9) and enoughObj
            if T3covg:
                dwnSim = targetNumObj * 0.9 - numstdCovg
    else:
        print("Target Coverage Character is not valid")

    # === Track Gap Analysis ===
    longRatio = numLongGap / targetNumObj
    stdRatio = numStdGap / targetNumObj

    if targetTrackGap == 'A':
        gapGood = (longRatio > 0.9) and (stdRatio < (1 - longRatio))
        if not gapGood:
            T2Gap = (longRatio < 0.9) and enoughObj
            if T2Gap:
                dwnGap = targetNumObj * 0.9 - numLongGap

    elif targetTrackGap == 'S':
        gapGood = (longRatio > 0.5) and (stdRatio > 0.5)
        if not gapGood:
            T2Gap = (longRatio < 0.5) and enoughObj
            if T2Gap:
                dwnGap = targetNumObj * 0.5 - numLongGap
            T3Gap = (stdRatio < 0.5) and enoughObj
            if T3Gap:
                simGap = targetNumObj * 0.5 - numStdGap

    elif targetTrackGap == 'N':
        gapGood = (stdRatio > 0.9) and (longRatio > (1 - stdRatio))
        if not gapGood:
            T3Gap = (stdRatio < 0.9) and enoughObj
            if T3Gap:
                simGap = targetNumObj * 0.9 - numStdGap
    else:
        print("Target track gap Character is not valid")

    # === Observation Count Analysis ===
    lowRatio = numLowObs / targetNumObj
    stdRatio = numStdObs / targetNumObj
    highRatio = (numStdObs + numhighObs) / targetNumObj

    if targetObsCount == 'A':
        countGood = (lowRatio > 0.9) and (stdRatio > (1 - lowRatio))
        if not countGood:
            T2Obs = (lowRatio < 0.9) and enoughObj
            if T2Obs:
                dwnObsLow = targetNumObj * 0.9 - numLowObs
                dwnObsStd = 0

    elif targetObsCount == 'S':
        countGood = (lowRatio > 0.5) and (stdRatio > 0.5)
        if not countGood:
            T2Obs = ((lowRatio < 0.5) or ((stdRatio < 0.5) and highRatio > 0.5)) and enoughObj
            if T2Obs:
                dwnObsLow = max([targetNumObj * 0.5 - numLowObs, 0])
                dwnObsStd = max([targetNumObj * 0.5 - numStdObs, 0])
            T3Obs = (highRatio < 0.5) and enoughObj
            if T3Obs:
                simObs = targetNumObj * 0.5 - numStdObs

    elif targetObsCount == 'N':
        countGood = (stdRatio > 0.9) and (lowRatio > (1 - stdRatio))
        if not countGood:
            T2Obs = (highRatio > 0.9) and enoughObj
            if T2Obs:
                dwnObsLow = 0
                dwnObsStd = targetNumObj * 0.9 - numStdObs
            T3Obs = (highRatio < 0.9) and enoughObj
            if T3Obs:
                simObs = targetNumObj * 0.9 - numStdObs
    else:
        print("Target Obs count Character is not valid")

    # === Determine Which Flag to Return ===
    flags = {
        'T1': T1,
        'T2': T2covg or T2Gap or T2Obs,
        'T3': T3covg or T3Gap or T3Obs,
        'T4': T4
    }

    true_flag = next((k for k, v in flags.items() if v), 'T1')
    print(true_flag)
    thresholds = ['T5', 'T4', 'T3', 'T2', 'T1']
    true_flag = thresholds.index(true_flag)
    return true_flag, orbElems


if __name__ == '__main__':
    import pandas as pd

    import orekit
    from orekit.pyhelpers import setup_orekit_curdir
    from datetime import datetime

    orekit.initVM()
    setup_orekit_curdir(from_pip_library=True)


    partNumber = 'H50GEONEOPSSSS03'
    satData = pd.read_csv("../data/satelliteData_Full.csv")
    allObs = pd.read_csv("../data/sampleWindow.csv")

    flag, orbElems = basicScoring(allObs,satData,partNumber)
    print(flag)