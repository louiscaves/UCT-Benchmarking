# -*- coding: utf-8 -*-
"""
Created on Fri Jun  6 08:51:11 2025

@author: Gabriel Lundin
"""

import requests, base64, warnings, pandas as pd, re, datetime, asyncio, aiohttp, time, numpy as np, ast

# Because HTTPS is annoying
def _supress_warn():
    warnings.filterwarnings('ignore', message='Unverified HTTPS request')

def UDL_token_gen(username,password):
    """
    Generates a UDL token with your login information if you don't already have one.
    WARNING: This function is not encrypted. If your login is sensitive, PLEASE MANUALLY GENERATE YOUR TOKEN.

    Args:
        username (string): Your UDL username.
        password (string): Your UDL password.

    Returns:
        string: Your UDL Base64 token for login.

    Raises:
        TypeError: If either input is not a string.
    """
    
    if not all(isinstance(var, str) for var in [username, password]):
        raise TypeError(f"Username and password must be strings, got types {type(username).__name__} and {type(password).__name__} instead.")
    return base64.b64encode((username+":"+password).encode('utf-8')).decode("ascii")

def spacetrack_token_gen(username,password):
    """
    Generates a Space-Track token with your login information.
    This is specific to this API integration and cannot be generated on Space-Track's website.

    Args:
        username (string): Your Space-Track username.
        password (string): Your Space-Track password.

    Returns:
        dict: Your Space-Track token for login.

    Raises:
        TypeError: If either input is not a string.
    """
    
    if not all(isinstance(var, str) for var in [username, password]):
        raise TypeError(f"Username and password must be strings, got types {type(username).__name__} and {type(password).__name__} instead.")
    return {'identity': username, 'password': password}


def UDL_query(token, service, params, count=False, history=False):
    """
    Performs a UDL search using the given parameters.

    Args:
        token (string): Your UDL Base64 login token. If you don't have one, use UDL_token_gen or the Utilities page of the UDL Help site.
        service (string): The service requested from UDL.
        params (dict): A dictionary of search parameters in the form {'parameter': 'value'}. The following symbols are accepted before value (for equal, leave prefix blank):
            '~value': not equal
            '*value*': like
            '>value': greater than or equal to
            '<value': less than or equal to
            'value1..value2': between
            'value1,value2': in
        Specific parameters valid for all queries are:
            sort: 'value,ASC/DESC'
            maxResults: 'amount'
            fistResult: 'amount' (offsets search)
            columns: 'value1,value2' (constrains result columns)
        For time-based values, the following format is required: 'YYYY-MM-DDTHH:MM:SS.sZ'. Note that the quantity of 's' depends on your service and parameter.
        count (bool): If True, returns a count query instead of a data one. Defaults to False. 
        history (bool): If True, uses the History Rest API instead of the standard Rest API. Defaults to False.

    Returns:
        Pandas DataFrame: The results of your query (count = False)
        int: The count for your query (count = True)

    Raises:
        TypeError: If input types are incorrect.
        HTTPError: If query fails.
    """
    
    _supress_warn()
    
    if not (isinstance(token,str) and isinstance(service,str) and isinstance(params,dict) and isinstance(count,bool) and isinstance(history,bool)):
        raise TypeError(f"Expected (string, string, dict, bool, bool), got ({type(token).__name__}, {type(service).__name__}, {type(params).__name__}, {type(count).__name__}, {type(history).__name__}) instead.")
    
    basicAuth = "Basic " + token

    url = "https://unifieddatalibrary.com/udl/" + service.lower()
    if history:
        url = url + "/history"
    if count:
        url = url + "/count"
    
    resp = requests.get(url, 
                          headers={'Authorization':basicAuth}, 
                          params=params,
                          verify=False)
    
    if resp.status_code != 200:
        raise requests.exceptions.HTTPError(resp, "Query failed; double-check login info, service, and parameters.")
    
    if not count:
        return pd.DataFrame(resp.json())
    else:
        return resp.json()
    
def parse_TLE(line1, line2):
    """
    Parses a TLE given in standard UDL form.

    Args:
        line1, line2 (string): lines 1 and 2 of a TLE

    Returns:
        dict: A dict containing the TLE information in the following format:
            'NORAD_ID': int
            'classification': string
            'COSPAR_ID': string
            'epoch': datetime
            'BC': float
            'n_ddot': float
            'B_star': float
            'ephemeris_type': int,
            'elset_num': int
            'inclination': float
            'RAAN': float
            'eccentricity': float
            'perigee': float
            'mean_anomaly': float
            'mean_motion': float
            'rev_num': int

    Raises:
        TypeError: If inputs are not strings.
    """
    
    if not all(isinstance(var, str) for var in [line1, line2]):
        raise TypeError(f"TLE lines must be strings, got types {type(line1).__name__} and {type(line2).__name__} instead.")
    
    TLE = line1 + " " + line2
    lines = TLE.split()

    elset = {
        'NORAD_ID': int(lines[1][0:-1]),
        'classification': lines[1][-1],
        'COSPAR_ID': lines[2],
        'BC': float(re.sub(r'([+-]\d+)([+-]\d+)', r'\1e\2', lines[5])),
        'n_ddot': float(re.sub(r'([+-]\d+)([+-]\d+)', r'\1e\2', lines[5])),
        'B_star': float(re.sub(r'([+-]\d+)([+-]\d+)', r'\1e\2', lines[6])),
        'ephemeris_type': int(lines[7]),
        'elset_num': int(lines[8][0:-1]),
        'inclination': float(lines[11]),
        'RAAN': float(lines[12]),
        'eccentricity': float(lines[13])/(10**7),
        'perigee': float(lines[14]),
        'mean_anomaly': float(lines[15]),
        'mean_motion': float(lines[16][0:11]),
        'rev_num': int(lines[16][11:-1])
        }

    year = int(lines[3][0:2])
    if year > 56:
        year += 1900
    else:
        year += 2000

    elset['epoch'] = datetime.datetime(year, 1, 1) + datetime.timedelta(days=float(lines[3][2:]) - 1)
    
    return elset

def spacetrack_query(token, params, request="satcat", controller='basicspacedata'):
    """
    Performs a Space-Track search using the given parameters.

    Args:
        token (dict): Your Space-Track login token. If you don't have one, use spacetrack_token_gen.
        params (dict): A dictionary of search parameters in the form {'parameter': 'value'}. The following symbols are accepted before value (for equal, leave prefix blank):
            '<>value': not equal
            '~~value': like
            '^value': like (after value only)
            '>value': greater than or equal to
            '<value': less than or equal to
            'value1--value2': between
            'value1,value2': or
        Specific parameters valid for all queries are:
            orderby: 'VALUE asc/desc' (VALUE must be all caps)
            metadata: 'true'
            emptyresult: 'show'
        For time-based values, the following format is required: 'YYYY-MM-DD'. 
        request (string): The request class desired from Space-Track. Defaults to "satcat".
        controller (string): The controller requested from Space-Track. Defaults to "basicspacedata"

    Returns:
        Pandas DataFrame: The results of your query.

    Raises:
        TypeError: If input types are incorrect.
        HTTPError: If login or query fails.
    """
    
    _supress_warn()
    
    if not (isinstance(token,dict) and isinstance(controller,str) and isinstance(params,dict) and isinstance(request,str)):
        raise TypeError(f"Expected (dict, dict, string, string), got ({type(token).__name__}, {type(params).__name__}, {type(request).__name__}, {type(controller).__name__}) instead.")
    
    uriBase = "https://www.space-track.org"
    requestLogin = "/ajaxauth/login"
    requestCmdAction = "/" + controller + "/query" 
    requestFind = "/class/" + request
    requestFind.join(f"/{k.upper()}/{v}" for k, v in params.items())
    
    if any(k.lower() == "format" for k in params):
        params = {k: v for k,v in params.items() if k.lower() != "format"}

    with requests.Session() as session:
        resp = session.post(uriBase + requestLogin, data = token)
        if resp.status_code != 200:
            raise requests.exceptions.HTTPError(resp, "Login failed; double-check login info.")
        
        resp = session.get(uriBase + requestCmdAction + requestFind)
        if resp.status_code != 200:
            if resp.status_code == 500:
                raise requests.exceptions.HTTPError(resp, "Query failed due to throttle limit (500); please slow down!")
            if resp.status_code == 401:
                raise requests.exceptions.HTTPError(resp, "Query failed due to bad credentials (401).")
            else:
                raise requests.exceptions.HTTPError(resp, "Query failed for unknown reason (" + str(resp.status_code) + "); double-check search parameters.")
        
        session.close()
    return pd.DataFrame(resp.json())

def discosweb_query(token, params, data='objects', version=2):
    """
    Performs an ESA Discosweb search using the given parameters.

    Args:
        token (string): Your ESA Discosweb access token. If you don't have one, generate one at https://discosweb.esoc.esa.int/tokens.
        params (dict): A string of search parameters in the form "searchTerm1&searchTerm2". Please read https://discosweb.esoc.esa.int/apidocs/v2 for formatting.
        data (string): The requested data type from Discosweb. Defaults to "objects".
        version (int): The requested Discosweb API version. Defaults to version 2.

    Returns:
        Pandas DataFrame: The results of your query.

    Raises:
        TypeError: If input types are incorrect.
        HTTPError: If login or query fails.
    """
    
    if not (isinstance(token,str) and isinstance(data,str) and isinstance(params,str) and isinstance(version,int)):
        raise TypeError(f"Expected (string, string, string, int), got ({type(token).__name__}, {type(params).__name__}, {type(data).__name__}, {type(version).__name__}) instead.")
    
    URL = 'https://discosweb.esoc.esa.int'
    
    auth = {'Authorization': f'Bearer {token}', 'DiscosWeb-Api-Version':  str(version)}
    
    resp = requests.get(
        f'{URL}/api/{data}',
        headers=auth,
        params={'filter':params},
        )
    
    if resp.status_code != 200:
        if resp.status_code == 429:
            raise requests.exceptions.HTTPError(resp, "Query failed due to API rate limit (429). Slow down!")
        else:
            raise requests.exceptions.HTTPError(resp, "Query failed for unknown reason ("+str(resp.status_code)+"); double-check login info and query parameters.")
    return pd.DataFrame(resp.json()["data"])

def celestrak_satcat():
    """
    Grabs the entire CelesTrak satcat. Probably very slow.

    Returns:
        Pandas DataFrame: The sat cat.
    """
    
    URL = 'https://celestrak.org/pub/satcat.csv'
    
    return pd.read_csv(URL)

def celestrak_query(params, table='gp'):
    """
    Performs a CelesTrak search using the given parameters.

    Args:
        params (dict): A dictionary of search parameters in the form {'parameter': 'value'}. Inequalities are not accepted for this type of query.
        table (string): The requested CelesTrak database, either gp variants or satcat. Defaults to "gp".

    Returns:
        Pandas DataFrame: The results of your query.

    Raises:
        TypeError: If input types are incorrect.
        HTTPError: If query fails.
    """
    
    if not (isinstance(params,dict) and isinstance(table,str)):
        raise TypeError(f"Expected (dict, string), got ({type(params).__name__}, {type(table).__name__}) instead.")
    
    if table.lower() == "satcat":
        URL = 'https://celestrak.org/satcat/records.php'
    else:
        URL = "https://celestrak.org/NORAD/elements/"+table.lower()+".php"
    
    params = {k.upper(): v for k,v in params.items() if k.upper() != "FORMAT"}
    
    params["FORMAT"] = "JSON"
    
    resp = requests.get(
        URL,
        params=params,
        )
    
    if resp.status_code != 200:
        raise requests.exceptions.HTTPError(resp, "Query failed for unknown reason ("+str(resp.status_code)+"); double-check query parameters.")
    return pd.DataFrame(resp.json())



def datetime_to_UDL(time,micro=6):
    """
    Converts a datetime object to UDL formatting.

    Args:
        time (datetime.datetime): Time you wish to convert.
        micro (int): Amount of fraction-second precision needed. Max and defaults to 6.

    Returns:
        String: UDL-formatted timestamp.

    Raises:
        TypeError: If input types are incorrect.
    """
    
    if not isinstance(micro,int):
        raise TypeError(f"Expected micro to  be an int, got {type(micro).__name__}) instead.")
    
    micro = max(micro,6)
        
    return time.strftime("%Y-%m-%dT%H:%M:%S.") + str(time.microsecond)[0:micro] + "Z"
    
def UDL_to_datetime(time):
    """
    Converts a UDL formatted timestamp to a datetime object.

    Args:
        time (string): Timestamp you wish to convert.

    Returns:
        datetime.datetime: Datetime object.

    Raises:
        TypeError: If input types are incorrect.
    """
        
    return datetime.datetime.strptime(time,"%Y-%m-%dT%H:%M:%S.%fZ")
    
'''
def run_parallel_UDL_queries(token, service, params_list, dt):
    """
    Performs an async batch of UDL searchs using the given parameters. 
    Does not support History API calls or count calls.

    Args:
        token (string): Your UDL Base64 login token. If you don't have one, use UDL_token_gen or the Utilities page of the UDL Help site.
        service (string): The service requested from UDL.
        params_list (list): A list of params sent into UDL_query. Read that documentation for more information.
        dt (float): Rate limit for UDL calls in seconds.

    Returns:
        Pandas DataFrame: The results of your queries concated

    Raises:
        TypeError: If input types are incorrect.
        HTTPError: If a query fails.
    """

    coro = _async_batch_query(token, service, params_list, dt)
    
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    
    if loop and loop.is_running():
        if inspect.iscoroutinefunction(run_parallel_UDL_queries):
            return coro
        else:
            import nest_asyncio
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
    else:
        return asyncio.run(coro)

async def _async_batch_query(token, service, params_list, dt) -> pd.DataFrame:
    rate_lock = asyncio.Lock()
    tasks = [_call_with_rate_limit(token, service, p, dt, rate_lock) for p in params_list]
    results = await asyncio.gather(*tasks)
    return pd.concat(results, ignore_index=True)

async def _call_with_rate_limit(token, service, params, dt, rate_lock):
    async with rate_lock:
        start = time.time()
        df = await asyncio.to_thread(UDL_query, token, service, params)
        elapsed = time.time() - start
        await asyncio.sleep(max(0, dt - elapsed))  # Ensure dt between call *starts*
        return df
'''

async def _async_UDL_query(token, service, params, count=False, history=False):
    """
    Async version of UDL_query using aiohttp.
    """
    if not (isinstance(token, str) and isinstance(service, str) and
            isinstance(params, dict) and isinstance(count, bool) and isinstance(history, bool)):
        raise TypeError(f"Expected (string, string, dict, bool, bool), got "
                        f"({type(token).__name__}, {type(service).__name__}, "
                        f"{type(params).__name__}, {type(count).__name__}, {type(history).__name__})")

    base_url = "https://unifieddatalibrary.com/udl/"
    url = base_url + service.lower()
    if history:
        url += "/history"
    if count:
        url += "/count"

    headers = {"Authorization": "Basic " + token}

    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=headers, params=params, ssl=False) as response:
            if response.status != 200:
                raise aiohttp.ClientResponseError(
                    request_info=response.request_info,
                    history=response.history,
                    status=response.status,
                    message="Query failed; double-check login info, service, and parameters."
                )
            data = await response.json()
            return data if count else pd.DataFrame(data)

async def _batch_UDL_query(token, service, params_list, dt=1.0, count=False, history=False):
    """
    Internal wrapper for multiple _async_UDL_query() calls
    """
    results = []

    async def limited_query(index, params):
        await asyncio.sleep(index * dt)
        return await _async_UDL_query(token, service, params, count, history)

    tasks = [limited_query(i, p) for i, p in enumerate(params_list)]
    results = await asyncio.gather(*tasks)

    return sum(results) if count else pd.concat(results, ignore_index=True)

def async_UDL_batch_query(token, service, params_list, dt=0.1, count=False, history=False):
    """
    Performs an async batch of UDL searchs using the given parameters. 

    Args:
        token (string): Your UDL Base64 login token. If you don't have one, use UDL_token_gen or the Utilities page of the UDL Help site.
        service (string): The service requested from UDL.
        params_list (list): A list of params sent into UDL_query. Read that documentation for more information.
        dt (float): Rate limit for UDL calls in seconds. Defaults to 1 second.
        count (bool): If True, returns a count query instead of a data one. Defaults to False. 
        history (bool): If True, uses the History Rest API instead of the standard Rest API. Defaults to False.

    Returns:
        Pandas DataFrame: The results of your queries concated (count = False)
        int: The sum of all query counts (count = True)

    Raises:
        TypeError: If input types are incorrect.
        ClientResponseError: If a query fails.
    """
    try:
        return asyncio.run(_batch_UDL_query(token,service,params_list,dt,count,history))
    except RuntimeError as e:
        if "asyncio.run() cannot be called from a running event loop" in str(e):
            import nest_asyncio
            nest_asyncio.apply()
            return asyncio.get_event_loop().run_until_complete(
                _batch_UDL_query(token,service,params_list,dt,count,history)
            )
        else:
            raise

def generate_dataset(UDL_token, ESA_token, satIDs,timeframe,timeunit,dt=0.1,max_datapoints=0,endTime='now',elsetMode=False):
    """
    Generates a benchmark  dataset given satellites and various parameters.
    
    Args:
        UDL_token (string): Your UDL Base64 login token. If you don't have one, use UDL_token_gen or the Utilities page of the UDL Help site.
        ESA_token (string): Your ESA Discosweb access token. If you don't have one, generate one at https://discosweb.esoc.esa.int/tokens.
        satIDs (numpy Array): List of satellites you wish to pull obs from.
        timeframe (int): Timespan of sweep.
        timeunit (string): Unit of timeframe.
        dt (float): Rate limit for UDL calls in sec. Please check EULA or contact Bluestack before making this very small. Defaults to 0.1.
        max_datapoints (int): If > 0, limit of obs data return per satellite, returning newest obs. Defaults to 0 (disabled), max 10000.
        endTime (datetime.datetime): Sets the end time of the data timespan. Defaults to 'now' which sets end to current time.
        elsetMode (bool): If True, returns elsets on orbitTruthData. Else, returns state vectors. Defaults to False.
        
    Returns:
        Pandas DataFrame: A dataset of "uct" observations.
        Pandas DataFrame: The truth observations, matched using "id" field. 
        Pandas DataFrame: The truth orbits of requested satellites.
        Array (int): All satellites that were actually obtained.
        Dict: Various runtime data.
        
    Raises:
        TypeError: If input types are incorrect.
        HTTPError/ClientResponseError: If a query fails.
    """

    # Start timing the entire operation
    start_time = time.perf_counter()
    
    # Determine the time window for observation data based on the user-specified endTime
    if endTime != 'now':
        # Construct a UDL time range string from (endTime - timeframe) to endTime
        sweep_time = datetime_to_UDL(endTime - pd.Timedelta(**{timeunit: timeframe})) + '..' + datetime_to_UDL(endTime)
    else:
        # Use relative time if 'now' is specified
        sweep_time = '>now-' + str(timeframe) + ' ' + timeunit
    
    # Prepare a list of parameter dictionaries for each satellite to query observation data
    params_list = [{
        "satNo": str(ID),
        "obTime": sweep_time,
        "uct": "false",  # Only real (non-UCT) data
        "dataMode": "REAL",
        "maxResults": max_datapoints
    } for ID in satIDs]
    
    # Remove 'maxResults' if the user disabled the limit (<= 0)
    if max_datapoints <= 0:
        params_list = [{k: v for k, v in d.items() if k != "maxResults"} for d in params_list]
    
    # Perform asynchronous UDL query for observational truth data
    obsTruthData = async_UDL_batch_query(UDL_token, "eoobservation", params_list, dt)
    
    # Convert observation times to datetime objects
    obsTruthData["obTime"] = [UDL_to_datetime(t) for t in obsTruthData["obTime"]]
    
    # Cull satIDs list to only include those for which data was actually returned
    requested_sats = len(satIDs)
    satIDs = obsTruthData["satNo"].unique()
    obs_sats = len(satIDs)
    
    # Compute elapsed time for the observation query step
    obs_elapsed_time = time.perf_counter() - start_time
    
    # If elset mode is enabled, get TLEs for each satellite
    if elsetMode:
        # Use "current" call if allowed, else grab individuals
        if endTime == 'now':
            orbitTruthData = UDL_query(UDL_token, "elset/current", {
                "satNo": ",".join(map(str, satIDs)),
            })
        else:
            params_list = [{
                "satNo": str(ID),
                "epoch": sweep_time,
                "uct": "false",
                "dataMode": "REAL",
                "sort": "epoch,DESC",
                "maxResults": 1
            } for ID in satIDs]
            orbitTruthData = async_UDL_batch_query(UDL_token, "elset", params_list, dt)
        # Parse TLEs into usable orbital elements
        orbitTruthData["elset"] = orbitTruthData.apply(lambda row: parse_TLE(row['line1'], row['line2']), axis=1)
    else:
        # If not using TLEs, required to do batch call (no access to statevector/current)
        params_list = [{
            "satNo": str(ID),
            "epoch": sweep_time,
            "uct": "false",
            "dataMode": "REAL",
            "sort": "epoch,DESC",
        } for ID in satIDs]
        
        orbitTruthData = async_UDL_batch_query(UDL_token, "statevector", params_list, dt)
    
        # Remove duplicate state vectors and prioritize ones with covariance
        if orbitTruthData['satNo'].nunique() < len(orbitTruthData):
            df = orbitTruthData.copy()
            # Create helper column to track presence of covariance
            cov_sources = ['eqCov', 'cov']
            df['has_cov'] = np.any(
                [df[col].notna() if col in df.columns else pd.Series(False, index=df.index) for col in cov_sources],
                axis=0
            )
            df_sorted = df.sort_values(by='epoch', ascending=False)
    
            # Select latest row with valid covariance if available, otherwise just the latest
            def _select_row(group):
                valid_rows = group[group['has_cov']]
                if not valid_rows.empty:
                    return valid_rows.iloc[0]
                else:
                    return group.iloc[0]
    
            orbitTruthData = df_sorted.groupby('satNo', group_keys=False).apply(_select_row)
            orbitTruthData = orbitTruthData.reset_index(drop=True)
            orbitTruthData.drop(columns='has_cov', inplace=True, errors='ignore')
    
    # Convert epoch times to datetime
    orbitTruthData["epoch"] = [UDL_to_datetime(t) for t in orbitTruthData["epoch"]]
    
    # Format drag coeff and solar rad coeff correctly
    cols_to_fill = ['dragCoeff', 'solarRadPressCoeff']
    for col in cols_to_fill:
        if col not in orbitTruthData.columns:
            orbitTruthData[col] = 0
        else:
            orbitTruthData[col] = orbitTruthData[col].fillna(0)
    
    # If a satellite has no orbit data, drop it from list and obs
    satIDs = orbitTruthData["satNo"].unique()
    orbit_sats = len(satIDs)
    obsTruthData = obsTruthData[obsTruthData['satNo'].isin(satIDs)]
    
    # Obtain mass and cross-sectional area from Discosweb
    params = (
        "in(satno,(" +
        ",".join(map(str, satIDs)) +
        "))"
        )
    resp = discosweb_query(ESA_token, params)
    
    # Only interested in mass and area
    keys = ['satno','mass','xSectAvg']
    supp_data = pd.DataFrame([{k: d.get(k) for k in keys} for d in resp['attributes']])
    # Rename columns for consistency with orbitTruthData
    supp_data = supp_data.rename(columns={'satno': 'satNo', 'xSectAvg': 'crossSection'})
    # Fill any missing values with 0
    supp_data = supp_data.fillna(0)
    # Merge into main dataset, ensuring no info is lost
    orbitTruthData = pd.merge(orbitTruthData, supp_data, on='satNo', how='left')
    orbitTruthData = orbitTruthData.fillna({
        'mass': 0,
        'crossSection': 0
    })
    
    # Compute elapsed time for orbit query step
    orbit_elapsed_time = time.perf_counter() - obs_elapsed_time - start_time
    
    # Generate final dataset from observation data
    dataset = obsTruthData.copy()
    dataset["uct"] = True  # Mark these as UCT/"unknown" points
    
    # Remove metadata columns that might identify data (silently ignore if any are missing)
    dataset = dataset.drop(columns=['satNo', 'idOnOrbit', "origObjectId", "rawFileURI", "createdAt", "trackId", "has_cov"], errors='ignore')
    
    # Shuffle the dataset for good measure
    dataset = dataset.sample(frac=1).reset_index(drop=True)
    
    # Compute total elapsed time
    total_elapsed_time = time.perf_counter() - start_time
    
    # Collect and return all performance outputs
    performance_data = {
        "Observation Collection Time": obs_elapsed_time,
        "Orbit Collection Time": orbit_elapsed_time, 
        "Total Runtime": total_elapsed_time,
        "Desired Satellite Count": requested_sats,
        "Satellites with Observations": obs_sats,
        "Observed Satellites with Orbit Information": orbit_sats}
    
    return dataset, obsTruthData, orbitTruthData, satIDs, performance_data

def generateCov(vectors):
    '''
    Generates 6x6 covariance matrices for a dataframe of vectors. This modifies in place!
    
    Args:
        vectors (Pandas DataFrame): DataFrame of state vectors from UDL.
    
    Returns:
        Pandas DataFrame: The inputted DataFrame with an additional "cov_matrix" column.      
    '''
    
    def _safe_parse_array(x):
        if isinstance(x, (np.ndarray, list)):
            return x
        elif isinstance(x, str):
            return ast.literal_eval(x)
        return np.nan
    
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
        
    
    def _columnwise_upper_to_symmetric(upper_vals):
        mat = np.zeros((6, 6))
        
        idx = 0
        for col in range(6):
            for row in range(col + 1):  # up to and including diagonal
                val = upper_vals[idx]
                mat[row, col] = val
                if row != col:
                    mat[col, row] = val
                idx += 1
        
        return mat
    
    vectors['cov_matrix'] = vectors['cov_matrix'].apply(_columnwise_upper_to_symmetric)
    
    return vectors