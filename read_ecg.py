
#%%

# Imports
# compat
from __future__ import absolute_import, division, print_function
from six.moves import range, zip

# 3rd party
import math
import numpy as np 
import scipy.signal as ss
import matplotlib.pyplot as plt
import matplotlib as mpl
import biosppy as bp 
from scipy import stats, integrate

# local
import biosppy.signals.tools as st
import biosppy.signals as plotting 
import biosppy.signals as utils 
from biosppy.inter_plotting import ecg as inter_plotting
from scipy.signal import argrelextrema

# Load file
fs = 1000. # Hz
ecg_op3 = np.loadtxt('resources/ecg_op3.csv')


# BioSPPy
bp.signals.ecg.ecg(ecg_op3, fs, show=True);


def ecg(signal=None, sampling_rate=1000., path=None, show=True):
    """Process a raw ECG signal and extract relevant signal features using
    default parameters.

    Parameters
    ----------
    signal : array
        Raw ECG signal.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    path : str, optional
        If provided, the plot will be saved to the specified file.
    show : bool, optional
        If True, show a summary plot.

    Returns
    -------
    ts : array
        Signal time axis reference (seconds).
    filtered : array
        Filtered ECG signal.
    rpeaks : array
        R-peak location indices.
    templates_ts : array
        Templates time axis reference (seconds).
    templates : array
        Extracted heartbeat templates.
    heart_rate_ts : array
        Heart rate time axis reference (seconds).
    heart_rate : array
        Instantaneous heart rate (bpm).

    """

    # check inputs
    if signal is None:
        raise TypeError("Please specify an input signal.")

    # ensure numpy
    signal = np.array(signal)

    sampling_rate = float(sampling_rate)

    # filter signal
    order = int(0.3 * sampling_rate)
    filtered, _, _ = st.filter_signal(signal=signal,
                                      ftype='FIR',
                                      band='bandpass',
                                      order=order,
                                      frequency=[3, 45],
                                      sampling_rate=sampling_rate)

    # segment
    rpeaks, = bp.hamilton_segmenter(signal=filtered, sampling_rate=sampling_rate)

    # correct R-peak locations
    rpeaks, = bp.correct_rpeaks(signal=filtered,
                             rpeaks=rpeaks,
                             sampling_rate=sampling_rate,
                             tol=0.05)

    # extract templates
    templates, rpeaks = bp.extract_heartbeats(signal=filtered,
                                           rpeaks=rpeaks,
                                           sampling_rate=sampling_rate,
                                           before=0.2,
                                           after=0.4)

    # compute heart rate
    hr_idx, hr = st.get_heart_rate(beats=rpeaks,
                                   sampling_rate=sampling_rate,
                                   smooth=True,
                                   size=3)

    # get time vectors
    length = len(signal)
    T = (length - 1) / sampling_rate
    ts = np.linspace(0, T, length, endpoint=True)
    ts_hr = ts[hr_idx]
    ts_tmpl = np.linspace(-0.2, 0.4, templates.shape[1], endpoint=False)

    # plot
    if show:
        plotting.plot_ecg(ts=ts,
                          raw=signal,
                          filtered=filtered,
                          rpeaks=rpeaks,
                          templates_ts=ts_tmpl,
                          templates=templates,
                          heart_rate_ts=ts_hr,
                          heart_rate=hr,
                          path=path,
                          show=True)

    # output
    args = (ts, filtered, rpeaks, ts_tmpl, templates, ts_hr, hr)
    names = ('ts', 'filtered', 'rpeaks', 'templates_ts', 'templates',
             'heart_rate_ts', 'heart_rate')

    return utils.ReturnTuple(args, names)


def getTPositions(ecg_proc=None, show=False):
    """Different ECG Waves (Q, R, S, ...) are not present or are not so clear to identify in all ECG signals (I II III V1 V2 V3, ...)
    For T wave we suggest to use signals V4, v5 (II, V3 have good results, but in less accuracy) . Avoid I, V1, V2, aVR, aVL
    
    Parameters
    ----------
    signal : object
    object return by the function ecg.
    show : bool, optional
    If True, show a plot of the T Positions on every signal sample/template.
    
    Returns
    -------
    T_positions : array
        Array with all T positions on the signal
    T_start_ positions : array
        Array with all T start positions on the signal
    T_end_ positions : array
        Array with all T end positions on the signal
    """
    
    templates_ts = ecg_proc["templates_ts"]
    
    # R peak on the template is always on time instant 0 seconds
    template_r_position = np.argmin(np.abs(templates_ts - 0))  
    # the T wave start is approximately 0.14 seconds after R-peak
    template_T_position_min = np.argmin(np.abs(templates_ts - 0.14))  
    
    T_positions = []
    T_start_positions = []
    T_end_positions = []
    
    T_positions_template = []
    T_start_positions_template = []
    T_end_positions_template = []
    
    for n, each in enumerate(ecg_proc["templates"]):
        # Get T position
        template_right = each[template_T_position_min:]
        max_from_template_right = np.argmax(template_right)
        # print("T Position=" + str(template_T_position_min + max_from_template_right))
        T_position = (
            ecg_proc["rpeaks"][n]
            - template_r_position
            + template_T_position_min
            + max_from_template_right
        )
        
        T_positions.append(T_position)
        T_positions_template.append(template_T_position_min + max_from_template_right)

        # Get T start position
        template_T_left = each[
            template_r_position : template_T_position_min + max_from_template_right
        ]
        min_from_template_T_left = argrelextrema(template_T_left, np.less)
        
        try:
            T_start_position = ecg_proc["rpeaks"][n] + min_from_template_T_left[0][-1]
            
            T_start_positions.append(T_start_position)
            T_start_positions_template.append(template_r_position + min_from_template_T_left[0][-1])
        except:
            pass
        
        # Get T end position
        template_T_right = each[template_T_position_min + max_from_template_right :]

        mininums_from_template_T_right = argrelextrema(template_T_right, np.less)
        
        try:
            T_end_position = (
                ecg_proc["rpeaks"][n]
                - template_r_position
                + template_T_position_min
                + max_from_template_right
                + mininums_from_template_T_right[0][0]
            )
            
            T_end_positions.append(T_end_position)
            T_end_positions_template.append(template_T_position_min+ max_from_template_right+ mininums_from_template_T_right[0][0])
        except:
            pass
        
    if show:        
        plt.figure()
        plt.plot(ecg_proc["templates"].T)
        plt.axvline(x=template_r_position, color="r", label="R peak")
        plt.axvline(x=T_positions_template[0],color="yellow",label="T positions")
        for position in range(1,len(T_positions_template)):
            plt.axvline(
                x=T_positions_template[position],
                color="yellow",
            )
        plt.axvline(x=T_start_positions_template[0],color="green",label="T starts")
        for position in range(1,len(T_start_positions_template)):
            plt.axvline(
                x=T_start_positions_template[position],
                color="green",
            )
        plt.axvline(x=T_end_positions_template[0],color="green",label="T ends")
        for position in range(1,len(T_end_positions_template)):
            plt.axvline(
                x=T_end_positions_template[position],
                color="green",
            )
        plt.legend()
        plt.show()
        
        T_positions = np.array(T_positions)
        T_start_positions = np.array(T_start_positions)
        T_end_positions = np.array(T_end_positions)
        
    return utils.ReturnTuple((T_positions, T_start_positions, T_end_positions,), ("T_positions","T_start_positions","T_end_positions",))

def getSPositions(ecg_proc=None, show=False):
    """Different ECG Waves (Q, R, S, ...) are not present or are not so clear to identify in all ECG signals (I II III V1 V2 V3, ...)
       For S wave we suggest to use signals V1, V2, V3. Avoid I, V5, V6, aVR, aVL
    
    Parameters
    ----------
    signal : object
    object return by the function ecg.
    show : bool, optional
    If True, show a plot of the S Positions on every signal sample/template.
    
    Returns
    -------
    S_positions : array
            Array with all S positions on the signal
    S_end_ positions : array
            Array with all S end positions on the signal
    """

    templates_ts = ecg_proc["templates_ts"]
    template_r_position = np.argmin(np.abs(templates_ts - 0))  # R peak on the template is always on time instant 0 seconds
    S_positions = []
    S_end_positions = []
    S_positions_template = []
    S_end_positions_template = []
    template_size = len(ecg_proc["templates"][0])

    for n, each in enumerate(ecg_proc["templates"]):
        # Get S Position
        template_right = each[template_r_position : template_size + 1]
        mininums_from_template_right = argrelextrema(template_right, np.less)
        
        try:
            S_position = ecg_proc["rpeaks"][n] + mininums_from_template_right[0][0]
            S_positions.append(S_position)
            S_positions_template.append(template_r_position + mininums_from_template_right[0][0])
        except:
            pass
        # Get S end position
        maximums_from_template_right = argrelextrema(template_right, np.greater)
        try:
            S_end_position = ecg_proc["rpeaks"][n] + maximums_from_template_right[0][0]
            S_end_positions.append(S_end_position)
            S_end_positions_template.append(template_r_position + maximums_from_template_right[0][0])
        except:
            pass       

    if show:
        plt.figure()
        plt.plot(ecg_proc["templates"].T)
        plt.axvline(x=template_r_position, color="r", label="R peak")
        plt.axvline(x=S_positions_template[0],color="yellow",label="S positions")
        for position in range(1,len(S_positions_template)):
            plt.axvline(
                x=S_positions_template[position],
                color="yellow",
            )
            
        plt.axvline(x=S_end_positions_template[0],color="green",label="S end positions")
        for position in range(1,len(S_end_positions_template)):
            plt.axvline(
                x=S_end_positions_template[position],
                color="green",
            )
       
        plt.legend()
        plt.show()
        
        S_positions = np.array(S_positions)
        S_end_positions = np.array(S_end_positions)

    return utils.ReturnTuple((S_positions, S_end_positions,), ("S_positions","S_end_positions",))

def getSTPositions(ecg_proc=None, show=False):
    """
    Different ECG Waves (Q, R, S, ...) are not present or are not so clear to identify in all ECG signals (I II III V1 V2 V3, ...)
    For ST segment we suggest to use signals V1, V2, V3, V4, V5 (I, II, III, V6, aVR, aVL have good results, but in less accuracy) 
    
    Parameters
    ----------
    signal : object
        object return by the function ecg.
    show : bool, optional
        If True, show a plot of the ST Segment Positions on every signal sample/template.
    
    Returns
    -------
    ST_elevation_positions : array
        Array with all ST elevation positions on the signal
    ST_depression_positions : array
        Array with all ST depression positions on the signal
    """
    templates_ts = ecg_proc["templates_ts"]
    template_r_position = np.argmin(np.abs(templates_ts - 0))  # R peak on the template is always at time instant 0 seconds
    # the ST segment typically begins 0.08 seconds after the J-point
    template_ST_position_min = np.argmin(np.abs(templates_ts - 0.08))  
    # the ST segment typically ends 0.1 seconds after the J-point
    template_ST_position_max = np.argmin(np.abs(templates_ts - 0.1))  
    
    ST_elevation_positions = []
    ST_depression_positions = []
    
    ST_elevation_positions_template = []
    ST_depression_positions_template = []
    
    for n, each in enumerate(ecg_proc["templates"]):
        # Get ST segment elevation and depression positions
        template_ST_segment = each[template_ST_position_min:template_ST_position_max]
        max_ST = np.max(template_ST_segment)
        min_ST = np.min(template_ST_segment)
        
        # ST Elevation
        if max_ST > 0:  
            ST_elevation_position = (
                ecg_proc["rpeaks"][n]
                - template_r_position
                + template_ST_position_min
                + np.argmax(template_ST_segment)
            )
            ST_elevation_positions.append(ST_elevation_position)
            ST_elevation_positions_template.append(template_ST_position_min + np.argmax(template_ST_segment))
        
        # ST Depression
        elif min_ST < 0:  
            ST_depression_position = (
                ecg_proc["rpeaks"][n]
                - template_r_position
                + template_ST_position_min
                + np.argmin(template_ST_segment)
            )
            ST_depression_positions.append(ST_depression_position)
            ST_depression_positions_template.append(template_ST_position_min + np.argmin(template_ST_segment))
        
    if show:        
        plt.figure()
        plt.plot(ecg_proc["templates"].T)
        plt.axvline(x=template_r_position, color="r", label="R peak")
        if len(ST_elevation_positions_template) > 0:
            plt.axvline(x=ST_elevation_positions_template[0], color="orange", label="ST elevation positions")
            for position in range(1, len(ST_elevation_positions_template)):
                plt.axvline(
                    x=ST_elevation_positions_template[position],
                    color="orange",
                )
        if len(ST_depression_positions_template) > 0:
            plt.axvline(x=ST_depression_positions_template[0], color="purple", label="ST depression positions")
            for position in range(1, len(ST_depression_positions_template)):
                plt.axvline(
                    x=ST_depression_positions_template[position],
                    color="purple",
                )
        plt.legend()
        plt.show()
        
        ST_elevation_positions = np.array(ST_elevation_positions)
        ST_depression_positions = np.array(ST_depression_positions)
        
    return bp.signals.utils.ReturnTuple((ST_elevation_positions, ST_depression_positions,), ("ST_elevation_positions", "ST_depression_positions",))

def compare_segmentation(reference=None, test=None, ecg_proc=None, sampling_rate=1000.0, offset=0, minRR=None, tol=0.05, show=False):
    """Compare the segmentation performance of a list of R-peak positions
    against a reference list.

    Parameters
    ----------
    reference : array
        Reference R-peak location indices.
    test : array
        Test R-peak location indices.
    ecg_proc : object
        Object returned by the function ecg.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    offset : int, optional
        Constant a priori offset (number of samples) between reference and
        test R-peak locations.
    minRR : float, optional
        Minimum admissible RR interval (seconds).
    tol : float, optional
        Tolerance between corresponding reference and test R-peak
        locations (seconds).
    show : bool, optional
        If True, show a plot of the ST Segment Positions on every signal sample/template.

    Returns
    -------
    TP : int
        Number of true positive R-peaks.
    FP : int
        Number of false positive R-peaks.
    performance : float
        Test performance; TP / len(reference).
    acc : float
        Accuracy rate; TP / (TP + FP).
    err : float
        Error rate; FP / (TP + FP).
    match : list
        Indices of the elements of 'test' that match to an R-peak
        from 'reference'.
    deviation : array
        Absolute errors of the matched R-peaks (seconds).
    mean_deviation : float
        Mean error (seconds).
    std_deviation : float
        Standard deviation of error (seconds).
    mean_ref_ibi : float
        Mean of the reference interbeat intervals (seconds).
    std_ref_ibi : float
        Standard deviation of the reference interbeat intervals (seconds).
    mean_test_ibi : float
        Mean of the test interbeat intervals (seconds).
    std_test_ibi : float
        Standard deviation of the test interbeat intervals (seconds).
    ST_elevation_positions : array
        Array with all ST elevation positions on the signal
    ST_depression_positions : array
        Array with all ST depression positions on the signal

    """

    # check inputs
    if reference is None:
        raise TypeError(
            "Please specify an input reference list of R-peak \
                        locations."
        )

    if test is None:
        raise TypeError(
            "Please specify an input test list of R-peak \
                        locations."
        )

    if minRR is None:
        minRR = np.inf

    sampling_rate = float(sampling_rate)

    # ensure numpy
    reference = np.array(reference)
    test = np.array(test)

    # convert to samples
    minRR = minRR * sampling_rate
    tol = tol * sampling_rate

    TP = 0
    FP = 0

    matchIdx = []
    dev = []

    for i, r in enumerate(test):
        # deviation to closest R in reference
        ref = reference[np.argmin(np.abs(reference - (r + offset)))]
        error = np.abs(ref - (r + offset))

        if error < tol:
            TP += 1
            matchIdx.append(i)
            dev.append(error)
        else:
            if len(matchIdx) > 0:
                bdf = r - test[matchIdx[-1]]
                if bdf < minRR:
                    # false positive, but removable with RR interval check
                    pass
                else:
                    FP += 1
            else:
                FP += 1

    # convert deviations to time
    dev = np.array(dev, dtype="float")
    dev /= sampling_rate
    nd = len(dev)
    if nd == 0:
        mdev = np.nan
        sdev = np.nan
    elif nd == 1:
        mdev = np.mean(dev)
        sdev = 0.0
    else:
        mdev = np.mean(dev)
        sdev = np.std(dev, ddof=1)

    # interbeat interval
    th1 = 1.5  # 40 bpm
    th2 = 0.3  # 200 bpm

    rIBI = np.diff(reference)
    rIBI = np.array(rIBI, dtype="float")
    rIBI /= sampling_rate

    good = np.nonzero((rIBI < th1) & (rIBI > th2))[0]
    rIBI = rIBI[good]

    nr = len(rIBI)
    if nr == 0:
        rIBIm = np.nan
        rIBIs = np.nan
    elif nr == 1:
        rIBIm = np.mean(rIBI)
        rIBIs = 0.0
    else:
        rIBIm = np.mean(rIBI)
        rIBIs = np.std(rIBI, ddof=1)

    tIBI = np.diff(test[matchIdx])
    tIBI = np.array(tIBI, dtype="float")
    tIBI /= sampling_rate

    good = np.nonzero((tIBI < th1) & (tIBI > th2))[0]
    tIBI = tIBI[good]

    nt = len(tIBI)
    if nt == 0:
        tIBIm = np.nan
        tIBIs = np.nan
    elif nt == 1:
        tIBIm = np.mean(tIBI)
        tIBIs = 0.0
    else:
        tIBIm = np.mean(tIBI)
        tIBIs = np.std(tIBI, ddof=1)

    # ST segment
    ST_elevation_positions, ST_depression_positions = getSTPositions(ecg_proc=ecg_proc, show=show)

    # output
    perf = float(TP) / len(reference)
    acc = float(TP) / (TP + FP)
    err = float(FP) / (TP + FP)

    args = (
        TP,
        FP,
        perf,
        acc,
        err,
        matchIdx,
        dev,
        mdev,
        sdev,
        rIBIm,
        rIBIs,
        tIBIm,
        tIBIs,
        ST_elevation_positions,
        ST_depression_positions,
    )
    names = (
        "TP",
        "FP",
        "performance",
        "acc",
        "err",
        "match",
        "deviation",
        "mean_deviation",
        "std_deviation",
        "mean_ref_ibi",
        "std_ref_ibi",
        "mean_test_ibi",
        "std_test_ibi",
        "ST_elevation_positions",
        "ST_depression_positions",
    )

    return bp.signals.utils.ReturnTuple(args, names)

# BioSPPy
ecg_data = np.loadtxt('resources/ecg_op3.csv')
out = bp.signals.ecg.ecg(ecg_data, fs, show=False)
out.keys()

# Extract data
t = out['ts']
ecg_filtered = out['filtered']
rpeaks = out['rpeaks']


# Plot
plt.figure(figsize=(12, 4))

plt.plot(t, ecg_filtered, color='tab:blue', linewidth=1, label='ECG signal')
plt.plot(t[rpeaks], ecg_filtered[rpeaks],'kx', label='R-peaks')
plt.xlim([0,15])
plt.xlabel('Time (s)')
plt.ylabel('Amplitude')
plt.legend(loc='upper right')
plt.show()

# Compute heart rate
#ts = out['rpeaks'][1:]/fs
#hr = fs * (60.0 / np.diff(out['rpeaks']))


def _extract_heartbeats(signal=None, rpeaks=None, before=200, after=400):
    """Extract heartbeat templates from an ECG signal, given a list of
    R-peak locations.

    Parameters
    ----------
    signal : array
        Input ECG signal.
    rpeaks : array
        R-peak location indices.
    before : int, optional
        Number of samples to include before the R peak.
    after : int, optional
        Number of samples to include after the R peak.

    Returns
    -------
    templates : array
        Extracted heartbeat templates.
    rpeaks : array
        Corresponding R-peak location indices of the extracted heartbeat
        templates.

    """

    R = np.sort(rpeaks)
    length = len(signal)
    templates = []
    newR = []

    for r in R:
        a = r - before
        if a < 0:
            continue
        b = r + after
        if b > length:
            break
        templates.append(signal[a:b])
        newR.append(r)

    templates = np.array(templates)
    newR = np.array(newR, dtype="int")

    return templates, newR

def extract_heartbeats_realtime(signal=None, rpeaks=None, sampling_rate=1000.0, before=0.2, after=0.4):
    """Extract heartbeat templates from an ECG signal in real-time, given a list of R-peak locations.

    Parameters
    ----------
    signal : array
        Input ECG signal.
    rpeaks : array
        R-peak location indices.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    before : float, optional
        Window size to include before the R peak (seconds).
    after : int, optional
        Window size to include after the R peak (seconds).

    Returns
    -------
    tuple
        A tuple containing the extracted heartbeat templates and corresponding R-peak location indices.
    """

    # check inputs
    if signal is None:
        raise TypeError("Please specify an input signal.")

    if rpeaks is None:
        raise TypeError("Please specify the input R-peak locations.")

    if before < 0:
        raise ValueError("Please specify a non-negative 'before' value.")
    if after < 0:
        raise ValueError("Please specify a non-negative 'after' value.")

    # convert delimiters to samples
    before = int(before * sampling_rate)
    after = int(after * sampling_rate)

    # get heartbeats
    templates, newR = _extract_heartbeats(signal=signal, rpeaks=rpeaks, before=before, after=after)

    return templates, newR


templates, new_rpeaks = extract_heartbeats_realtime(signal=ecg_filtered, rpeaks=rpeaks, sampling_rate=fs)

print('heartrates:' , extract_heartbeats_realtime())
# Convertendo hr para uma string antes de concatená-lo com a mensagem
# print('heart rate:', hr.tolist())


# Plot
plt.figure(figsize=(10,3))
plt.plot(ts, hr, lw=1, color='k', marker='v', markerfacecolor='orange')
plt.ylabel('Heart Rate (bpm)')
plt.xlabel('Time (s)')
plt.show()



# %%
