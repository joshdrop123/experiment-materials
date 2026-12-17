#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2026.2.5),
    on 11월 29, 2026, at 18:01
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import plugins
plugins.activatePlugins()
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware, iohub
from psychopy.tools import environmenttools
from psychopy.constants import (
    NOT_STARTED, STARTED, PLAYING, PAUSED, STOPPED, STOPPING, FINISHED, PRESSED, 
    RELEASED, FOREVER, priority
)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

import psychopy.iohub as io
from psychopy.hardware import keyboard
from psychopy.hardware.eyetracker import EyetrackerControl
from psychopy.hardware.eyetracker import EyetrackerCalibration

# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2026.2.5'
expName = 'test'  # from the Builder filename that created this script
expVersion = ''
# a list of functions to run when the experiment ends (starts off blank)
runAtExit = []
# information about this experiment
expInfo = {
    'participant': f"{randint(0, 999999):06.0f}",
    'session': '001',
    'set': '1',
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'expVersion|hid': expVersion,
    'psychopyVersion|hid': psychopyVersion,
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = (1024, 768)
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']
    # replace default participant ID
    if prefs.piloting['replaceParticipantID']:
        expInfo['participant'] = 'pilot'

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # show participant info dialog
    dlg = gui.DlgFromDict(
        dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
    )
    if dlg.OK == False:
        core.quit()  # user pressed cancel
    # return expInfo
    return expInfo


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)
    
    # data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
    if dataDir is None:
        dataDir = _thisDir
    filename = 'data/' + expInfo['participant'] + '_' + expName + '_' + expInfo['date']
    # make sure filename is relative to dataDir
    if os.path.isabs(filename):
        dataDir = os.path.commonprefix([dataDir, filename])
        filename = os.path.relpath(filename, dataDir)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version=expVersion,
        extraInfo=expInfo, runtimeInfo=None,
        originPath='C:\\test\\test_lastrun.py',
        savePickle=True, saveWideText=True,
        dataFileName=dataDir + os.sep + filename, sortColumns='time'
    )
    # store pilot mode in data file
    thisExp.addData('piloting', PILOTING, priority=priority.LOW)
    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)
    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Filename to save log file and data files as, doesn't need an extension.
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # set how much information should be printed to the console / app
    if PILOTING:
        logging.console.setLevel(
            prefs.piloting['pilotConsoleLoggingLevel']
        )
    else:
        logging.console.setLevel('warning')
    # save a log file for detail verbose info
    logFile = logging.LogFile(filename+'.log')
    if PILOTING:
        logFile.setLevel(
            prefs.piloting['pilotLoggingLevel']
        )
    else:
        logFile.setLevel(
            logging.getLevel('info')
        )
    
    return logFile


def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=0,
            winType='pyglet', allowGUI=False, allowStencil=False,
            monitor='testMonitor', color=[0,0,0], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='height',
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [0,0,0]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'height'
    if expInfo is not None:
        # get/measure frame rate if not already in expInfo
        if win._monitorFrameRate is None:
            win._monitorFrameRate = win.getActualFrameRate(infoMsg='Attempting to measure frame rate of screen, please wait...')
        expInfo['frameRate'] = win._monitorFrameRate
    win.hideMessage()
    if PILOTING:
        # show a visual indicator if we're in piloting mode
        if prefs.piloting['showPilotingIndicator']:
            win.showPilotingIndicator()
        # always show the mouse in piloting mode
        if prefs.piloting['forceMouseVisible']:
            win.mouseVisible = True
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker, eyetracker, etc.) and add them to 
    the device manager (deviceManager)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---
    ioConfig = {}
    # setup eyetracking
    ioConfig['eyetracker.hw.gazepoint.gp3.EyeTracker'] = {
        'name': 'tracker',
        'network_settings': {
            'ip_address': '127.0.0.1',
            'port': '4242',
        },
        'runtime_settings': {
            'sampling_rate': '60',
            'track_eyes': 'BINOCULAR',
        },
    }
    
    # Setup iohub experiment
    ioConfig['Experiment'] = dict(filename=thisExp.dataFileName)
    
    # Start ioHub server
    ioServer = io.launchHubServer(window=win, **ioConfig)
    
    # store ioServer object in the device manager
    deviceManager.ioServer = ioServer
    deviceManager.devices['eyetracker'] = ioServer.getDevice('tracker')
    
    # create a default keyboard (e.g. to check for escape)
    if deviceManager.getDevice('defaultKeyboard') is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='ptb'
        )
    # return True if completed successfully
    return True

def pauseExperiment(thisExp, win=None, timers=[], currentRoutine=None):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    currentRoutine : psychopy.data.Routine
        Current Routine we are in at time of pausing, if any. This object tells PsychoPy what Components to pause/play/dispatch.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # start a timer to figure out how long we're paused for
    pauseTimer = core.Clock()
    # pause any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.pause()
    # make sure we have a keyboard
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        defaultKeyboard = deviceManager.addKeyboard(
            deviceClass='keyboard',
            deviceName='defaultKeyboard',
            backend='PsychToolbox',
        )
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # dispatch messages on response components
        if currentRoutine is not None:
            for comp in currentRoutine.getDispatchComponents():
                comp.device.dispatchMessages()
        # sleep 1ms so other threads can execute
        clock.time.sleep(0.001)
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.play()
    # reset any timers
    for timer in timers:
        timer.addTime(-pauseTimer.getTime())


def run(expInfo, thisExp, win, globalClock=None, thisSession=None):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # update experiment info
    expInfo['date'] = data.getDateStr()
    expInfo['expName'] = expName
    expInfo['expVersion'] = expVersion
    expInfo['psychopyVersion'] = psychopyVersion
    # make sure window is set to foreground to prevent losing focus
    win.winHandle.activate()
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # get device handles from dict of input devices
    ioServer = deviceManager.ioServer
    # get/create a default keyboard (e.g. to check for escape)
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='PsychToolbox'
        )
    eyetracker = deviceManager.getDevice('eyetracker')
    # make sure we're running in the directory for this experiment
    os.chdir(_thisDir)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation
    
    # --- Initialize components for Routine "intro" ---
    introduction = visual.TextStim(win=win, name='introduction',
        text='',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    key_resp = keyboard.Keyboard(deviceName='defaultKeyboard', backend='PsychToolbox')
    
    # --- Initialize components for Routine "img_ex" ---
    cross_1 = visual.ImageStim(
        win=win,
        name='cross_1', 
        image='src/fixation_cross.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(1.6, 0.9),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=0.0)
    ex_1 = visual.ImageStim(
        win=win,
        name='ex_1', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(1.6, 0.9),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    ex_2 = visual.ImageStim(
        win=win,
        name='ex_2', 
        image='src/fixation_cross.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(1.6, 0.9),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    cross_2 = visual.ImageStim(
        win=win,
        name='cross_2', 
        image='src/ex_2.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(1.6, 0.9),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-3.0)
    
    # --- Initialize components for Routine "image" ---
    stimuli = visual.ImageStim(
        win=win,
        name='stimuli', 
        image='default.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(1.6, 0.9),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-1.0)
    fixation = visual.ImageStim(
        win=win,
        name='fixation', 
        image='src/fixation_cross.png', mask=None, anchor='center',
        ori=0.0, pos=(0, 0), draggable=False, size=(1.6, 0.9),
        color=[1,1,1], colorSpace='rgb', opacity=None,
        flipHoriz=False, flipVert=False,
        texRes=128.0, interpolate=True, depth=-2.0)
    txt = visual.ROI(win, name='txt', device=eyetracker,
        debug=False,
        shape='rectangle',
        pos=[0,0], size=1.0, 
        anchor='center', ori=0.0, depth=-3
        )
    per = visual.ROI(win, name='per', device=eyetracker,
        debug=False,
        shape='rectangle',
        pos=[0,0], size=1.0, 
        anchor='center', ori=0.0, depth=-4
        )
    obj = visual.ROI(win, name='obj', device=eyetracker,
        debug=False,
        shape='rectangle',
        pos=[0,0], size=1.0, 
        anchor='center', ori=0.0, depth=-5
        )
    etRecord = EyetrackerControl(
        tracker=eyetracker,
        actionType='Start Only'
    )
    preference = keyboard.Keyboard(deviceName='defaultKeyboard', backend='PsychToolbox')
    
    # --- Initialize components for Routine "outro" ---
    text_2 = visual.TextStim(win=win, name='text_2',
        text='',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    etRecord_2 = EyetrackerControl(
        tracker=eyetracker,
        actionType='Stop Only'
    )
    key_resp_2 = keyboard.Keyboard(deviceName='defaultKeyboard', backend='PsychToolbox')
    
    # create some handy timers
    
    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    if ioServer is not None:
        ioServer.syncClock(globalClock)
    logging.setDefaultClock(globalClock)
    if eyetracker is not None:
        eyetracker.enableEventReporting()
    # routine timer to track time remaining of each (possibly non-slip) routine
    routineTimer = core.Clock()
    win.flip()  # flip window to reset last flip timer
    # store the exact time the global clock started
    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )
    # define target for calibration
    calibrationTarget = visual.TargetStim(win, 
        name='calibrationTarget',
        radius=0.01, 
        fillColor='', 
        borderColor='black', 
        lineWidth=2.0, 
        innerRadius=0.0035, 
        innerFillColor='green', 
        innerBorderColor='black', 
        innerLineWidth=2.0,
        colorSpace='rgb', 
        units=None
    )
    # define parameters for calibration
    calibration = EyetrackerCalibration(win, 
        eyetracker, calibrationTarget,
        units=None, colorSpace='rgb',
        progressMode='time', targetDur=1.5, expandScale=1.5,
        targetLayout='NINE_POINTS', randomisePos=True, textColor='white',
        movementAnimation=True, targetDelay=1.0
    )
    # run calibration
    calibration.run()
    # clear any keypresses from during calibration so they don't interfere with the experiment
    defaultKeyboard.clearEvents()
    thisExp.nextEntry()
    # the Routine "calibration" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    intro_loop = data.TrialHandler2(
        name='intro_loop',
        nReps=1, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions('src/intro.xlsx'), 
        seed=None, 
        isTrials=False, 
    )
    thisExp.addLoop(intro_loop)  # add the loop to the experiment
    thisIntro_loop = intro_loop.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisIntro_loop.rgb)
    if thisIntro_loop != None:
        for paramName in thisIntro_loop:
            globals()[paramName] = thisIntro_loop[paramName]
    
    for thisIntro_loop in intro_loop:
        intro_loop.status = STARTED
        if hasattr(thisIntro_loop, 'status'):
            thisIntro_loop.status = STARTED
        currentLoop = intro_loop
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # abbreviate parameter names if possible (e.g. rgb = thisIntro_loop.rgb)
        if thisIntro_loop != None:
            for paramName in thisIntro_loop:
                globals()[paramName] = thisIntro_loop[paramName]
        
        # --- Prepare to start Routine "intro" ---
        # create an object to store info about Routine intro
        intro = data.Routine(
            name='intro',
            components=[introduction, key_resp],
        )
        intro.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # Run 'Begin Routine' code from code_3
        set_no = int(expInfo['set'])
        introduction.setText(intro_txt)
        # create starting attributes for key_resp
        key_resp.keys = []
        key_resp.rt = []
        _key_resp_allKeys = []
        # store start times for intro
        intro.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        intro.tStart = globalClock.getTime(format='float')
        intro.status = STARTED
        intro.maxDuration = None
        # keep track of which components have finished
        introComponents = intro.components
        for thisComponent in intro.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "intro" ---
        thisExp.currentRoutine = intro
        intro.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # if trial has changed, end Routine now
            if hasattr(thisIntro_loop, 'status') and thisIntro_loop.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *introduction* updates
            
            # if introduction is starting this frame...
            if introduction.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                introduction.frameNStart = frameN  # exact frame index
                introduction.tStart = t  # local t and not account for scr refresh
                introduction.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(introduction, 'tStartRefresh')  # time at next scr refresh
                # update status
                introduction.status = STARTED
                introduction.setAutoDraw(True)
            
            # if introduction is active this frame...
            if introduction.status == STARTED:
                # update params
                pass
            
            # *key_resp* updates
            
            # if key_resp is starting this frame...
            if key_resp.status == NOT_STARTED and t >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp.frameNStart = frameN  # exact frame index
                key_resp.tStart = t  # local t and not account for scr refresh
                key_resp.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp, 'tStartRefresh')  # time at next scr refresh
                # update status
                key_resp.status = STARTED
                # keyboard checking is just starting
                key_resp.clock.reset()  # now t=0
                key_resp.clearEvents(eventType='keyboard')
            if key_resp.status == STARTED:
                theseKeys = key_resp.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_allKeys.extend(theseKeys)
                if len(_key_resp_allKeys):
                    key_resp.keys = _key_resp_allKeys[-1].name  # just the last key pressed
                    key_resp.rt = _key_resp_allKeys[-1].rt
                    key_resp.duration = _key_resp_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=intro,
                )
                # skip the frame we paused on
                continue
            
            # has a Component requested the Routine to end?
            if not continueRoutine:
                intro.forceEnded = routineForceEnded = True
            # has the Routine been forcibly ended?
            if intro.forceEnded or routineForceEnded:
                break
            # has every Component finished?
            continueRoutine = False
            for thisComponent in intro.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "intro" ---
        for thisComponent in intro.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for intro
        intro.tStop = globalClock.getTime(format='float')
        intro.tStopRefresh = tThisFlipGlobal
        # check responses
        if key_resp.keys in ['', [], None]:  # No response was made
            key_resp.keys = None
        intro_loop.addData('key_resp.keys',key_resp.keys)
        if key_resp.keys != None:  # we had a response
            intro_loop.addData('key_resp.rt', key_resp.rt)
            intro_loop.addData('key_resp.duration', key_resp.duration)
        # the Routine "intro" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        # mark thisIntro_loop as finished
        if hasattr(thisIntro_loop, 'status'):
            thisIntro_loop.status = FINISHED
        # if awaiting a pause, pause now
        if intro_loop.status == PAUSED:
            thisExp.status = PAUSED
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[globalClock], 
            )
            # once done pausing, restore running status
            intro_loop.status = STARTED
    # completed 1 repeats of 'intro_loop'
    intro_loop.status = FINISHED
    
    
    # --- Prepare to start Routine "img_ex" ---
    # create an object to store info about Routine img_ex
    img_ex = data.Routine(
        name='img_ex',
        components=[cross_1, ex_1, ex_2, cross_2],
    )
    img_ex.status = NOT_STARTED
    continueRoutine = True
    # update component parameters for each repeat
    ex_1.setImage('src/ex_1.png')
    # store start times for img_ex
    img_ex.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
    img_ex.tStart = globalClock.getTime(format='float')
    img_ex.status = STARTED
    img_ex.maxDuration = None
    # keep track of which components have finished
    img_exComponents = img_ex.components
    for thisComponent in img_ex.components:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "img_ex" ---
    thisExp.currentRoutine = img_ex
    img_ex.forceEnded = routineForceEnded = not continueRoutine
    while continueRoutine and routineTimer.getTime() < 14.0:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *cross_1* updates
        
        # if cross_1 is starting this frame...
        if cross_1.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            cross_1.frameNStart = frameN  # exact frame index
            cross_1.tStart = t  # local t and not account for scr refresh
            cross_1.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(cross_1, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'cross_1.started')
            # update status
            cross_1.status = STARTED
            cross_1.setAutoDraw(True)
        
        # if cross_1 is active this frame...
        if cross_1.status == STARTED:
            # update params
            pass
        
        # if cross_1 is stopping this frame...
        if cross_1.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > cross_1.tStartRefresh + 2-frameTolerance:
                # keep track of stop time/frame for later
                cross_1.tStop = t  # not accounting for scr refresh
                cross_1.tStopRefresh = tThisFlipGlobal  # on global time
                cross_1.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'cross_1.stopped')
                # update status
                cross_1.status = FINISHED
                cross_1.setAutoDraw(False)
        
        # *ex_1* updates
        
        # if ex_1 is starting this frame...
        if ex_1.status == NOT_STARTED and tThisFlip >= 2-frameTolerance:
            # keep track of start time/frame for later
            ex_1.frameNStart = frameN  # exact frame index
            ex_1.tStart = t  # local t and not account for scr refresh
            ex_1.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ex_1, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ex_1.started')
            # update status
            ex_1.status = STARTED
            ex_1.setAutoDraw(True)
        
        # if ex_1 is active this frame...
        if ex_1.status == STARTED:
            # update params
            pass
        
        # if ex_1 is stopping this frame...
        if ex_1.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > ex_1.tStartRefresh + 5-frameTolerance:
                # keep track of stop time/frame for later
                ex_1.tStop = t  # not accounting for scr refresh
                ex_1.tStopRefresh = tThisFlipGlobal  # on global time
                ex_1.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'ex_1.stopped')
                # update status
                ex_1.status = FINISHED
                ex_1.setAutoDraw(False)
        
        # *ex_2* updates
        
        # if ex_2 is starting this frame...
        if ex_2.status == NOT_STARTED and tThisFlip >= 7-frameTolerance:
            # keep track of start time/frame for later
            ex_2.frameNStart = frameN  # exact frame index
            ex_2.tStart = t  # local t and not account for scr refresh
            ex_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(ex_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'ex_2.started')
            # update status
            ex_2.status = STARTED
            ex_2.setAutoDraw(True)
        
        # if ex_2 is active this frame...
        if ex_2.status == STARTED:
            # update params
            pass
        
        # if ex_2 is stopping this frame...
        if ex_2.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > ex_2.tStartRefresh + 2-frameTolerance:
                # keep track of stop time/frame for later
                ex_2.tStop = t  # not accounting for scr refresh
                ex_2.tStopRefresh = tThisFlipGlobal  # on global time
                ex_2.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'ex_2.stopped')
                # update status
                ex_2.status = FINISHED
                ex_2.setAutoDraw(False)
        
        # *cross_2* updates
        
        # if cross_2 is starting this frame...
        if cross_2.status == NOT_STARTED and tThisFlip >= 9-frameTolerance:
            # keep track of start time/frame for later
            cross_2.frameNStart = frameN  # exact frame index
            cross_2.tStart = t  # local t and not account for scr refresh
            cross_2.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(cross_2, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'cross_2.started')
            # update status
            cross_2.status = STARTED
            cross_2.setAutoDraw(True)
        
        # if cross_2 is active this frame...
        if cross_2.status == STARTED:
            # update params
            pass
        
        # if cross_2 is stopping this frame...
        if cross_2.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > cross_2.tStartRefresh + 5-frameTolerance:
                # keep track of stop time/frame for later
                cross_2.tStop = t  # not accounting for scr refresh
                cross_2.tStopRefresh = tThisFlipGlobal  # on global time
                cross_2.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'cross_2.stopped')
                # update status
                cross_2.status = FINISHED
                cross_2.setAutoDraw(False)
        
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=["escape"]):
            thisExp.status = FINISHED
        if thisExp.status == FINISHED or endExpNow:
            endExperiment(thisExp, win=win)
            return
        # pause experiment here if requested
        if thisExp.status == PAUSED:
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[routineTimer, globalClock], 
                currentRoutine=img_ex,
            )
            # skip the frame we paused on
            continue
        
        # has a Component requested the Routine to end?
        if not continueRoutine:
            img_ex.forceEnded = routineForceEnded = True
        # has the Routine been forcibly ended?
        if img_ex.forceEnded or routineForceEnded:
            break
        # has every Component finished?
        continueRoutine = False
        for thisComponent in img_ex.components:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "img_ex" ---
    for thisComponent in img_ex.components:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # store stop times for img_ex
    img_ex.tStop = globalClock.getTime(format='float')
    img_ex.tStopRefresh = tThisFlipGlobal
    # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
    if img_ex.maxDurationReached:
        routineTimer.addTime(-img_ex.maxDuration)
    elif img_ex.forceEnded:
        routineTimer.reset()
    else:
        routineTimer.addTime(-14.000000)
    thisExp.nextEntry()
    
    # set up handler to look after randomisation of conditions etc
    img_loop = data.TrialHandler2(
        name='img_loop',
        nReps=1, 
        method='random', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions(
        'src/img.xlsx', 
        selection='0:15'
    )
    , 
        seed=None, 
        isTrials=True, 
    )
    thisExp.addLoop(img_loop)  # add the loop to the experiment
    thisImg_loop = img_loop.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisImg_loop.rgb)
    if thisImg_loop != None:
        for paramName in thisImg_loop:
            globals()[paramName] = thisImg_loop[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisImg_loop in img_loop:
        img_loop.status = STARTED
        if hasattr(thisImg_loop, 'status'):
            thisImg_loop.status = STARTED
        currentLoop = img_loop
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisImg_loop.rgb)
        if thisImg_loop != None:
            for paramName in thisImg_loop:
                globals()[paramName] = thisImg_loop[paramName]
        
        # --- Prepare to start Routine "image" ---
        # create an object to store info about Routine image
        image = data.Routine(
            name='image',
            components=[stimuli, fixation, txt, per, obj, etRecord, preference],
        )
        image.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # Run 'Begin Routine' code from set_selection
        image_options = (set_1, set_2, set_3, set_4, set_5, set_6, set_7, set_8, set_9, set_10)
        selectedImage = image_options[int(set_no) - 1]
        
        
        
        txt_position_options = (txt_position_1, txt_position_2, txt_position_3, txt_position_4, txt_position_5, txt_position_6, txt_position_7, txt_position_8, txt_position_9, txt_position_10)
        selectedTxt_position = txt_position_options[int(set_no) - 1]
        per_position_options = (per_position_1, per_position_2, per_position_3, per_position_4, per_position_5, per_position_6, per_position_7, per_position_8, per_position_9, per_position_10)
        selectedPer_position = per_position_options[int(set_no) - 1]
        obj_position_options = (obj_position_1, obj_position_2, obj_position_3, obj_position_4, obj_position_5, obj_position_6, obj_position_7, obj_position_8, obj_position_9, obj_position_10)
        selectedObj_position = obj_position_options[int(set_no) - 1]
        
        txt_size_options = (txt_size_1, txt_size_2, txt_size_3, txt_size_4, txt_size_5, txt_size_6, txt_size_7, txt_size_8, txt_size_9, txt_size_10)
        selectedTxt_size = txt_size_options[int(set_no) - 1]
        per_size_options = (per_size_1, per_size_2, per_size_3, per_size_4, per_size_5, per_size_6, per_size_7, per_size_8, per_size_9, per_size_10)
        selectedPer_size = per_size_options[int(set_no) - 1]
        obj_size_options = (obj_size_1, obj_size_2, obj_size_3, obj_size_4, obj_size_5, obj_size_6, obj_size_7, obj_size_8, obj_size_9, obj_size_10)
        selectedObj_size = obj_size_options[int(set_no) - 1]
        stimuli.setImage(selectedImage)
        txt.setPos(selectedTxt_position)
        txt.setSize(selectedTxt_size)
        # clear any previous roi data
        txt.reset()
        per.setPos(selectedPer_position)
        per.setSize(selectedPer_size)
        # clear any previous roi data
        per.reset()
        obj.setPos(selectedObj_position)
        obj.setSize(selectedObj_size)
        # clear any previous roi data
        obj.reset()
        # create starting attributes for preference
        preference.keys = []
        preference.rt = []
        _preference_allKeys = []
        # store start times for image
        image.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        image.tStart = globalClock.getTime(format='float')
        image.status = STARTED
        thisExp.addData('image.started', image.tStart)
        image.maxDuration = None
        # keep track of which components have finished
        imageComponents = image.components
        for thisComponent in image.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "image" ---
        thisExp.currentRoutine = image
        image.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine and routineTimer.getTime() < 7.0:
            # if trial has changed, end Routine now
            if hasattr(thisImg_loop, 'status') and thisImg_loop.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *stimuli* updates
            
            # if stimuli is starting this frame...
            if stimuli.status == NOT_STARTED and tThisFlip >= 2-frameTolerance:
                # keep track of start time/frame for later
                stimuli.frameNStart = frameN  # exact frame index
                stimuli.tStart = t  # local t and not account for scr refresh
                stimuli.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(stimuli, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'stimuli.started')
                # update status
                stimuli.status = STARTED
                stimuli.setAutoDraw(True)
            
            # if stimuli is active this frame...
            if stimuli.status == STARTED:
                # update params
                pass
            
            # if stimuli is stopping this frame...
            if stimuli.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > stimuli.tStartRefresh + 5-frameTolerance:
                    # keep track of stop time/frame for later
                    stimuli.tStop = t  # not accounting for scr refresh
                    stimuli.tStopRefresh = tThisFlipGlobal  # on global time
                    stimuli.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'stimuli.stopped')
                    # update status
                    stimuli.status = FINISHED
                    stimuli.setAutoDraw(False)
            
            # *fixation* updates
            
            # if fixation is starting this frame...
            if fixation.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                fixation.frameNStart = frameN  # exact frame index
                fixation.tStart = t  # local t and not account for scr refresh
                fixation.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(fixation, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'fixation.started')
                # update status
                fixation.status = STARTED
                fixation.setAutoDraw(True)
            
            # if fixation is active this frame...
            if fixation.status == STARTED:
                # update params
                pass
            
            # if fixation is stopping this frame...
            if fixation.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > fixation.tStartRefresh + 2-frameTolerance:
                    # keep track of stop time/frame for later
                    fixation.tStop = t  # not accounting for scr refresh
                    fixation.tStopRefresh = tThisFlipGlobal  # on global time
                    fixation.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation.stopped')
                    # update status
                    fixation.status = FINISHED
                    fixation.setAutoDraw(False)
            
            # if txt is starting this frame...
            if txt.status == NOT_STARTED and tThisFlip >= 2-frameTolerance:
                # keep track of start time/frame for later
                txt.frameNStart = frameN  # exact frame index
                txt.tStart = t  # local t and not account for scr refresh
                txt.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(txt, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'txt.started')
                # update status
                txt.status = STARTED
                txt.setAutoDraw(True)
            
            # if txt is active this frame...
            if txt.status == STARTED:
                # update params
                pass
                # check whether txt has been looked in
                if txt.isLookedIn:
                    if not txt.wasLookedIn:
                        txt.timesOn.append(txt.clock.getTime()) # store time of first look
                        txt.timesOff.append(txt.clock.getTime()) # store time looked until
                    else:
                        txt.timesOff[-1] = txt.clock.getTime() # update time looked until
                    txt.wasLookedIn = True  # if txt is still looked at next frame, it is not a new look
                else:
                    if txt.wasLookedIn:
                        txt.timesOff[-1] = txt.clock.getTime() # update time looked until
                    txt.wasLookedIn = False  # if txt is looked at next frame, it is a new look
            else:
                txt.clock.reset() # keep clock at 0 if roi hasn't started / has finished
                txt.wasLookedIn = False  # if txt is looked at next frame, it is a new look
            
            # if txt is stopping this frame...
            if txt.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > txt.tStartRefresh + 5-frameTolerance:
                    # keep track of stop time/frame for later
                    txt.tStop = t  # not accounting for scr refresh
                    txt.tStopRefresh = tThisFlipGlobal  # on global time
                    txt.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'txt.stopped')
                    # update status
                    txt.status = FINISHED
                    txt.setAutoDraw(False)
            
            # if per is starting this frame...
            if per.status == NOT_STARTED and tThisFlip >= 2-frameTolerance:
                # keep track of start time/frame for later
                per.frameNStart = frameN  # exact frame index
                per.tStart = t  # local t and not account for scr refresh
                per.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(per, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'per.started')
                # update status
                per.status = STARTED
                per.setAutoDraw(True)
            
            # if per is active this frame...
            if per.status == STARTED:
                # update params
                pass
                # check whether per has been looked in
                if per.isLookedIn:
                    if not per.wasLookedIn:
                        per.timesOn.append(per.clock.getTime()) # store time of first look
                        per.timesOff.append(per.clock.getTime()) # store time looked until
                    else:
                        per.timesOff[-1] = per.clock.getTime() # update time looked until
                    per.wasLookedIn = True  # if per is still looked at next frame, it is not a new look
                else:
                    if per.wasLookedIn:
                        per.timesOff[-1] = per.clock.getTime() # update time looked until
                    per.wasLookedIn = False  # if per is looked at next frame, it is a new look
            else:
                per.clock.reset() # keep clock at 0 if roi hasn't started / has finished
                per.wasLookedIn = False  # if per is looked at next frame, it is a new look
            
            # if per is stopping this frame...
            if per.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > per.tStartRefresh + 5-frameTolerance:
                    # keep track of stop time/frame for later
                    per.tStop = t  # not accounting for scr refresh
                    per.tStopRefresh = tThisFlipGlobal  # on global time
                    per.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'per.stopped')
                    # update status
                    per.status = FINISHED
                    per.setAutoDraw(False)
            
            # if obj is starting this frame...
            if obj.status == NOT_STARTED and tThisFlip >= 2-frameTolerance:
                # keep track of start time/frame for later
                obj.frameNStart = frameN  # exact frame index
                obj.tStart = t  # local t and not account for scr refresh
                obj.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(obj, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'obj.started')
                # update status
                obj.status = STARTED
                obj.setAutoDraw(True)
            
            # if obj is active this frame...
            if obj.status == STARTED:
                # update params
                pass
                # check whether obj has been looked in
                if obj.isLookedIn:
                    if not obj.wasLookedIn:
                        obj.timesOn.append(obj.clock.getTime()) # store time of first look
                        obj.timesOff.append(obj.clock.getTime()) # store time looked until
                    else:
                        obj.timesOff[-1] = obj.clock.getTime() # update time looked until
                    obj.wasLookedIn = True  # if obj is still looked at next frame, it is not a new look
                else:
                    if obj.wasLookedIn:
                        obj.timesOff[-1] = obj.clock.getTime() # update time looked until
                    obj.wasLookedIn = False  # if obj is looked at next frame, it is a new look
            else:
                obj.clock.reset() # keep clock at 0 if roi hasn't started / has finished
                obj.wasLookedIn = False  # if obj is looked at next frame, it is a new look
            
            # if obj is stopping this frame...
            if obj.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > obj.tStartRefresh + 5-frameTolerance:
                    # keep track of stop time/frame for later
                    obj.tStop = t  # not accounting for scr refresh
                    obj.tStopRefresh = tThisFlipGlobal  # on global time
                    obj.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'obj.stopped')
                    # update status
                    obj.status = FINISHED
                    obj.setAutoDraw(False)
            
            # *etRecord* updates
            
            # if etRecord is starting this frame...
            if etRecord.status == NOT_STARTED and t >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                etRecord.frameNStart = frameN  # exact frame index
                etRecord.tStart = t  # local t and not account for scr refresh
                etRecord.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(etRecord, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.addData('etRecord.started', t)
                # update status
                etRecord.status = STARTED
                etRecord.start()
            if etRecord.status == STARTED:
                etRecord.tStop = t  # not accounting for scr refresh
                etRecord.tStopRefresh = tThisFlipGlobal  # on global time
                etRecord.frameNStop = frameN  # exact frame index
                etRecord.status = FINISHED
            
            # *preference* updates
            waitOnFlip = False
            
            # if preference is starting this frame...
            if preference.status == NOT_STARTED and tThisFlip >= 2-frameTolerance:
                # keep track of start time/frame for later
                preference.frameNStart = frameN  # exact frame index
                preference.tStart = t  # local t and not account for scr refresh
                preference.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(preference, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'preference.started')
                # update status
                preference.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(preference.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(preference.clearEvents, eventType='keyboard')  # clear events on next screen flip
            
            # if preference is stopping this frame...
            if preference.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > preference.tStartRefresh + 5-frameTolerance:
                    # keep track of stop time/frame for later
                    preference.tStop = t  # not accounting for scr refresh
                    preference.tStopRefresh = tThisFlipGlobal  # on global time
                    preference.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'preference.stopped')
                    # update status
                    preference.status = FINISHED
                    preference.status = FINISHED
            if preference.status == STARTED and not waitOnFlip:
                theseKeys = preference.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _preference_allKeys.extend(theseKeys)
                if len(_preference_allKeys):
                    preference.keys = _preference_allKeys[-1].name  # just the last key pressed
                    preference.rt = _preference_allKeys[-1].rt
                    preference.duration = _preference_allKeys[-1].duration
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=image,
                )
                # skip the frame we paused on
                continue
            
            # has a Component requested the Routine to end?
            if not continueRoutine:
                image.forceEnded = routineForceEnded = True
            # has the Routine been forcibly ended?
            if image.forceEnded or routineForceEnded:
                break
            # has every Component finished?
            continueRoutine = False
            for thisComponent in image.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "image" ---
        for thisComponent in image.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for image
        image.tStop = globalClock.getTime(format='float')
        image.tStopRefresh = tThisFlipGlobal
        thisExp.addData('image.stopped', image.tStop)
        img_loop.addData('txt.numLooks', txt.numLooks)
        if txt.numLooks:
           img_loop.addData('txt.timesOn', txt.timesOn)
           img_loop.addData('txt.timesOff', txt.timesOff)
           # calculate and store dwell times i.e. the duration between look onsets and offsets
           txt.dwellTime = 0.0
           for i in range(len(txt.timesOn)):
               txt.dwellTime += txt.timesOff[i] - txt.timesOn[i]
           img_loop.addData('txt.dwellTime', txt.dwellTime)
        else:
           img_loop.addData('txt.timesOn', "")
           img_loop.addData('txt.timesOff', "")
        img_loop.addData('per.numLooks', per.numLooks)
        if per.numLooks:
           img_loop.addData('per.timesOn', per.timesOn)
           img_loop.addData('per.timesOff', per.timesOff)
           # calculate and store dwell times i.e. the duration between look onsets and offsets
           per.dwellTime = 0.0
           for i in range(len(per.timesOn)):
               per.dwellTime += per.timesOff[i] - per.timesOn[i]
           img_loop.addData('per.dwellTime', per.dwellTime)
        else:
           img_loop.addData('per.timesOn', "")
           img_loop.addData('per.timesOff', "")
        img_loop.addData('obj.numLooks', obj.numLooks)
        if obj.numLooks:
           img_loop.addData('obj.timesOn', obj.timesOn)
           img_loop.addData('obj.timesOff', obj.timesOff)
           # calculate and store dwell times i.e. the duration between look onsets and offsets
           obj.dwellTime = 0.0
           for i in range(len(obj.timesOn)):
               obj.dwellTime += obj.timesOff[i] - obj.timesOn[i]
           img_loop.addData('obj.dwellTime', obj.dwellTime)
        else:
           img_loop.addData('obj.timesOn', "")
           img_loop.addData('obj.timesOff', "")
        # check responses
        if preference.keys in ['', [], None]:  # No response was made
            preference.keys = None
        img_loop.addData('preference.keys',preference.keys)
        if preference.keys != None:  # we had a response
            img_loop.addData('preference.rt', preference.rt)
            img_loop.addData('preference.duration', preference.duration)
        # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
        if image.maxDurationReached:
            routineTimer.addTime(-image.maxDuration)
        elif image.forceEnded:
            routineTimer.reset()
        else:
            routineTimer.addTime(-7.000000)
        # mark thisImg_loop as finished
        if hasattr(thisImg_loop, 'status'):
            thisImg_loop.status = FINISHED
        # if awaiting a pause, pause now
        if img_loop.status == PAUSED:
            thisExp.status = PAUSED
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[globalClock], 
            )
            # once done pausing, restore running status
            img_loop.status = STARTED
        thisExp.nextEntry()
        
    # completed 1 repeats of 'img_loop'
    img_loop.status = FINISHED
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    # set up handler to look after randomisation of conditions etc
    outro_loop = data.TrialHandler2(
        name='outro_loop',
        nReps=1, 
        method='sequential', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=data.importConditions('src/outro.xlsx'), 
        seed=None, 
        isTrials=False, 
    )
    thisExp.addLoop(outro_loop)  # add the loop to the experiment
    thisOutro_loop = outro_loop.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisOutro_loop.rgb)
    if thisOutro_loop != None:
        for paramName in thisOutro_loop:
            globals()[paramName] = thisOutro_loop[paramName]
    
    for thisOutro_loop in outro_loop:
        outro_loop.status = STARTED
        if hasattr(thisOutro_loop, 'status'):
            thisOutro_loop.status = STARTED
        currentLoop = outro_loop
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        # abbreviate parameter names if possible (e.g. rgb = thisOutro_loop.rgb)
        if thisOutro_loop != None:
            for paramName in thisOutro_loop:
                globals()[paramName] = thisOutro_loop[paramName]
        
        # --- Prepare to start Routine "outro" ---
        # create an object to store info about Routine outro
        outro = data.Routine(
            name='outro',
            components=[text_2, etRecord_2, key_resp_2],
        )
        outro.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        text_2.setText(outro_txt)
        # create starting attributes for key_resp_2
        key_resp_2.keys = []
        key_resp_2.rt = []
        _key_resp_2_allKeys = []
        # store start times for outro
        outro.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        outro.tStart = globalClock.getTime(format='float')
        outro.status = STARTED
        outro.maxDuration = None
        # keep track of which components have finished
        outroComponents = outro.components
        for thisComponent in outro.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "outro" ---
        thisExp.currentRoutine = outro
        outro.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # if trial has changed, end Routine now
            if hasattr(thisOutro_loop, 'status') and thisOutro_loop.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *text_2* updates
            
            # if text_2 is starting this frame...
            if text_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                text_2.frameNStart = frameN  # exact frame index
                text_2.tStart = t  # local t and not account for scr refresh
                text_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(text_2, 'tStartRefresh')  # time at next scr refresh
                # update status
                text_2.status = STARTED
                text_2.setAutoDraw(True)
            
            # if text_2 is active this frame...
            if text_2.status == STARTED:
                # update params
                pass
            
            # *etRecord_2* updates
            if etRecord_2.status == NOT_STARTED:
                etRecord_2.frameNStart = frameN  # exact frame index
                etRecord_2.tStart = t  # local t and not account for scr refresh
                etRecord_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(etRecord_2, 'tStartRefresh')  # time at next scr refresh
                etRecord_2.status = STARTED
            
            # if etRecord_2 is stopping this frame...
            if etRecord_2.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > etRecord_2.tStartRefresh + 0-frameTolerance:
                    # keep track of stop time/frame for later
                    etRecord_2.tStop = t  # not accounting for scr refresh
                    etRecord_2.tStopRefresh = tThisFlipGlobal  # on global time
                    etRecord_2.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.addData('etRecord_2.stopped', t)
                    # update status
                    etRecord_2.status = FINISHED
                    etRecord_2.stop()
            
            # *key_resp_2* updates
            waitOnFlip = False
            
            # if key_resp_2 is starting this frame...
            if key_resp_2.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_resp_2.frameNStart = frameN  # exact frame index
                key_resp_2.tStart = t  # local t and not account for scr refresh
                key_resp_2.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_resp_2, 'tStartRefresh')  # time at next scr refresh
                # update status
                key_resp_2.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_resp_2.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_resp_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
            if key_resp_2.status == STARTED and not waitOnFlip:
                theseKeys = key_resp_2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_resp_2_allKeys.extend(theseKeys)
                if len(_key_resp_2_allKeys):
                    key_resp_2.keys = _key_resp_2_allKeys[-1].name  # just the last key pressed
                    key_resp_2.rt = _key_resp_2_allKeys[-1].rt
                    key_resp_2.duration = _key_resp_2_allKeys[-1].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=outro,
                )
                # skip the frame we paused on
                continue
            
            # has a Component requested the Routine to end?
            if not continueRoutine:
                outro.forceEnded = routineForceEnded = True
            # has the Routine been forcibly ended?
            if outro.forceEnded or routineForceEnded:
                break
            # has every Component finished?
            continueRoutine = False
            for thisComponent in outro.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "outro" ---
        for thisComponent in outro.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for outro
        outro.tStop = globalClock.getTime(format='float')
        outro.tStopRefresh = tThisFlipGlobal
        # check responses
        if key_resp_2.keys in ['', [], None]:  # No response was made
            key_resp_2.keys = None
        outro_loop.addData('key_resp_2.keys',key_resp_2.keys)
        if key_resp_2.keys != None:  # we had a response
            outro_loop.addData('key_resp_2.rt', key_resp_2.rt)
            outro_loop.addData('key_resp_2.duration', key_resp_2.duration)
        # the Routine "outro" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        # mark thisOutro_loop as finished
        if hasattr(thisOutro_loop, 'status'):
            thisOutro_loop.status = FINISHED
        # if awaiting a pause, pause now
        if outro_loop.status == PAUSED:
            thisExp.status = PAUSED
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[globalClock], 
            )
            # once done pausing, restore running status
            outro_loop.status = STARTED
    # completed 1 repeats of 'outro_loop'
    outro_loop.status = FINISHED
    
    
    # mark experiment as finished
    endExperiment(thisExp, win=win)


def saveData(thisExp):
    """
    Save data from this experiment
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    filename = thisExp.dataFileName
    # these shouldn't be strictly necessary (should auto-save)
    thisExp.saveAsWideText(filename + '.csv', delim='auto')
    thisExp.saveAsPickle(filename)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    # stop any playback components
    if thisExp.currentRoutine is not None:
        for comp in thisExp.currentRoutine.getPlaybackComponents():
            comp.stop()
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # return console logger level to WARNING
    logging.console.setLevel(logging.WARNING)
    # mark experiment handler as finished
    thisExp.status = FINISHED
    # run any 'at exit' functions
    for fcn in runAtExit:
        fcn()
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    thisExp.abort()  # or data files will save again on exit
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


# if running this experiment as a script...
if __name__ == '__main__':
    # call all functions in order
    expInfo = showExpInfoDlg(expInfo=expInfo)
    thisExp = setupData(expInfo=expInfo)
    logFile = setupLogging(filename=thisExp.dataFileName)
    win = setupWindow(expInfo=expInfo)
    setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)
    run(
        expInfo=expInfo, 
        thisExp=thisExp, 
        win=win,
        globalClock='float'
    )
    saveData(thisExp=thisExp)
    quit(thisExp=thisExp, win=win)
