import tdm_loader

import numpy as np
from scipy.optimize import curve_fit
import pandas as pd

import matplotlib.pyplot as plt


class IndentCurve:
    def __init__(self, TDMPath):
        
        TDM = tdm_loader.OpenFile(TDMPath)
        self.FilePath = TDMPath
        self.NoSegments = len(TDM.channel(3, 7))
        
        self.Time = []
        self.Disp = []
        self.Load = []

        start = 0
        for npoints in TDM.channel(3, 7).astype(int):
            self.Time.append(TDM.channel(2, 0)[start: start + npoints])
            self.Disp.append(TDM.channel(2, 1)[start: start + npoints])
            self.Load.append(TDM.channel(2, 2)[start: start + npoints])
            start += npoints
        
        self.TimeUnit = TDM.channel_unit(2, 0)
        self.DispUnit = TDM.channel_unit(2, 1)
        self.LoadUnit = TDM.channel_unit(2, 2)
        
        feedback = TDM.channel(3, 6)[-1]
        if feedback == 0:
            self.Feedback = "OpenLoop"
        elif feedback == 1:
            self.Feedback = "DisplacementControl"
        elif feedback == 5:
            self.Feedback = "LoadControl"
        else:
            self.Feedback = "UnknownFeedbackType"
            
        self.LoadFunction = []
        for ind in range(2,self.NoSegments):
            self.LoadFunction.append((TDM.channel(3,3)[ind],
                                      TDM.channel(3,4)[ind],
                                      TDM.channel(3,5)[ind],
                                      TDM.channel_unit(3,5)))    
            
    def WorkComputation(self):
        works = []
        for i in range(2,self.NoSegments):
            works.append(np.trapz(self.Load[i], self.Disp[i]))
        
        return works
    
    
    def PrintLoadFunctionInfo(self): 
        LFSeg = self.NoSegments-2
        
        
        unit = self.LoadFunction[0][3]
        
        if unit.endswith("N"):
            controlled = "Load"
        elif unit.endswith("m"):
            controlled = "Displacement"
        
        msg = "File: {}\n".format(self.FilePath) 
        msg  += "Load Function consists of {} segments:\n".format(LFSeg)
        for i in range(len(self.LoadFunction)):
            msg += "   -S{}: {} seconds segment with {} from {} to {} {}\n"\
                   .format(i+1, 
                           self.LoadFunction[i][0], 
                           controlled, 
                           self.LoadFunction[i][1], 
                           self.LoadFunction[i][2], 
                           unit)
        msg += "Feedback Mode: {}".format(self.Feedback)
        print(msg)
     
    def PrintTDMLayout(self):
        TDM = tdm_loader.OpenFile(self.FilePath)

        NGroups = TDM.no_channel_groups()

        NChannels = []
        for i in range(NGroups):
            NChannels.append(TDM.no_channels(i))
            
        for i in range(NGroups):
            print('ChannelGroup {}: '.format(i), TDM.channel_group_name(i))
            for j in range(NChannels[i]):
                print(j, 
                      TDM.channel_name(i,j),
                      " :", 
                      TDM.channel_description(i,j))
                
    def PlotFullIndentation(self):
        fig, (ax1, ax2, ax3) = plt.subplots(1,3)
        for ind in range(self.NoSegments):
            ax1.plot(self.Disp[ind], self.Load[ind])
            ax2.plot(self.Time[ind], self.Load[ind])
            ax3.plot(self.Time[ind], self.Disp[ind])

def WindowLinearFit(x, y, LowerPercent, UpperPercent):
    NoPoints = len(x)
    LowerPoint = int(NoPoints*LowerPercent/100)
    UpperPoint = int(NoPoints*UpperPercent/100)
    
    aux = 1
    if np.average(np.diff(x)) < 0: 
        aux = -1
        
    x2fit = x[::aux][LowerPoint:UpperPoint]
    y2fit = y[::aux][LowerPoint:UpperPoint]
    r = np.polyfit(x2fit, 
                   y2fit, 
                   1)
    xfine = np.arange(np.min(x2fit), 
                      np.max(x2fit), 
                      np.average(np.abs(np.diff(x)))*1e-2 )
    
    return r, xfine, np.polyval(r,xfine)

def WindowOliverAndPharrFit(x, y, LowerPercent, UpperPercent):
    
   
    if np.average(np.diff(x)) < 0: 
        x = x[::-1]
        y = y[::-1]
        
                      
    NoPoints = len(x)
    
    LowerPoint = int(NoPoints*LowerPercent/100)
    UpperPoint = int(NoPoints*UpperPercent/100)
    
    rhf = np.polyfit(x[:int(NoPoints*0.05)], 
                     y[:int(NoPoints*0.05)], 
                     1)
    #print(rhf)
    ExtrapolatedHf = -rhf[1]/rhf[0]
    
    ListOfHf = np.arange(0, np.min(x), 0.05)
    #print(ExtrapolatedHf, np.min(x),ListOfHf)
    res = []
    for Hf in ListOfHf:
        x2fit = np.log(x[LowerPoint:UpperPoint]-Hf)
        y2fit = np.log(y[LowerPoint:UpperPoint])
        
        r = np.polyfit(x2fit,
                       y2fit,
                       1, full = True)
        
        A = np.exp(r[0][1])
        m = r[0][0]
        res.append(r[1])
    #plt.figure(); plt.plot(ListOfHf, res)
    
    #print(A, m, ExtrapolatedHf, r[1])
    #print(np.sum((np.polyval(np.polyfit(x2fit,y2fit,1), x2fit) - y2fit)**2))
    
    xfine = np.arange(np.min(x[LowerPoint:UpperPoint]), 
                      np.max(x[LowerPoint:UpperPoint]), 
                      np.average(np.abs(np.diff(x)))*1e-2 )
    OptHf = ListOfHf[np.argmin(res)]
    #print('min res: ', np.min(res), "  at Hf:", OptHf )
    
    x2fit = np.log(x[LowerPoint:UpperPoint]-OptHf)
    y2fit = np.log(y[LowerPoint:UpperPoint])
    
    r = np.polyfit(x2fit,
                   y2fit,
                   1, full = True)
    
    A = np.exp(r[0][1])
    m = r[0][0]
    
    return A, m, OptHf , xfine, A*(xfine-OptHf)**m
                
if __name__ == "__main__":
    
    tdm_file = "P14 LC.tdm"
    
    curva = IndentCurve(tdm_file)

    curva.PrintLoadFunctionInfo()        
    curva.PlotFullIndentation()
    works = curva.WorkComputation()
    print("Ratio Wload/Wunload", np.abs(works[-1]/(works[0]+works[1])))

    
    A, m, Hf, x, y = WindowOliverAndPharrFit(curva.Disp[-1], curva.Load[-1], 10, 95)
    
    S = A*m*(np.max(curva.Disp[-1])-Hf)**(m-1)
    b = np.max(curva.Load[-1]) - S*np.max(curva.Disp[-1])
    SLine = S*x+b
    
    plt.figure()    
    plt.ylim((0,1.02*np.max(curva.Load[-1])))
    
    plt.plot(curva.Disp[-1], curva.Load[-1],
             curva.Disp[-2], curva.Load[-2],
             curva.Disp[-3], curva.Load[-3])
    
    plt.plot(x, y)
    plt.plot(x, SLine)
    