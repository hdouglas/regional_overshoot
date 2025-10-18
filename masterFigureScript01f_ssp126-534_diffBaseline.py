#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 20 14:29:53 2023

@author: hunterdouglas
"""

# =============================================================================
# IMPORTANT!!
# =============================================================================

# Note: this is an in-progress version of the code. I am working on a clean, 
# sharable version. If you would like an update on this, please send me an email
# at hunter.douglas[at]pg.canterbury.ac.nz. 


# =============================================================================
# IMPORTANT!!
# =============================================================================


# This version uses a different baseline for comparing de-emergence
# Here, I'm using the lowest common overshoot temperature, which differs by model.

import matplotlib.pyplot as plt
import numpy as np
import cartopy
import cartopy.crs as ccrs
import matplotlib as mpl
import matplotlib.ticker as mticker
from cartopy.mpl.ticker import (LongitudeFormatter, LatitudeFormatter)
from cartopy.util import add_cyclic_point
import regionmask
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import matplotlib.patches as patches
import scipy.stats as ss
import pandas as pd
import time
import seaborn as sns
from natsort import natsorted
import xesmf as xe
import os
import xarray as xr

from shapely.geometry import MultiLineString
from shapely.geometry import Point, LineString

# =============================================================================
# Header info
# =============================================================================
 
# Specify variables to plot
plotVars = ['od550'] #['od550','amoc','temp' ,'SN','pr','tasmax','Rx1d','tasstd','prstd','prSN','itcz'] # ['od550', 'siconc', 'amoc', 'temp', 'cre', 'br', 'SN', 'pr', 'Csink', 'tasmax', 'Rx1d', 'Rx5d', 'tasstd', 'prstd','prSN']

badVars = []

# Set whether or not to save the figures (overwrite)
figSave = True

# Set whether or not to trim the model list to just those models common to both scenarios (needed if more than just SN in plotVars)
trimOn = True

# Set whether or not to plot the figures for single models
singleModPlot = False

# Set whether to squash all GISS models into one
GISSsquash = False # True

# S/N thresholds
# SNth = 1.0 # all scenarios
SNth_x = 1.0 # extended scenarios

# kg m-2 s-1 to mm yr-1
prConv = 60*60*24#*365.25
prConvAnn = 60*60*24*365.25

# Directories for each variable
tasDir = '/Volumes/PhD/douglahu/CMIP6_data/tas/Amon/01_MM_output/'
amocDir = '/Volumes/PhD/douglahu/CMIP6_data/amoc/Omon/01_MM_output/'
siDir = '/Volumes/PhD/douglahu/CMIP6_data/siconc/SImon/01_MM_output/'
creDir = '/Volumes/PhD/douglahu/CMIP6_data/rlsut/Amon/01_MM_output/'
aerDir = '/Volumes/PhD/douglahu/CMIP6_data/od550aer/AERmon/01_MM_output/'
brDir = '/Volumes/PhD/douglahu/CMIP6_data/br/Amon/01_MM_output/'
prDir = '/Volumes/PhD/douglahu/CMIP6_data/pr/Amon/01_MM_output/'
CDir = '/Volumes/PhD/douglahu/CMIP6_data/Csink/LOmon/01_MM_output/'
LRDir = '/Volumes/PhD/douglahu/CMIP6_data/LR/Amon/01_MM_output/'
HadCellDir = '/Volumes/PhD/douglahu/CMIP6_data/uas/Amon/01_MM_output/'

tasmaxDir = '/Volumes/PhD/douglahu/CMIP6_data/tasmax/day/01_MM_output/'
Rx1dDir = '/Volumes/PhD/douglahu/CMIP6_data/pr/day/01_MM_output/'
Rx5dDir = '/Volumes/PhD/douglahu/CMIP6_data/pr/day/01_MM_output/'
tasstdDir = '/Volumes/PhD/douglahu/CMIP6_data/tas/day/01_MM_output/'
prstdDir = '/Volumes/PhD/douglahu/CMIP6_data/pr/day/01_MM_output/'

carbonDir = '/Volumes/PhD/douglahu/CMIP6_data/Csink/LOmon/01_MM_output/'

plotOutPathPaper = '/Users/hunterdouglas/Documents/PhD/Exercises/RevEmSSP/Plots/OS_SVGs/'
# plotOutPathPaper = '/Users/hunterdouglas/Documents/PhD_coding/RevEmSSP/Plots/SVGs/'

areaPath = '/Volumes/PhD/douglahu/SSP_data/landAreas_0.5deg.nc'
bandNames_trim = ['Global avg', 'Sea', 'Land', 'Land (excl. Antarctica)']

# Load common data
scenarios = ['ssp126','ssp534-over']
scenLabs = {'ssp126':'SSP1-2.6','ssp534-over':'SSP5-3.4-OS'}
netZeroYrs = [2056, 2084]
baseline = [1995,2015]

Yend = 2300 
binWidth = 21 # Length of rolling average in years
mdpt = round(binWidth/2+0.1) # the integer index for finding the middle of the bin
# endLine = [Yend-binWidth+1,Yend]
Yend_ra = Yend+1-mdpt

# Kelvin to Celsius conversion factor
K2C = -273.15

# emergeArr2way_orig = xr.open_dataarray(tasDir+'emergeArr2way_1pctCO2.nc')

# Set the fonts
from matplotlib import rc
rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
# rc('font',**{'family':'serif','serif':['Times']})
rc('text', usetex=False)
SMALL_SIZE = 13
MEDIUM_SIZE = 14
BIGGER_SIZE = 18
plt.rc('font', size=MEDIUM_SIZE)          # controls default text sizes
plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
plt.rc('axes', labelsize=MEDIUM_SIZE)    # fontsize of the x and y labels
plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
plt.rc('legend', fontsize=SMALL_SIZE)    # legend fontsize
plt.rc('figure', titlesize=BIGGER_SIZE)  # fontsize of the figure title

# Initialise the figure counter
figi=0

###----Calculate the de-emergence array----###
tHold = 1.0 # Set the emergence threshold

SNarr_126 = xr.open_dataarray(tasDir+'MM_SN_1ens_OSbase_ssp126_ext.nc')
SNarr_534 = xr.open_dataarray(tasDir+'MM_SN_1ens_OSbase_ssp534-over_ext.nc')
# emergeArr_126 = get_emerge_arr(SNarr_126, [2280,2300], SNth_x)
# emergeArr_534 = get_emerge_arr(SNarr_534, [2280,2300], SNth_x)


# # Specify the trimmed list of models
# commonMods = ['ACCESS-ESM1-5',
#             'CNRM-ESM2-1',
#             'CanESM5',
#             'MIROC-ES2L',
#             'NorESM2-LM',
#             'UKESM1-0-LL']

commonMods = natsorted(list(set(SNarr_126.model.values) & set(SNarr_534.model.values)))

# TrimModList
# commonMods = ['ACCESS-ESM1-5', 'CESM2', 'CNRM-ESM2-1', 'CanESM5',
#                 'GFDL-ESM4', 'MIROC-ES2L', 'NorESM2-LM', 'UKESM1-0-LL']
# commonMods = ['ACCESS-ESM1-5', 'CESM2-WACCM', 'CanESM5', 'EC-Earth3-Veg',
#               'IPSL-CM6A-LR', 'MIROC-ES2L', 'MRI-ESM2-0']
# commonMods = ['ACCESS-ESM1-5', 'CanESM5', 'EC-Earth3-Veg',
#               'IPSL-CM6A-LR', 'MIROC-ES2L', 'MRI-ESM2-0']

###--------###

###----Set target GWL----###

targetGWLs = ['commonMin','end'] # 'commonMin', 'match126-534' #  2.0 # 1.5 #2.0 # 'end'

for targetGWL in targetGWLs:
    
    if targetGWL == 'commonMin':
        GWL_label = '$t_{OE}$'
    elif targetGWL == 'end':
        GWL_label = '$t_{end}$'
    
    eqYearsAll = xr.open_dataarray(tasDir+'eqYearsAll_'+targetGWL+'_BLadj_ext.nc')
    eqYearsMMM = xr.open_dataarray(tasDir+'eqYearsAll_MMM_'+targetGWL+'_BLadj_ext.nc')
    
    # eqYearsAll = xr.open_dataarray(tasDir+'eqYearsAll_end_BLadj_ext.nc')
    # eqYearsMMM = xr.open_dataarray(tasDir+'eqYearsAll_MMM_end_BLadj_ext.nc')
    
    sciRegions = 'ar6.all' # 'giorgi' # 
    
    # Set parameters for common grid
    interpMethod = 'bilinear'
    dlat = 2.5 # Size (in degrees) of latitude of each grid cell
    dlon = 2.5 # Size (in degrees) of longitude of each grid cell
    lat = np.arange(-90+dlat/2, 90, dlat)
    lon = np.arange(0+dlon/2, 360, dlon)
    ds_out = xr.Dataset({'lat': (['lat'], lat), 'lon': (['lon'], lon),})  
    
    # Load the region masks
    if sciRegions == 'giorgi':
        regions = regionmask.defined_regions.giorgi.to_dataframe()  #ar6.land #ar6.all #srex
        mask = regionmask.defined_regions.giorgi.mask(lon, lat)
        i = 1.0
    elif sciRegions == 'ar6.all':
        regions = regionmask.defined_regions.ar6.all.to_dataframe()  #ar6.land #ar6.all #srex
        mask = regionmask.defined_regions.ar6.all.mask(lon, lat)
        i = 0.0
    else:
        raise Exception("Pick either 'giorgi' or 'ar6.all'")
        
    # Make boolean masks for each of the n regions in one dataarray
    maskNd = xr.DataArray(data=np.nan, dims=['lat','lon','region'], 
                           coords=[lat,lon,regions.abbrevs.values])
    
    for thisRegion in regions.abbrevs.values:
        thisMask = mask.where(mask==i, other=np.nan)
        thisMask = thisMask.where(np.isnan(thisMask), other=1)
        thisMask = thisMask.where(thisMask==1,other=0)
        maskNd.loc[dict(region=thisRegion)] = thisMask
        i+=1
    
    # Make a custom region that combines WCE, EEU, and WSB (17, 18, 29... WAN is 45)
    maskEURA = maskNd.copy(deep=True)
    maskEURA = maskEURA.loc[dict(region=['WCE','EEU','WSB'])].sum('region')
    
    # Make custom regions for continents
    # Make a custom region that combines WCE, EEU, and WSB (17, 18, 29... WAN is 45)
    maskNAme = maskNd.copy(deep=True)
    maskNAme = maskNAme.loc[dict(region=['NWN','NEN','WNA','CNA','ENA','NCA','SCA','CAR'])].sum('region')
    maskSAme = maskNd.copy(deep=True)
    maskSAme = maskSAme.loc[dict(region=['NWS','NSA','NES','SAM','SWS','SES','SSA'])].sum('region')
    maskNAfM = maskNd.copy(deep=True)
    maskNAfM = maskNAfM.loc[dict(region=['MED','SAH','WCA','ARP'])].sum('region')
    maskSAfr = maskNd.copy(deep=True)
    maskSAfr = maskSAfr.loc[dict(region=['WAF','CAF','NEAF','SEAF','WSAF','ESAF','MDG'])].sum('region')
    maskEuro = maskNd.copy(deep=True)
    maskEuro = maskEuro.loc[dict(region=['NEU','WCE','EEU','MED'])].sum('region')
    maskCNEA = maskNd.copy(deep=True)
    maskCNEA = maskCNEA.loc[dict(region=['RAR','WSB','ESB','RFE','ECA','TIB','EAS'])].sum('region')
    maskSSEA = maskNd.copy(deep=True)
    maskSSEA = maskSSEA.loc[dict(region=['SAS','SEA'])].sum('region')
    maskAust = maskNd.copy(deep=True)
    maskAust = maskAust.loc[dict(region=['NAU','CAU','EAU','SAU','NZ'])].sum('region')
    
    for i in np.arange(0,len(maskNd.region.values)):
        print(str(i)+': '+maskNd.region.values[i])
    
    
    ###----Function Library----###
    
    # Function to get the (de)emergence array 
    def get_emerge_arr(da, P1, tHold, posneg=False):
        if posneg:
            # Peak values (max or min as S/N can be positive or negative)
            SNmax = da.max('year')
            SNmin = da.min('year')
            SNpeak = SNmax.where(SNmax>abs(SNmin),other=0.0)+SNmin.where(abs(SNmin)>SNmax,other=0.0)
            SNpeak = abs(SNpeak)
        else:
            # Dropping the max or min qualifier for this instance. Just looking for max. 
            SNpeak = da.max('year')
    
        # Values at experiment start
        # SNstart = da.loc[dict(year=slice(P0[0],P0[1]))].mean('year')
        # Values at experiment end
        SNend = da.loc[dict(year=slice(P1[0],P1[1]))].mean('year')
    
        # Create mask arrays for areas that emerge and de-emerge
        emergeArr = xr.DataArray(data=1.0, dims=['lat','lon','model'], coords=[da.lat, da.lon, da.model])
        emergeArr = emergeArr.where(SNpeak > tHold, other=0.0)
        deemergeArr = emergeArr.where(SNend < tHold, other=0.0)
    
        # Combine so 1 = emerges but doesn't de-emerge, -1 = de-emerges, 0 = never emerges
        emergeArr2way_out = emergeArr - 2*deemergeArr
        emergeArr2way_out = emergeArr2way_out.assign_attrs(threshold=tHold)
        return emergeArr2way_out
    
    # Function to get the (de)emergence array, this time by model, using the date of the return to the minimum overshoot level as the "end" period
    def get_emerge_arr_perMod_OSbase(da, tHold, thisScen, posneg=True):
        # Create mask arrays for areas that emerge and de-emerge
        emergeArr = xr.DataArray(data=1.0, dims=['lat','lon','model'], coords=[da.lat, da.lon, da.model])
        SNend = xr.DataArray(data=np.nan, dims=['lat','lon','model'], coords=[da.lat, da.lon, da.model])
        
        if posneg:
            # Peak values (max or min as S/N can be positive or negative)
            SNmax = da.max('year')
            SNmin = da.min('year')
            SNpeak = SNmax.where(SNmax>abs(SNmin),other=0.0)+SNmin.where(abs(SNmin)>SNmax,other=0.0)
            SNpeak = abs(SNpeak)
        else:
            # Dropping the max or min qualifier for this instance. Just looking for max. 
            SNpeak = da.max('year')
    
        for thisMod in da.model.values:
            P1 = [0,0]
            endEqYr = eqYearsAll.loc[dict(scenario=thisScen, model=thisMod, period='fall')]
            P1[0] = endEqYr - 10
            P1[1] = endEqYr + 10
            SNend.loc[dict(model=thisMod)] = da.loc[dict(model=thisMod, year=slice(P1[0],P1[1]))].mean('year')  
        
        emergeArr = emergeArr.where(SNpeak > tHold, other=0.0)
        deemergeArr = emergeArr.where(SNend < tHold, other=0.0)
    
        # Combine so 1 = emerges but doesn't de-emerge, -1 = de-emerges, 0 = never emerges
        emergeArr2way_out = emergeArr - 2*deemergeArr
        emergeArr2way_out = emergeArr2way_out.assign_attrs(threshold=tHold)
        return emergeArr2way_out
    
    # Function to get the number of models in an array with non-nan values
    def modCheck(da):
        modList=[]
        for thisMod in da.model.values:
            if not np.isnan(da.loc[dict(model=thisMod)]).all():
                modList.append(thisMod)
        return modList
    
    # Function to return p-value array and Wilks' adjusted alpha as signficance threshold
    def change_significance_test(arr0, arr1, sAlpha):
        pValArr = xr.DataArray(data=np.nan, dims=['lat','lon'], coords=[arr0.lat,arr0.lon], 
                               name='p-values')
    
        # Two-sided student's t-test
        tStats, pVals = ss.ttest_ind(arr0, arr1, axis=2, nan_policy='omit')
        pValArr[:] = pVals
        
        # Apply the Wilks' False Discovery Rate approach to get an adjusted alpha to use as a p-value threshold
        pVals1D = pValArr.values.flatten()
        WilksList = np.arange(len(pVals1D))/len(pVals1D)*sAlpha
        alphaCrit = 0
        for i in np.arange(len(pVals1D)):
            if pVals1D[i] <= WilksList[i] and pVals1D[i] > alphaCrit:
                alphaCrit = pVals1D[i]
        
        return pValArr, alphaCrit
    
    # Function for simpler stat test: where do x% of models agree change is in the same direction?
    def change_sign_agree(arr0, arr1, tHold):
        # nMods = len(arr0.model)
        nMods0 = len(modCheck(arr0))
        nMods1 = len(modCheck(arr1))
        if nMods0 != nMods1:
            print('WARNING! Different number of models with results for the two arrays')
        diffArr = arr1 - arr0
        posArr = diffArr.where(diffArr > 0.0, other=0.0)
        posArr = posArr.where(posArr==0.0, other=1.0)
        posArr = posArr.sum('model')/nMods0
        negArr = diffArr.where(diffArr < 0.0, other=0.0)
        negArr = negArr.where(negArr==0.0, other=1.0)
        negArr = negArr.sum('model')/nMods0
        agreeArr = xr.DataArray(data=1.0, dims=['lat','lon'], coords=[arr0.lat,arr0.lon])
        posAgree = agreeArr.where(posArr >= tHold, other=0.0)
        negAgree = agreeArr.where(negArr >= tHold, other=0.0)
        agreeArr = posAgree + negAgree
        return agreeArr
    
    # Function for simpler stat test: where do x% of models agree sign is the same?
    def sign_agree(arr0, tHold):
        # nMods = len(arr0.model)
        nMods0 = len(modCheck(arr0))
        posArr = arr0.where(arr0 > 0.0, other=0.0)
        posArr = posArr.where(posArr==0.0, other=1.0)
        posArr = posArr.sum('model')/nMods0
        negArr = arr0.where(arr0 < 0.0, other=0.0)
        negArr = negArr.where(negArr==0.0, other=1.0)
        negArr = negArr.sum('model')/nMods0
        agreeArr = xr.DataArray(data=1.0, dims=['lat','lon'], coords=[arr0.lat,arr0.lon])
        posAgree = agreeArr.where(posArr >= tHold, other=0.0)
        negAgree = agreeArr.where(negArr >= tHold, other=0.0)
        agreeArr = posAgree + negAgree
        return agreeArr
    
    # A global plotting function for difference between two arrays
    def basic_plotter_plusDiff(arr0, arr1, lvls, cmp, figi, ttl, agreeOn=False, tHold=0.7,
                               NZcrop=False, changePC=False, PCbothBase=False, modCount=True,
                               cBarLab='', ITCZon=False):
    
        # thisArray = arr1 - arr0
        
        if changePC:
            print('Calculating change as percentage change.')
            if PCbothBase:
                thisArray = (arr1 - arr0)/((arr0+arr1)/2)*100
            else:
                thisArray = (arr1 - arr0)/arr0*100
        else:
            print('Calculating change as absolute change.')
            thisArray = arr1 - arr0
        
        try:
            thisArray = thisArray.mean('model')
            # Get list of models that de-emerge
            arr0mods = modCheck(arr0)
            arr1mods = modCheck(arr1)
            multiMod = True
        except:
            print('No model dimension')
            multiMod = False
    
        # plt.rc('font', size=10)
        levels = lvls 
        cmap = cmp 
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray.lon>180):
            thisArray = thisArray.assign_coords(lon=(((thisArray.lon + 180) % 360) - 180))
            thisArray = thisArray.sortby('lon')
        
        data_crs = ccrs.PlateCarree()
        
        if NZcrop:
            # proj = ccrs.LambertConformal(central_longitude=167.5, central_latitude=-40.0, cutoff=-60)
            # fig = plt.figure(figi, figsize=(5,7))
            # ax = fig.add_subplot(111, projection=proj, aspect='auto')
            # ax.set_extent([155, 180, -51, -29], crs=ccrs.PlateCarree())
            proj = ccrs.AzimuthalEquidistant(central_longitude=167.5, central_latitude=-40.0, false_easting=0.0, false_northing=0.0, globe=None)
            fig = plt.figure(figi, figsize=(5,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
            ax.set_extent([155, 180, -51, -29], crs=ccrs.PlateCarree())
            
        else:
            proj = ccrs.Robinson(central_longitude=0)
            fig = plt.figure(figi, figsize=(10,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
        
        lon = thisArray.coords['lon']
        # print("Original shape: ", thisArray.shape)
        lon_idx = thisArray.dims.index('lon')
    
        cf = ax.pcolormesh(lon, thisArray.lat.values, thisArray, 
                           vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=data_crs, cmap = cmap)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend='both')
        
        if changePC:
            cb.set_label('% change')
        else:
            try:
                cb.set_label(arr0.attrs['units'])
            except:
                cb.set_label(cBarLab)
    
        # Gridline customisation
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linewidth=2, color='lightgrey', alpha=0.5, linestyle=':')
        gl.xlocator = mticker.FixedLocator([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
        gl.xlabel_style = {'size': 15, 'color': 'gray'}
        gl.xlabel_style = {'color': 'red', 'weight': 'bold'}
           
        ax.coastlines(linewidth=0.5)
        
        if multiMod and modCount:
            ax.set_title(ttl+' ('+str(len(arr1mods))+' models)')
        else:
            ax.set_title(ttl)
        
        if agreeOn:
            agreeArr = change_sign_agree(arr0, arr1, tHold)
            # I get errors if the longitude isn't from -180 to 180, so reassign coords:
            if np.max(agreeArr.lon>180):
                agreeArr = agreeArr.assign_coords(lon=(((agreeArr.lon + 180) % 360) - 180))
                agreeArr = agreeArr.sortby('lon')
            wrap_data_st, wrap_lon_st = add_cyclic_point(agreeArr, coord=lon, axis=lon_idx)
            st = ax.contourf(wrap_lon_st, agreeArr.lat.values, wrap_data_st, 
                             [0.0,0.9,1.1],hatches=['///',None], #['///',None], #['xxxxx',None], 
                             colors='none', projection=proj, transform=data_crs, zorder=2.1)
        
        
        if ITCZon:
            # Add the ITCZ
            print('>>Plotting the ITCZ')
            
            line0 = arr_to_LS(itczArr_f.loc[dict(scenario='ssp126')].mean('model'))
            line1 = arr_to_LS(itczArr_f.loc[dict(scenario='ssp534-over')].mean('model'))
            
            # line0 = arr_to_LS(itczArr_f.loc[dict(scenario='ssp126',model='MRI-ESM2-0')])
            # line1 = arr_to_LS(itczArr_f.loc[dict(scenario='ssp534-over',model='MRI-ESM2-0')])
        
            ax.add_geometries(line0, ccrs.PlateCarree(),edgecolor='black', facecolor='none', alpha = 0.75, linewidth=1.5, linestyle='solid')
            # ax.add_geometries(line1, ccrs.PlateCarree(),edgecolor='red', facecolor='none', alpha = 0.8, linewidth=1.5, linestyle='solid')
        
        
        # ax.plot(56.25, 51.25, marker='.', color='red', markersize=5, alpha=0.7, transform=ccrs.Geodetic())
        # ax.set_global()
        
        # ax.text(0,0,
        
        return fig
    
    
    # Plot difference in some variable at the same GWL. This version for different periods by model. 
    def difference_plotter_gwl(inArray, binW, lvls, cmp, ttl, figi, 
                               statOn=False, sAlpha=0.1, agreeOn=False, tHold=0.75,
                               thisScen='', restrictMods=False, changePC=False, 
                               exceptions=[], SahelON=False, oceanMask=False, regiON=False, 
                               NZcrop=False, cBarLab='', modCount=True, doSquash=False, ITCZon=False):
        
        if statOn and agreeOn:
            raise Exception('Choose only one measure of significance')
            
        # Remove exception models
        thisModList = list(inArray.model.values)
        for thisMod in exceptions:
            print('Excluding '+thisMod)
            thisModList.remove(thisMod)
        inArray = inArray.loc[dict(model=thisModList)]
        
        plotArr = xr.DataArray(data=np.nan, dims=['lat','lon','model'], 
                               coords=[inArray.lat,inArray.lon,inArray.model])
        
        arr0 = xr.DataArray(data=np.nan, dims=['lat','lon','model'], 
                               coords=[inArray.lat,inArray.lon,inArray.model])
        arr1 = xr.DataArray(data=np.nan, dims=['lat','lon','model'], 
                               coords=[inArray.lat,inArray.lon,inArray.model])
        
        binHalf = round((binW+0.1)/2)
        
        if ITCZon:
            print('>>Loading ITCZ data')
            itczInArr = xr.open_dataarray(prDir+'ITCZ_'+thisScen+'.nc')
            itczInArr_ra = itczInArr.rolling(year=binW, center=True).mean()
            itczArr = xr.DataArray(data=np.nan, dims=['model','lon','period'], 
                                   coords=[itczInArr.model.values,itczInArr.lon.values,['rise','fall']])
        
        for thisMod in inArray.model.values:
            try:
                var_ra = inArray.loc[dict(model=thisMod)].rolling(year=binW, center=True).mean()
                thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
                thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
                var_P0 = var_ra.loc[dict(year= thisEqYr_r)]
                var_P1 = var_ra.loc[dict(year= thisEqYr_f)] 
                if changePC:
                    print('Calculating change as percentage change.')
                    plotArr.loc[dict(model=thisMod)] = (var_P1 - var_P0)/var_P0*100
                else:
                    print('Calculating change as absolute change.')
                    plotArr.loc[dict(model=thisMod)] = var_P1 - var_P0
                arr0.loc[dict(model=thisMod)] = var_P0
                arr1.loc[dict(model=thisMod)] = var_P1
                
                if ITCZon:
                    itczArr.loc[dict(model=thisMod,period='rise')] = itczInArr_ra.loc[dict(model=thisMod,year=thisEqYr_r)]
                    itczArr.loc[dict(model=thisMod,period='fall')] = itczInArr_ra.loc[dict(model=thisMod,year=thisEqYr_f)]
                
            except:
                pass
        
        # Get list of models that de-emerge
        arr0mods = modCheck(arr0)
        arr1mods = modCheck(arr1)    
        arr01mods = list(set(arr0mods) & set(arr1mods))
        
        if restrictMods:
            plotArr = plotArr.loc[dict(model=arr01mods)]
            arr0 = arr0.loc[dict(model=arr01mods)]
            arr1 = arr1.loc[dict(model=arr01mods)]
    
        # plt.rc('font', size=10)
        levels = lvls 
        cmap = cmp 
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(plotArr.lon>180):
            plotArr = plotArr.assign_coords(lon=(((plotArr.lon + 180) % 360) - 180))
            plotArr = plotArr.sortby('lon')
        
        if NZcrop:
            proj = ccrs.AzimuthalEquidistant(central_longitude=167.5, central_latitude=-40.0, false_easting=0.0, false_northing=0.0, globe=None)
            fig = plt.figure(figi, figsize=(5,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
            ax.set_extent([155, 180, -51, -29], crs=ccrs.PlateCarree())
        
        else:
            proj = ccrs.Robinson(central_longitude=0)
            fig = plt.figure(figi, figsize=(10,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
                
        lon = plotArr.coords['lon']
        lon_idx = plotArr.dims.index('lon')
    
        # If instructed to, squash the GISS models
        if doSquash:
            plotArr = giss_squasher(plotArr)
    
        print('>>># of models:'+str(len(plotArr.model.values)))
    
        cf = ax.pcolormesh(lon, plotArr.lat.values, plotArr.mean('model'), 
                           vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cmap)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend='both')
        
        if changePC:
            cb.set_label('% change')
        else:
            try:
                cb.set_label(arr0.attrs['units'])
            except:
                cb.set_label(cBarLab)
    
        # Gridline customisation
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linewidth=2, color='lightgrey', alpha=0.5, linestyle=':')
        gl.xlocator = mticker.FixedLocator([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
        gl.xlabel_style = {'size': 15, 'color': 'gray'}
        gl.xlabel_style = {'color': 'red', 'weight': 'bold'}
           
        ax.coastlines(linewidth=0.5, zorder=2.3)
        
        scenLab = scenLabs[thisScen]
        
        if modCount:
            if restrictMods:
                ax.set_title(ttl+', '+scenLab+' ('+str(len(arr1mods))+' models)')
            else:
                ax.set_title(ttl+', '+scenLab+' ('+str(len(plotArr.model.values))+' models)') 
        else:
            ax.set_title(ttl+', '+scenLab)
        
        if statOn:
            # Calculate pVals and Wilks' alpha threshold
            pValArr, thisAlpha = change_significance_test(arr0, arr1, sAlpha)
            # I get errors if the longitude isn't from -180 to 180, so reassign coords:
            if np.max(pValArr.lon>180):
                pValArr = pValArr.assign_coords(lon=(((pValArr.lon + 180) % 360) - 180))
                pValArr = pValArr.sortby('lon')
            # Add stippling to show statistically significant change
            wrap_data_st, wrap_lon_st = add_cyclic_point(pValArr, coord=lon, axis=lon_idx)
            st = ax.contourf(wrap_lon_st, pValArr.lat.values, wrap_data_st, 
                             [thisAlpha,np.max(pValArr),1.0],hatches=['///',None], #['xxxxx',None], 
                             colors='none', transform=ccrs.PlateCarree(), zorder=2.1)
            
        if agreeOn:
            agreeArr = change_sign_agree(arr0, arr1, tHold)
            # I get errors if the longitude isn't from -180 to 180, so reassign coords:
            if np.max(agreeArr.lon>180):
                agreeArr = agreeArr.assign_coords(lon=(((agreeArr.lon + 180) % 360) - 180))
                agreeArr = agreeArr.sortby('lon')
            wrap_data_st, wrap_lon_st = add_cyclic_point(agreeArr, coord=lon, axis=lon_idx)
            st = ax.contourf(wrap_lon_st, agreeArr.lat.values, wrap_data_st, 
                             [0.0,0.9,1.1],hatches=['///',None], #['xxxxx',None], 
                             colors='none', transform=ccrs.PlateCarree(), zorder=2.1)
            
        # Add a mask over the oceans
        if oceanMask:
            ax.add_feature(cartopy.feature.OCEAN, color='white', zorder=2.2)
            
        if SahelON:
            # SahelReg.plot(ax=ax, add_label=False)
            # fontS = 7
            print('Wanted to plot Sahel box but coded commented out.')
            
        if regiON:
            # Add the regions
            regionmask.defined_regions.ar6.all[1,43].plot(ax=ax, add_label=False)
            fontS = 7
            
        if ITCZon:
            # Add the ITCZ
            print('>>Plotting the ITCZ')
            
            line0 = arr_to_LS(itczArr.loc[dict(period='rise')].mean('model'))
            line1 = arr_to_LS(itczArr.loc[dict(period='fall')].mean('model'))
            
            # line0 = arr_to_LS(itczArr.loc[dict(period='rise',model='MRI-ESM2-0')])
            # line1 = arr_to_LS(itczArr.loc[dict(period='fall',model='MRI-ESM2-0')])
            
            if thisScen == 'ssp126':
                thisCol = 'blue'
            if thisScen == 'ssp534-over':
                thisCol = 'red'
        
            ax.add_geometries(line0, ccrs.PlateCarree(),edgecolor='black', facecolor='none', alpha = 0.75, linewidth=1.5, linestyle='solid')
            # ax.add_geometries(line0, ccrs.PlateCarree(),edgecolor='black', facecolor='none', alpha = 0.8, linewidth=1.5, linestyle='dashed',zorder=2.2)
            # ax.add_geometries(line1, ccrs.PlateCarree(),edgecolor=thisCol, facecolor='none', alpha = 0.8, linewidth=2.5, linestyle='solid',zorder=2.1)

        return fig
    
    def arr_to_LS(da):
        # Create a line string from the data array
        thisList = []
        
        for i in np.arange(len(da)):
            thisPt = Point(da.lon.values[i], da.isel(lon=i))
            thisList.append(thisPt)
            
        lineOut = LineString(thisList)
        
        return lineOut
            
    
    
    # Plot difference in var at the same GWL. (for one model)
    def difference_plotter_gwl_1mod(inArray, binW, lvls, cmp, ttl, figi, thisMod, 
                                    statOn=False, sAlpha=0.1, changePC=False, NZcrop=False):
        
        binHalf = round((binW+0.1)/2)
        
        plotArr = xr.DataArray(data=np.nan, dims=['lat','lon'], 
                                coords=[inArray.lat,inArray.lon])
        
        var_ra = inArray.rolling(year=binW, center=True).mean()
        thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
        thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
        var_P0 = var_ra.loc[dict(year= thisEqYr_r)]
        var_P1 = var_ra.loc[dict(year= thisEqYr_f)] 
        
        plotArr = var_P1 - var_P0
        if changePC:
            print('Calculating change as percentage change.')
            plotArr = (var_P1 - var_P0)/var_P0*100
        else:
            print('Calculating change as absolute change.')
            plotArr = var_P1 - var_P0
        arr0 = inArray.loc[dict(year=slice(thisEqYr_r-binHalf+1, thisEqYr_r+binHalf-1))]
        arr1 = inArray.loc[dict(year=slice(thisEqYr_f-binHalf+1, thisEqYr_f+binHalf-1))]
        
        # plt.rc('font', size=10)
        levels = lvls 
        cmap = cmp 
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(plotArr.lon>180):
            plotArr = plotArr.assign_coords(lon=(((plotArr.lon + 180) % 360) - 180))
            plotArr = plotArr.sortby('lon')
        
        if NZcrop:
            proj = ccrs.AzimuthalEquidistant(central_longitude=167.5, central_latitude=-40.0, false_easting=0.0, false_northing=0.0, globe=None)
            fig = plt.figure(figi, figsize=(5,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
            ax.set_extent([155, 180, -51, -29], crs=ccrs.PlateCarree())
        
        else:
            proj = ccrs.Robinson(central_longitude=0)
            fig = plt.figure(figi, figsize=(10,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
                
        lon = plotArr.coords['lon']
        lon_idx = plotArr.dims.index('lon')
    
        cf = ax.pcolormesh(lon, plotArr.lat.values, plotArr, 
                            vmin=np.min(levels), vmax=np.max(levels),
                            rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                            transform=ccrs.PlateCarree(), cmap = cmap)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend='both')
    
        # Gridline customisation
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linewidth=2, color='lightgrey', alpha=0.5, linestyle=':')
        gl.xlocator = mticker.FixedLocator([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
        gl.xlabel_style = {'size': 15, 'color': 'gray'}
        gl.xlabel_style = {'color': 'red', 'weight': 'bold'}
           
        ax.coastlines(linewidth=0.5)
        
        ax.set_title(ttl+', '+thisMod)
        
        if statOn:
            # Calculate pVals and Wilks' alpha threshold
            pValArr, thisAlpha = change_significance_test(arr0, arr1, sAlpha)
            # I get errors if the longitude isn't from -180 to 180, so reassign coords:
            if np.max(pValArr.lon>180):
                pValArr = pValArr.assign_coords(lon=(((pValArr.lon + 180) % 360) - 180))
                pValArr = pValArr.sortby('lon')
            # Add stippling to show statistically significant change
            wrap_data_st, wrap_lon_st = add_cyclic_point(pValArr, coord=lon, axis=lon_idx)
            st = ax.contourf(wrap_lon_st, pValArr.lat.values, wrap_data_st, 
                              [thisAlpha,np.max(pValArr),1.0],hatches=['///',None], #['xxxxx',None], 
                              colors='none', transform=ccrs.PlateCarree(), zorder=2.1)
        
        return fig
    
    
    # A function to get the regional average for an array (also works when the region is non-square or custom)
    def regional_avg(da, thisReg, thisMask=maskNd):
        try:
            da_reg = da.where(thisMask.loc[dict(region=thisReg)]==1) #, drop=True) #other=np.nan)
        except:
            da_reg = da.where(thisMask==1) # This option used for the SPacific mask
        # Extend to longitude as well so it's possible to mask to just the region
        weights = np.cos(np.deg2rad(da_reg['lat']))
        weightsAll = weights.expand_dims(dim=dict(lon=lon))
        # Get weights just within this region
        try:
            weightsReg = weightsAll.where(thisMask.loc[dict(region=thisReg)],other=0.0)
        except:
            weightsReg = weightsAll.where(thisMask,other=0.0)
        # Get regional-average de-emergence
        da_reg_avg = (da_reg*weightsReg).sum(['lat','lon'])/np.sum(weightsReg)
        # ^^^^Note the different approach here because the weighting array is 2D
        
        # Convert zero values to nan
        da_reg_avg = da_reg_avg.where(da_reg_avg!=0.0, other=np.nan)
        
        # Sort by model
        try:
            da_reg_avg = da_reg_avg.sortby('model')
        except:
            print('No models to sort')
        
        return da_reg_avg
    
    
    # A function to make the combined leader-laggard plots for any variable
    def lead_lag_plot(SNArr, varArr, region, xlab, figi, exceptions=[], hemisphere='', thisMask=maskNd, varRegOn=True, legOn=True):
        
        # Sort by model
        try:
            SNArr = SNArr.sortby('model')
            varArr = varArr.sortby('model')
        except:
            print('No models?')
            
        # Align the model lists
        bothModSets = np.sort(list(set(SNArr.model.values) & set(varArr.model.values)))
        SNArr = SNArr.loc[dict(model=bothModSets)]
        varArr = varArr.loc[dict(model=bothModSets)]
        
        # Get the regional data
        SN_reg_avg = regional_avg(SNArr, region, thisMask)
        
        if varRegOn:
            if hemisphere=='':
                var_reg_avg = regional_avg(varArr, region, thisMask)
            else:
                # Sea ice whole-hemisphere value calculation
                if hemisphere == 'NH':
                    lats = [0,90]
                elif hemisphere == 'SH':
                    lats = [-90,0]
                else:
                    lats = [-90,90]
                var_reg_avg = varArr.loc[dict(lat=slice(lats[0],lats[1]))] 
                weights = np.cos(np.deg2rad(var_reg_avg['lat']))
                var_reg_avg = (var_reg_avg*weights).sum('lat').mean('lon')/np.sum(weights)
                var_reg_avg = var_reg_avg.where(var_reg_avg!=0.0, other=np.nan)
                
                if hemisphere == 'SPAC':
                    var_reg_avg = regional_avg(varArr, 'SPAC', SPacMask)   
                if hemisphere == 'NATL':
                    var_reg_avg = regional_avg(varArr, 'NATL', NAtlMask)   
        else:
            print('Not taking regional average (e.g. for AMOC)')
            var_reg_avg = varArr
        
        figLL = plt.figure(figsize=(5,5))
        ax = plt.subplot(111)
        modListTrim = []
        legLabs=[]
        for i in np.arange(len(SN_reg_avg.model)):
            thisMod=SN_reg_avg.model.values[i]
            # Isolate values for this model
            varVals = var_reg_avg.loc[dict(model=thisMod)]
            SN_reg_vals = SN_reg_avg.loc[dict(model=thisMod)]
            # get the rolling averages of the timeseries
            varVals_ra = varVals.rolling(year=binWidth, center=True).mean()
            SNVals_ra = SN_reg_vals.rolling(year=binWidth, center=True).mean()
            varValsU_ra = varVals_ra.loc[dict(year=slice(0,140))]
            SNValsU_ra = SNVals_ra.loc[dict(year=slice(0,140))]
            varValsD_ra = varVals_ra.loc[dict(year=slice(141,340))]
            SNValsD_ra = SNVals_ra.loc[dict(year=slice(141,340))]
            
            ax.plot(varValsU_ra, SNValsU_ra, linestyle='solid', color=mpl.cm.Paired(i), alpha=0.6)
            legLabs.append(thisMod)
            ax.plot(varValsD_ra, SNValsD_ra, linestyle='dashed', color=mpl.cm.Paired(i), alpha=0.6)
            legLabs.append('_')
            
            if thisMod in exceptions:
                print('Excluding '+thisMod)
            else:
                modListTrim.append(thisMod)
    
        var_MMM = var_reg_avg.loc[dict(model=modListTrim)].mean('model').rolling(year=binWidth, center=True).mean()
        SN_reg_MMM = SN_reg_avg.loc[dict(model=modListTrim)].mean('model').rolling(year=binWidth, center=True).mean()
    
        ax.plot(var_MMM.loc[dict(year=slice(0,140))], SN_reg_MMM.loc[dict(year=slice(0,140))], 
                linestyle='solid', color='black', linewidth=2)
        legLabs.append('Multi-model mean')
        ax.plot(var_MMM.loc[dict(year=slice(141,340))], SN_reg_MMM.loc[dict(year=slice(141,340))], 
                linestyle='dashed', color='black', linewidth=2)   
        legLabs.append('_')
        ax.plot(var_MMM[int(binWidth/2)], SN_reg_MMM[int(binWidth/2)], marker='>', color='black')
        legLabs.append('_')
        ax.plot(var_MMM[340-1*round((binWidth+0.1)/2)], SN_reg_MMM[340-1*round((binWidth+0.1)/2)], marker='s', color='black') 
        legLabs.append('_')
        
        if legOn:    
            ax.legend(legLabs)
        ax.set_ylabel('Regional-average S/N')
        ax.set_xlabel(xlab)
        plt.title(region)
        
        return figLL
    
    
    
    # A function to make the combined leader-laggard plots for any variable
    def lead_lag_plot_SSP(SNArr, varArr, region, xlab, figi, exceptions=[], hemisphere='', thisMask=maskNd, varRegOn=True, legOn=True):
        
        # Sort by model
        try:
            SNArr = SNArr.sortby('model')
            varArr = varArr.sortby('model')
        except:
            print('No models?')
            
        # Align the model lists
        bothModSets = np.sort(list(set(SNArr.model.values) & set(varArr.model.values)))
        SNArr = SNArr.loc[dict(model=bothModSets)]
        varArr = varArr.loc[dict(model=bothModSets)]
        
        # Get the regional data
        SN_reg_avg = regional_avg(SNArr, region, thisMask)
        
        if varRegOn:
            if hemisphere=='':
                var_reg_avg = regional_avg(varArr, region, thisMask)
            else:
                # Sea ice whole-hemisphere value calculation
                if hemisphere == 'NH':
                    lats = [0,90]
                elif hemisphere == 'SH':
                    lats = [-90,0]
                else:
                    lats = [-90,90]
                var_reg_avg = varArr.loc[dict(lat=slice(lats[0],lats[1]))] 
                weights = np.cos(np.deg2rad(var_reg_avg['lat']))
                var_reg_avg = (var_reg_avg*weights).sum('lat').mean('lon')/np.sum(weights)
                var_reg_avg = var_reg_avg.where(var_reg_avg!=0.0, other=np.nan)
                
                if hemisphere == 'SPAC':
                    var_reg_avg = regional_avg(varArr, 'SPAC', SPacMask)   
                if hemisphere == 'NATL':
                    var_reg_avg = regional_avg(varArr, 'NATL', NAtlMask)   
        else:
            print('Not taking regional average (e.g. for AMOC)')
            var_reg_avg = varArr
        
        figLL = plt.figure(figsize=(5,5))
        ax = plt.subplot(111)
        modListTrim = []
        legLabs=[]
        for i in np.arange(len(SN_reg_avg.model)):
            thisMod=SN_reg_avg.model.values[i]
            # Isolate values for this model
            varVals = var_reg_avg.loc[dict(model=thisMod)]
            SN_reg_vals = SN_reg_avg.loc[dict(model=thisMod)]
            # get the rolling averages of the timeseries
            varVals_ra = varVals.rolling(year=binWidth, center=True).mean()
            SNVals_ra = SN_reg_vals.rolling(year=binWidth, center=True).mean()
            
            ax.plot(varVals_ra, SNVals_ra, linestyle='solid', color=mpl.cm.Paired(i), alpha=0.6)
            legLabs.append(thisMod)
            
            if thisMod in exceptions:
                print('Excluding '+thisMod)
            else:
                modListTrim.append(thisMod)
    
        var_MMM = var_reg_avg.loc[dict(model=modListTrim)].mean('model').rolling(year=binWidth, center=True).mean()
        SN_reg_MMM = SN_reg_avg.loc[dict(model=modListTrim)].mean('model').rolling(year=binWidth, center=True).mean()
    
        ax.plot(var_MMM, SN_reg_MMM, linestyle='solid', color='black', linewidth=2)
        legLabs.append('Multi-model mean')
        ax.plot(var_MMM[int(binWidth/2)], SN_reg_MMM[int(binWidth/2)], marker='>', color='black')
        legLabs.append('_')
        ax.plot(var_MMM[-1*round((binWidth+0.1)/2)], SN_reg_MMM[-1*round((binWidth+0.1)/2)], marker='s', color='black') 
        legLabs.append('_')
        
        if legOn:    
            ax.legend(legLabs)
        ax.set_ylabel('Regional-average S/N')
        ax.set_xlabel(xlab)
        plt.title(region)
        
        return figLL
    
    
    
    # A function to make the combined leader-laggard plots for any variable (for one model)
    def lead_lag_plot_1mod(SNArr, varArr, region, xlab, figi, exceptions=[], hemisphere='', thisMask=maskNd, varRegOn=True, thisMod=''):
        
        # Get the regional data
        SN_reg_avg = regional_avg(SNArr, region, thisMask)
        
        if varRegOn:
            if hemisphere=='':
                var_reg_avg = regional_avg(varArr, region, thisMask)
            else:
                # Sea ice whole-hemisphere value calculation
                if hemisphere == 'NH':
                    lats = [0,90]
                elif hemisphere == 'SH':
                    lats = [-90,0]
                else:
                    lats = [-90,90]
                var_reg_avg = varArr.loc[dict(lat=slice(lats[0],lats[1]))] 
                weights = np.cos(np.deg2rad(var_reg_avg['lat']))
                var_reg_avg = (var_reg_avg*weights).sum('lat').mean('lon')/np.sum(weights)
                var_reg_avg = var_reg_avg.where(var_reg_avg!=0.0, other=np.nan)
                
                if hemisphere == 'SPAC':
                    var_reg_avg = regional_avg(varArr, 'SPAC', SPacMask)   
        else:
            print('Not taking regional average (e.g. for AMOC)')
            var_reg_avg = varArr
        
        figLL = plt.figure(figsize=(5,5))
        ax = plt.subplot(111)
    
        # Isolate values for this model
        i=1
        varVals = var_reg_avg
        SN_reg_vals = SN_reg_avg
        # get the rolling averages of the timeseries
        varVals_ra = varVals.rolling(year=binWidth, center=True).mean()
        SNVals_ra = SN_reg_vals.rolling(year=binWidth, center=True).mean()
        varValsU_ra = varVals_ra.loc[dict(year=slice(0,140))]
        SNValsU_ra = SNVals_ra.loc[dict(year=slice(0,140))]
        varValsD_ra = varVals_ra.loc[dict(year=slice(141,340))]
        SNValsD_ra = SNVals_ra.loc[dict(year=slice(141,340))]
        
        ax.plot(varValsU_ra, SNValsU_ra, linestyle='solid', color=mpl.cm.Paired(i), alpha=0.6)
        legLabs.append(thisMod)
        ax.plot(varValsD_ra, SNValsD_ra, linestyle='dashed', color=mpl.cm.Paired(i), alpha=0.6)
            
        ax.set_ylabel('Regional-average S/N')
        ax.set_xlabel(xlab)
        plt.title(region+', '+thisMod)
        
        return figLL
    
    
    def lead_lag_plot_basic(xArr, yArr, xlab, ylab, netzeroYr, ttl, figi):
        
        # Sort by model
        try:
            xArr = xArr.sortby('model')
            yArr = yArr.sortby('model')
        except:
            print('No models?')
        
        figLL = plt.figure(figsize=(8,8))
        ax = plt.subplot(111)
        modListTrim = []
        legLabs=[]
        for i in np.arange(len(xArr.model)):
            thisMod=xArr.model.values[i]
            # Isolate values for this model
            yVals = yArr.loc[dict(model=thisMod)]
            xVals = xArr.loc[dict(model=thisMod)]
            # get the rolling averages of the timeseries
            yVals_ra = yVals.rolling(year=binWidth, center=True).mean()
            xVals_ra = xVals.rolling(year=binWidth, center=True).mean()
            yValsU_ra = yVals_ra.loc[dict(year=slice(2015,netzeroYr))]
            xValsU_ra = xVals_ra.loc[dict(year=slice(2015,netzeroYr))]
            yValsD_ra = yVals_ra.loc[dict(year=slice(netzeroYr+1,2300))]
            xValsD_ra = xVals_ra.loc[dict(year=slice(netzeroYr+1,2300))]
            
            ax.plot(xValsU_ra, yValsU_ra, linestyle='solid', color=mpl.cm.Dark2(i), alpha=0.6)
            legLabs.append(thisMod)
            ax.plot(xValsD_ra, yValsD_ra, linestyle='dashed', color=mpl.cm.Dark2(i), alpha=0.6)
            legLabs.append('_')
            modListTrim.append(thisMod)
    
        y_MMM = yArr.loc[dict(model=modListTrim)].mean('model').rolling(year=binWidth, center=True).mean()
        x_MMM = xArr.loc[dict(model=modListTrim)].mean('model').rolling(year=binWidth, center=True).mean()
    
        ax.plot(x_MMM.loc[dict(year=slice(2015,netzeroYr))], y_MMM.loc[dict(year=slice(2015,netzeroYr))], 
                linestyle='solid', color='black', linewidth=2)
        legLabs.append('Multi-model mean')
        ax.plot(x_MMM.loc[dict(year=slice(netzeroYr+1,2300))], y_MMM.loc[dict(year=slice(netzeroYr+1,2300))], 
                linestyle='dashed', color='black', linewidth=2)   
        legLabs.append('_')
        ax.plot(x_MMM[int(binWidth/2)], y_MMM[int(binWidth/2)], marker='>', color='black')
        legLabs.append('_')
        ax.plot(x_MMM[-1*round((binWidth+0.1)/2)], y_MMM[-1*round((binWidth+0.1)/2)], marker='s', color='black') 
        legLabs.append('_')
           
        ax.legend(legLabs)
        ax.set_ylabel(ylab)
        ax.set_xlabel(xlab)
        plt.title(ttl)
        
        # Set axis label format
        if np.max(yArr) > 1e8:
            ax.ticklabel_format(axis='x', scilimits=(9,9))
            
        return figLL
    
    
    # A function to make the model de-emergence scatterplot for any variable
    def model_scatter(demArr, varArr, thisReg, binW, xlab, figi, exceptions=[], hemisphere='', thisMask=maskNd, varRegOn=True):
    
        # Get the regional data
        dem_reg_avg = regional_avg(demArr, thisReg, thisMask)
        
        if varRegOn:
            if hemisphere=='':
                var_reg_avg = regional_avg(varArr, thisReg, thisMask)
            else:
                # Sea ice whole-hemisphere value calculation
                if hemisphere == 'NH':
                    lats = [0,90]
                elif hemisphere == 'SH':
                    lats = [-90,0]
                else:
                    lats = [-90,90]
                var_reg_avg = varArr.loc[dict(lat=slice(lats[0],lats[1]))] 
                weights = np.cos(np.deg2rad(var_reg_avg['lat']))
                var_reg_avg = (var_reg_avg*weights).sum('lat').mean('lon')/np.sum(weights)
                var_reg_avg = var_reg_avg.where(var_reg_avg!=0.0, other=np.nan)
                
                if hemisphere == 'SPAC':
                    var_reg_avg = regional_avg(varArr, 'SPAC', SPacMask)   
        else:
            print('Not taking regional average (e.g. for AMOC)')
            var_reg_avg = varArr    
        
        # exclude the exception models
        modListTrim = list(var_reg_avg.model.values)
        for thisEx in exceptions:
            if thisEx in varArr.model.values:
                modListTrim.remove(thisEx)
        demArr_plot = dem_reg_avg.loc[dict(model=modListTrim)]
        varArr_plot = var_reg_avg.loc[dict(model=modListTrim)]
        
        # Calculate change in var for each model
        varChangeArr_plot = xr.DataArray(data=np.nan, dims=['model'], coords=[varArr_plot.model])
        for thisMod in varArr_plot.model.values:
            var_ra = varArr_plot.loc[dict(model=thisMod)].rolling(year=binW, center=True).mean()
            thisEqYr = int(eqYearsAll.loc[dict(scenario=thisScen,model=thisMod)])
            # var_P0 = var_ra.loc[dict(year=thisEqYr)]
            # var_P1 = var_ra.isel(year=-1*round((binW+0.1)/2))
            thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
            var_P0 = var_ra.loc[dict(year=thisEqYr_r)]
            var_P1 = var_ra.loc[dict(year=thisEqYr_f)] #.isel(year=-1*round((binW+0.1)/2))
            
            varChangeArr_plot.loc[dict(model=thisMod)] = var_P1 - var_P0
        
        # For the carbon sink, I'm interested in the cumulative amount, not the change in rate
        if 'drawdown' in xlab:
            print('Taking cumulative sum')
            varChangeArr_plot = varArr_plot.cumsum('year').loc[dict(year=Yend)]
        
        figMS = plt.figure(figsize=(5,5))
        ax = plt.subplot(111)
        ax.scatter(varChangeArr_plot, demArr_plot, color='mediumorchid')
        ax.set_ylabel('Emergence proportion')
        if varRegOn:
            ax.set_xlabel('Regional change in '+xlab)
        else:
            ax.set_xlabel('Change in '+xlab)
        plt.title(thisReg)
        for thisMod in demArr_plot.model.values:
            ax.text(varChangeArr_plot.loc[dict(model=thisMod)], demArr_plot.loc[dict(model=thisMod)], thisMod, rotation=0)
        # Line of best fit
        r2 = np.corrcoef(varChangeArr_plot, demArr_plot)[1][0]
        arrCoeffs = np.polyfit(x=varChangeArr_plot, y=demArr_plot, deg=1)
        polyCoeffs = np.poly1d(arrCoeffs)
        linFit = polyCoeffs(np.sort(varChangeArr_plot))
        ax.plot(np.sort(varChangeArr_plot), linFit, linestyle='--', color='purple')
        ax.text(np.sort(varChangeArr_plot)[-1],
                linFit[-1],' R$^2$: '+'{:.2f}'.format(r2), color='purple')
        return figMS
    
    # A function to make the model SN change scatterplot for any variable
    def model_scatter_delSN(SNArr, varArr, thisReg, binW, xlab, figi, exceptions=[], hemisphere='', thisMask=maskNd, varRegOn=True):
    
        # Align the model lists
        bothModSets = np.sort(list(set(SNArr.model.values) & set(varArr.model.values)))
        SNArr = SNArr.loc[dict(model=bothModSets)]
        varArr = varArr.loc[dict(model=bothModSets)]    
    
        # Get the regional data
        SN_reg_avg = regional_avg(SNArr, thisReg, thisMask)
        
        if varRegOn:
            if hemisphere=='':
                var_reg_avg = regional_avg(varArr, thisReg, thisMask)
            else:
                # Sea ice whole-hemisphere value calculation
                if hemisphere == 'NH':
                    lats = [0,90]
                elif hemisphere == 'SH':
                    lats = [-90,0]
                else:
                    lats = [-90,90]
                var_reg_avg = varArr.loc[dict(lat=slice(lats[0],lats[1]))] 
                weights = np.cos(np.deg2rad(var_reg_avg['lat']))
                var_reg_avg = (var_reg_avg*weights).sum('lat').mean('lon')/np.sum(weights)
                var_reg_avg = var_reg_avg.where(var_reg_avg!=0.0, other=np.nan)
                
                if hemisphere == 'SPAC':
                    var_reg_avg = regional_avg(varArr, 'SPAC', SPacMask)   
        else:
            print('Not taking regional average (e.g. for AMOC)')
            var_reg_avg = varArr    
        
        # exclude the exception models
        if thisReg == 'EURA': # Exclude CESM2 because it's off the charts and skews the linear fit
            exceptions.append('CESM2')
            exceptions = np.unique(exceptions)
        modListTrim = list(var_reg_avg.model.values)
        for thisEx in exceptions:
            if thisEx in varArr.model.values:
                modListTrim.remove(thisEx)
        SNArr_trim = SN_reg_avg.loc[dict(model=modListTrim)]
        varArr_trim = var_reg_avg.loc[dict(model=modListTrim)]
        
        # Calculate change in var and SN for each model
        SNChangeArr_plot = xr.DataArray(data=np.nan, dims=['model'], coords=[SNArr_trim.model])
        varChangeArr_plot = xr.DataArray(data=np.nan, dims=['model'], coords=[varArr_trim.model])
        for thisMod in varArr_trim.model.values:
            SN_ra = SNArr_trim.loc[dict(model=thisMod)].rolling(year=binW, center=True).mean()
            var_ra = varArr_trim.loc[dict(model=thisMod)].rolling(year=binW, center=True).mean()
    
            thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
            
            SN_P0 = SN_ra.loc[dict(year=thisEqYr_r)]
            SN_P1 = SN_ra.loc[dict(year=thisEqYr_f)] 
            
            var_P0 = var_ra.loc[dict(year=thisEqYr_r)]
            var_P1 = var_ra.loc[dict(year=thisEqYr_f)] 
            
            SNChangeArr_plot.loc[dict(model=thisMod)] = SN_P1 - SN_P0
            varChangeArr_plot.loc[dict(model=thisMod)] = var_P1 - var_P0
        
        # For the carbon sink, I'm interested in the cumulative amount, not the change in rate
        if 'drawdown' in xlab:
            print('Taking cumulative sum')
            varChangeArr_plot = varArr_trim.cumsum('year').loc[dict(year=Yend)]
        
        figMS = plt.figure(figsize=(5,5))
        ax = plt.subplot(111)
        ax.scatter(varChangeArr_plot, SNChangeArr_plot, color='mediumorchid')
        ax.set_ylabel('Change in regional-avg S/N')
        
        if varRegOn:
            ax.set_xlabel('Change in regional-avg '+xlab)
        else:
            ax.set_xlabel('Change in '+xlab)
        plt.title(thisReg)
        for thisMod in SNChangeArr_plot.model.values:
            ax.text(varChangeArr_plot.loc[dict(model=thisMod)], SNChangeArr_plot.loc[dict(model=thisMod)], thisMod, rotation=0)
        # Line of best fit
        r2 = np.corrcoef(varChangeArr_plot, SNChangeArr_plot)[1][0]
        arrCoeffs = np.polyfit(x=varChangeArr_plot, y=SNChangeArr_plot, deg=1)
        polyCoeffs = np.poly1d(arrCoeffs)
        linFit = polyCoeffs(np.sort(varChangeArr_plot))
        ax.plot(np.sort(varChangeArr_plot), linFit, linestyle='--', color='purple')
        ax.text(np.sort(varChangeArr_plot)[-1],
                linFit[-1],' R$^2$: '+'{:.2f}'.format(r2), color='purple')
        return figMS
    
    # General global plotter
    def single_plotter(thisArray,ttl,lvls,lbl,figi,cmap = mpl.cm.YlOrRd, extendOpt='max', regiON=False, NZcrop=False):
        # plt.rc('font', size=10)
    
        cbar_label = lbl #'local-global temperature change ratio'
        levels = lvls #[0.0,1.6,2.2,2.8,3.6,4.4,5.4,6.7,9.0,30.5]
        norm = mpl.colors.BoundaryNorm(levels, cmap.N)
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray.lon>180):
            thisArray = thisArray.assign_coords(lon=(((thisArray.lon + 180) % 360) - 180))
            thisArray = thisArray.sortby('lon')
        
        if NZcrop:
            proj = ccrs.AzimuthalEquidistant(central_longitude=167.5, central_latitude=-40.0, false_easting=0.0, false_northing=0.0, globe=None)
            fig = plt.figure(figi, figsize=(5,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
            ax.set_extent([155, 180, -51, -29], crs=ccrs.PlateCarree())
        
        else:
            proj = ccrs.Robinson(central_longitude=0)
            fig = plt.figure(figi, figsize=(10,7))
            ax = fig.add_subplot(111, projection=proj, aspect='auto')
        
        title = ttl
                
        lon = thisArray.coords['lon']
        print("Original shape: ", thisArray.shape)
        
        lon_idx = thisArray.dims.index('lon')
        # print(lon)
        cf = ax.pcolormesh(lon, thisArray.lat.values, thisArray, 
                           #vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cmap, norm = norm)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend=extendOpt)
        cb.set_label(cbar_label)
           
        ax.coastlines(linewidth=0.5)
        ax.set_title(title)
        
        if regiON:
            # Add the regions
            regionmask.defined_regions.ar6.land.plot(ax=ax, add_label=False)
        
        return fig
    
    # General global plotter for divergent data
    def single_plotter2(thisArray,ttl,lvls,midpt,lbl,figi,cmap=mpl.cm.PuOr, extendOpt='both', agreeOn=False, tHold=0.75):
        # plt.rc('font', size=10)
        
        if agreeOn:
            agreeArr = sign_agree(thisArray, tHold)
        
        try:
            thisArray = thisArray.mean('model')
        except:
            print('No model dimension')
        
        import cartopy.crs as ccrs
        import matplotlib as mpl
        
        cbar_label = lbl #'local-global temperature change ratio'
        levels = lvls #[0.0,1.6,2.2,2.8,3.6,4.4,5.4,6.7,9.0,30.5]
            
        class MidpointNormalizeFair(mpl.colors.Normalize):
            #""" From: https://matplotlib.org/users/colormapnorms.html"""
            def __init__(self, vmin=min(lvls), vmax=max(lvls), midpoint=None, clip=False):
                self.midpoint = midpoint
                mpl.colors.Normalize.__init__(self, vmin, vmax, clip)
                # mpl.colors.BoundaryNorm.__init__(self, levels, cmap.N)
        
            def __call__(self, value, clip=None):
                # I'm ignoring masked values and all kinds of edge cases to make a
                # simple example...
        
                result, is_scalar = self.process_value(value)
                self.autoscale_None(result)
        
                vlargest = max( abs( self.vmax - self.midpoint ), abs( self.vmin - self.midpoint ) )
                x, y = [ self.midpoint - vlargest, self.midpoint, self.midpoint + vlargest], [0, 0.5, 1]
                return np.ma.masked_array(np.interp(value, x, y))
            
        norm = MidpointNormalizeFair(midpoint = midpt) #mpl.colors.BoundaryNorm(levels, cmap.N)
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray.lon>180):
            thisArray = thisArray.assign_coords(lon=(((thisArray.lon + 180) % 360) - 180))
            thisArray = thisArray.sortby('lon')
        
        proj = ccrs.Robinson(central_longitude=0)
        fig = plt.figure(figi, figsize=(10,7))
        ax = fig.add_subplot(111, projection=proj, aspect='auto')
        
        title = ttl
                
        lon = thisArray.coords['lon']
        print("Original shape: ", thisArray.shape)
        
        lon_idx = thisArray.dims.index('lon')
        # print(lon)
        cf = ax.pcolormesh(lon, thisArray.lat.values, thisArray, 
                           #vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cmap, norm = norm)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend=extendOpt)
        cb.set_label(cbar_label)
           
        ax.coastlines(linewidth=0.5)
        ax.set_title(title)
        
        if agreeOn:
            # I get errors if the longitude isn't from -180 to 180, so reassign coords:
            if np.max(agreeArr.lon>180):
                agreeArr = agreeArr.assign_coords(lon=(((agreeArr.lon + 180) % 360) - 180))
                agreeArr = agreeArr.sortby('lon')
            wrap_data_st, wrap_lon_st = add_cyclic_point(agreeArr, coord=lon, axis=lon_idx)
            st = ax.contourf(wrap_lon_st, agreeArr.lat.values, wrap_data_st, 
                             [0.0,0.9,1.1],hatches=['///',None], #['xxxxx',None], 
                             colors='none', transform=ccrs.PlateCarree(), zorder=2.1)
        
        return fig
    
    
    # General global plotter for divergent data with discrete colourbar
    def single_plotter3(thisArray,ttl,lvls,midpt,minVal,lbl,figi,cmap=mpl.cm.PuOr, extendOpt='both', agreeOn=False, tHold=0.75):
        # plt.rc('font', size=10)
        
        if agreeOn:
            agreeArr = sign_agree(thisArray, tHold)
        
        try:
            thisArray = thisArray.mean('model')
        except:
            print('No model dimension')
        
        import cartopy.crs as ccrs
        import matplotlib as mpl
        
        cbar_label = lbl #'local-global temperature change ratio'
        levels = lvls #[0.0,1.6,2.2,2.8,3.6,4.4,5.4,6.7,9.0,30.5]
            
        class MidpointNormalizeFairDiscrete(mpl.colors.BoundaryNorm):
            #""" From: https://matplotlib.org/users/colormapnorms.html"""
            def __init__(self, vmin=min(lvls), vmax=max(lvls), midpoint=None, clip=False):
                self.midpoint = midpoint
                # mpl.colors.Normalize.__init__(self, vmin, vmax, clip)
                mpl.colors.BoundaryNorm.__init__(self, levels, cmap.N)
        
            def __call__(self, value, clip=None):
                # I'm ignoring masked values and all kinds of edge cases to make a
                # simple example...
        
                result, is_scalar = self.process_value(value)
                self.autoscale_None(result)
        
                vlargest = max( abs( self.vmax - self.midpoint ), abs( self.vmin - self.midpoint ) )
                x, y = [ self.midpoint - vlargest, self.midpoint, self.midpoint + vlargest], [0, 0.5, 1]
                return np.ma.masked_array(np.interp(value, x, y))
            
        # norm = MidpointNormalizeFair(midpoint = midpt) #mpl.colors.BoundaryNorm(levels, cmap.N)
        # norm = MidpointNormalizeFairDiscrete(midpoint = midpt) #mpl.colors.BoundaryNorm(levels, cmap.N)
        
        # if abs(levels.min()-midpt) == abs(levels.max()-midpt):
            
        # Custom discrete colourbar with the midpoint off-centre
        cmaplist = [cmap(i) for i in range(cmap.N)]
        amplitude = abs(levels.max()-midpt)
        cmaplistNew = []
        for i in np.arange(0,len(levels),1):
            i = int(i)
            if levels[i] >= minVal:
                int_i = int(round(i/len(levels) * (len(cmaplist)-1)))
                print(int_i)
                cmaplistNew.append(cmaplist[int_i])
        print(cmaplistNew)
        
        levelsTrim = []
        for i in levels:
            if i >= minVal:
                levelsTrim.append(i)
        
        cMap = mpl.colors.LinearSegmentedColormap.from_list('Custom cmap', cmaplistNew, cmap.N)
        Norm = mpl.colors.BoundaryNorm(levelsTrim, cMap.N)
        
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray.lon>180):
            thisArray = thisArray.assign_coords(lon=(((thisArray.lon + 180) % 360) - 180))
            thisArray = thisArray.sortby('lon')
        
        proj = ccrs.Robinson(central_longitude=0)
        fig = plt.figure(figi, figsize=(10,7))
        ax = fig.add_subplot(111, projection=proj, aspect='auto')
        
        title = ttl
                
        lon = thisArray.coords['lon']
        print("Original shape: ", thisArray.shape)
        
        lon_idx = thisArray.dims.index('lon')
        # print(lon)
        cf = ax.pcolormesh(lon, thisArray.lat.values, thisArray, 
                           #vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cMap, norm = Norm)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend=extendOpt)
        cb.set_label(cbar_label)
           
        ax.coastlines(linewidth=0.5)
        ax.set_title(title)
        
        if agreeOn:
            # I get errors if the longitude isn't from -180 to 180, so reassign coords:
            if np.max(agreeArr.lon>180):
                agreeArr = agreeArr.assign_coords(lon=(((agreeArr.lon + 180) % 360) - 180))
                agreeArr = agreeArr.sortby('lon')
            wrap_data_st, wrap_lon_st = add_cyclic_point(agreeArr, coord=lon, axis=lon_idx)
            st = ax.contourf(wrap_lon_st, agreeArr.lat.values, wrap_data_st, 
                             [0.0,0.9,1.1],hatches=['///',None], #['xxxxx',None], 
                             colors='none', transform=ccrs.PlateCarree(), zorder=2.1)
        
        return fig
    
    
    # Temperature gradient and local-global ratio calculation
    def grad_rat_calc(Tdata, Tdata_gm, period1, period2, scen):
        # Rising period, falling period
    
        # Calculate the gradients on the rise and fall for each gridpoint 
        dividers = [period1[0],period1[1],period2[0],period2[1]]
        gradRise = Tdata.loc[dict(year=slice(dividers[0],dividers[1]))].polyfit('year',1)
        gradRise = gradRise.loc[dict(degree=1)]['polyfit_coefficients']
        gradRise = gradRise.drop_vars('degree')
        gradFall = Tdata.loc[dict(year=slice(dividers[2],dividers[3]))].polyfit('year',1)
        gradFall = gradFall.loc[dict(degree=1)]['polyfit_coefficients']
        gradFall = gradFall.drop_vars('degree')
        
        # Perform a linear fit on the global mean temps
        gradRise_gm_raw = Tdata_gm.loc[dict(year=slice(dividers[0],dividers[1]))].polyfit('year',1)
        gradRise_gm = gradRise_gm_raw.loc[dict(degree=1)]['polyfit_coefficients']
        gradRise_gm = gradRise_gm.drop_vars('degree')
    
        gradFall_gm_raw = Tdata_gm.loc[dict(year=slice(dividers[2],dividers[3]))].polyfit('year',1)
        gradFall_gm = gradFall_gm_raw.loc[dict(degree=1)]['polyfit_coefficients']
        gradFall_gm = gradFall_gm.drop_vars('degree')
    
        # Calculate the ratios of the coefficients
        ratRise = gradRise/gradRise_gm
        ratFall = gradFall/gradFall_gm
    
        # Now do a multi-model average
        ratRiseMM = ratRise.mean('model')
        ratFallMM = ratFall.mean('model')
        
        return ratRiseMM, ratFallMM, gradRise, gradFall, gradRise_gm, gradFall_gm
    
    # A function to get the linear fits to the rising and falling periods (MMM, 1D data)
    def grad_rat_calc_1D(inArray, period1, period2):
        # Calculate the gradients on the rise and fall
        dividers = [period1[0],period1[1],period2[0],period2[1]]
        gradRise_raw = inArray.loc[dict(year=slice(dividers[0],dividers[1]))].polyfit('year',1)
        gradRise = gradRise_raw.loc[dict(degree=1)]['polyfit_coefficients']
        gradRise = gradRise.drop_vars('degree')
        gradFall_raw = inArray.loc[dict(year=slice(dividers[2],dividers[3]))].polyfit('year',1)
        gradFall = gradFall_raw.loc[dict(degree=1)]['polyfit_coefficients']
        gradFall = gradFall.drop_vars('degree')
    
        yrsRise = np.arange(dividers[0],dividers[1]+1)
        yrsFall = np.arange(dividers[2],dividers[3]+1)
        
        # Y intercept for the linear fit to the global mean temps (rising and falling)
        c1gm = gradRise_raw.loc[dict(degree=0)]['polyfit_coefficients']
        c1gm = float(c1gm.values)
        
        c2gm = gradFall_raw.loc[dict(degree=0)]['polyfit_coefficients']
        c2gm = float(c2gm.values)
        
        riseLin = yrsRise*float(gradRise)+c1gm
        fallLin = yrsFall*float(gradFall)+c2gm
        
        return riseLin, fallLin, gradRise, gradFall
    
    
    # A function to make the AMOC timeseries plot
    def amoc_timeseries(amocArr, axisBnds=[1985,2300,0,2.8e10], prefix='', yTicks=[-15e9,-10e9,-5e9,0,5e9,10e9]):
        fig = plt.figure(figsize=(10,5))
        ax = plt.subplot(111)
        legLabs = []
        i=0
        for thisMod in natsorted(amocArr.model.values): #i in np.arange(len(amocArr.model)):
            # thisMod = natsorted(amocArr.model.values)[i]
            legLabs.append('_')
            legLabs.append(thisMod)
            
            amocArrMod = amocArr.loc[dict(model=thisMod)]
            amocArrMod_ra = amocArrMod.rolling(year=binWidth, min_periods=binWidth, center=True).mean()
            
            ax.plot(amocArr.year, amocArrMod, color=mpl.cm.Paired(i), alpha=0.2)
            ax.plot(amocArr.year, amocArrMod_ra, color=mpl.cm.Paired(i), alpha=1.0)
            # thisEqYr = eqYrArr.loc[dict(scenario=thisScen,model=thisMod)]
            thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
            
            # print(thisEqYr_r)
            # print(thisEqYr_f)
            
            # # Allow it to work if just a single end year is given
            # try:
            #     thisYend = YendArr.loc[dict(scenario=thisScen,model=thisMod)]
            # except:
            #     thisYend = YendArr
            # thisEqYr = 2005
            # thisYend = 2289
            # thisEqYr_r = 2005
            # thisEqYr_f = 2289
            # ax.scatter([thisEqYr,thisYend],
            #             [amocArrMod_ra.loc[dict(year=thisEqYr)],amocArrMod_ra.loc[dict(year=thisYend)]],
            #             marker='o', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(thisEqYr_r,amocArrMod_ra.loc[dict(year=thisEqYr_r)],
                        marker='>', color=mpl.cm.Paired(i), alpha=1.0, zorder=2.1)
            ax.scatter(1990,amocArrMod_ra.loc[dict(year=thisEqYr_r)],
                        marker='>', color=mpl.cm.Paired(i), alpha=1.0, zorder=2.1)
            ax.scatter(thisEqYr_f,amocArrMod_ra.loc[dict(year=thisEqYr_f)],
                        marker='s', color=mpl.cm.Paired(i), alpha=1.0, zorder=2.1)
            ax.scatter(1990,amocArrMod_ra.loc[dict(year=thisEqYr_f)],
                        marker='s', color=mpl.cm.Paired(i), alpha=1.0, zorder=2.1)
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            
            i+=1
            if thisMod == 'CanESM5' or thisMod == 'GISS-E2-1-G' or thisMod == 'IPSL-CM6A-LR' or thisMod == 'MRI-ESM2-0':
                i+=1
            
        ax.plot(amocArr.year, amocArr.mean('model'), color='black', alpha=0.2)
        ax.plot(amocArr.year, amocArr.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color='black', linewidth=2)
        eqYrMMM = eqYearsMMM.loc[dict(period='rise',scenario=thisScen)]
        # ax.scatter([eqYrMMM,thisYend],
        #            [amocArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
        #             amocArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisYend)]],
        #            marker='o', color='black')
        # eqYrMMM = 2005
        thisEqYr_f = eqYearsMMM.loc[dict(period='fall',scenario=thisScen)]
        ax.scatter(eqYrMMM,amocArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                    marker='>', color='black', zorder=2.1)
        ax.scatter(1990,amocArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                    marker='>', color='black', zorder=2.1)
        ax.scatter(thisEqYr_f,amocArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                    marker='s', color='black', zorder=2.1)
        ax.scatter(1990,amocArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                    marker='s', color='black', zorder=2.1)
        legLabs.append('_')
        legLabs.append('Multi-model mean')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        ax.set_ylabel(prefix+'AMOC strength, kg s$^{-1}$')
        ax.legend(legLabs, loc='upper right', ncol=3)
        # ax.set_xlabel('Years since experiment start')
        ttl = scenLabs[thisScen]
        ax.set_title(ttl)
        ax.axis(axisBnds)
        
        ax.set_yticks(yTicks)
        if np.max(yTicks) > 1000:
            ax.ticklabel_format(axis='y', scilimits=(9,9))
        
        return fig
    
    # A function to make the AMOC timeseries plot
    def amoc_timeseries_comp(amocArr0, amocArr1, labs, cols, axisBnds=[1985,2300,0,2.8e10], prefix='', yTicks=[-15e9,-10e9,-5e9,0,5e9,10e9]):
        fig = plt.figure(figsize=(10,5))
        ax = plt.subplot(111)
        legLabs = []
    
        # eqYrMMM = 2005
        # thisEqYr_f = 2289
        eqYrMMM_126 = eqYearsMMM.loc[dict(scenario='ssp126',period='rise')]
        eqYrMMM_534 = eqYearsMMM.loc[dict(scenario='ssp534-over',period='rise')]
        thisEqYr_f_126 = eqYearsMMM.loc[dict(scenario='ssp126',period='fall')]
        thisEqYr_f_534 = eqYearsMMM.loc[dict(scenario='ssp534-over',period='fall')]
    
        ax.fill_between(amocArr0.year, 
                        amocArr0.mean('model')-amocArr0.std('model'),
                        amocArr0.mean('model')+amocArr0.std('model'), 
                        color=cols[0], alpha=0.2)
        ax.plot(amocArr0.year, amocArr0.mean('model'), color=cols[0], alpha=0.5)
        ax.plot(amocArr0.year, amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[0], linewidth=2)
        ax.scatter(eqYrMMM_126,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_126)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(1990,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_126)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(thisEqYr_f_126,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_126)],
                    marker='s', color=cols[0], zorder=2.1)
        ax.scatter(1990,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_126)],
                    marker='s', color=cols[0], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[0])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.fill_between(amocArr1.year, 
                        amocArr1.mean('model')-amocArr1.std('model'),
                        amocArr1.mean('model')+amocArr1.std('model'), 
                        color=cols[1], alpha=0.2)
        ax.plot(amocArr1.year, amocArr1.mean('model'), color=cols[1], alpha=0.5)
        ax.plot(amocArr1.year, amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[1], linewidth=2)
        ax.scatter(eqYrMMM_534,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_534)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(1990,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_534)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(thisEqYr_f_534,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_534)],
                    marker='s', color=cols[1], zorder=2.1)
        ax.scatter(1990,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_534)],
                    marker='s', color=cols[1], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[1])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.set_ylabel(prefix+'AMOC strength, kg s$^{-1}$')
        ax.legend(legLabs, loc='upper right')
        # ax.set_xlabel('Years since experiment start')
        # ax.set_title('1pctCO2-cdr experiment')
        ax.axis(axisBnds)
        
        ax.set_yticks(yTicks)
        if np.max(yTicks) > 1000:
            ax.ticklabel_format(axis='y', scilimits=(9,9))
        
        return fig
    
    # A function to make the AMOC timeseries plot
    def amoc_timeseries_comp_smooth(amocArr0, amocArr1, labs, cols, axisBnds=[1985,2300,0,2.8e10], prefix='', yTicks=[-15e9,-10e9,-5e9,0,5e9,10e9]):
        fig = plt.figure(figsize=(10,5))
        ax = plt.subplot(111)
        legLabs = []
    
        # eqYrMMM = 2005
        # thisEqYr_f = 2289
        eqYrMMM_126 = eqYearsMMM.loc[dict(scenario='ssp126',period='rise')]
        eqYrMMM_534 = eqYearsMMM.loc[dict(scenario='ssp534-over',period='rise')]
        thisEqYr_f_126 = eqYearsMMM.loc[dict(scenario='ssp126',period='fall')]
        thisEqYr_f_534 = eqYearsMMM.loc[dict(scenario='ssp534-over',period='fall')]
    
        ax.fill_between(amocArr0.year, 
                        amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()-amocArr0.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(),
                        amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()+amocArr0.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(), 
                        color=cols[0], alpha=0.2)
        ax.plot(amocArr0.year, amocArr0.mean('model'), color=cols[0], alpha=0.5)
        ax.plot(amocArr0.year, amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[0], linewidth=2)
        ax.scatter(eqYrMMM_126,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_126)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(1990,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_126)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(thisEqYr_f_126,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_126)],
                    marker='s', color=cols[0], zorder=2.1)
        ax.scatter(1990,amocArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_126)],
                    marker='s', color=cols[0], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[0])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.fill_between(amocArr1.year, 
                        amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()-amocArr1.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(),
                        amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()+amocArr1.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(), 
                        color=cols[1], alpha=0.2)
        ax.plot(amocArr1.year, amocArr1.mean('model'), color=cols[1], alpha=0.5)
        ax.plot(amocArr1.year, amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[1], linewidth=2)
        ax.scatter(eqYrMMM_534,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_534)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(1990,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM_534)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(thisEqYr_f_534,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_534)],
                    marker='s', color=cols[1], zorder=2.1)
        ax.scatter(1990,amocArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f_534)],
                    marker='s', color=cols[1], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[1])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.set_ylabel(prefix+'AMOC strength, kg s$^{-1}$')
        ax.legend(legLabs, loc='upper right')
        # ax.set_xlabel('Years since experiment start')
        # ax.set_title('1pctCO2-cdr experiment')
        ax.axis(axisBnds)
        
        ax.set_yticks(yTicks)
        if np.max(yTicks) > 1000:
            ax.ticklabel_format(axis='y', scilimits=(9,9))
        
        return fig
    
    # A function to make a generic timeseries plot
    def generic_timeseries_comp(varArr0, varArr1, figi, labs, cols, yLab, axisBnds=[1985,2300,-1,1]):
        fig = plt.figure(figsize=(9,4))
        ax = plt.subplot(111)
        legLabs = []
    
        thisEqYr_r0 = eqYearsMMM.loc[dict(period='rise', scenario='ssp126')]
        thisEqYr_f0 = eqYearsMMM.loc[dict(period='fall', scenario='ssp126')]
        thisEqYr_r1 = eqYearsMMM.loc[dict(period='rise', scenario='ssp534-over')]
        thisEqYr_f1 = eqYearsMMM.loc[dict(period='fall', scenario='ssp534-over')]
    
        ax.fill_between(varArr0.year, 
                        varArr0.mean('model')-varArr0.std('model'),
                        varArr0.mean('model')+varArr0.std('model'), 
                        color=cols[0], alpha=0.2)
        ax.plot(varArr0.year, varArr0.mean('model'), color=cols[0], alpha=0.5)
        ax.plot(varArr0.year, varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[0], linewidth=2)
        ax.scatter(thisEqYr_r0,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r0)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(1990,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r0)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(thisEqYr_f0,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f0)],
                    marker='s', color=cols[0], zorder=2.1)
        ax.scatter(1990,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f0)],
                    marker='s', color=cols[0], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[0])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.fill_between(varArr1.year, 
                        varArr1.mean('model')-varArr1.std('model'),
                        varArr1.mean('model')+varArr1.std('model'), 
                        color=cols[1], alpha=0.2)
        ax.plot(varArr1.year, varArr1.mean('model'), color=cols[1], alpha=0.5)
        ax.plot(varArr1.year, varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[1], linewidth=2)
        ax.scatter(thisEqYr_r1,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r1)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(1990,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r1)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(thisEqYr_f1,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f1)],
                    marker='s', color=cols[1], zorder=2.1)
        ax.scatter(1990,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f1)],
                    marker='s', color=cols[1], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[1])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.set_ylabel(yLab)
        ax.legend(legLabs, loc='upper right')
        # ax.set_xlabel('Years since experiment start')
        # ax.set_title('1pctCO2-cdr experiment')
        if len(axisBnds) == 4:
            ax.axis(axisBnds)
        
        return fig
    
    # A function to make a generic timeseries plot
    def generic_timeseries_comp_smooth(varArr0, varArr1, figi, labs, cols, yLab, 
                                       axisBnds=[1985,2300,-1,1], leftYr=1990, 
                                       legPlace='upper left', yLines=0):
        fig = plt.figure(figsize=(9,4))
        ax = plt.subplot(111)
        legLabs = []
    
        thisEqYr_r0 = eqYearsMMM.loc[dict(period='rise', scenario='ssp126')]
        thisEqYr_f0 = eqYearsMMM.loc[dict(period='fall', scenario='ssp126')]
        thisEqYr_r1 = eqYearsMMM.loc[dict(period='rise', scenario='ssp534-over')]
        thisEqYr_f1 = eqYearsMMM.loc[dict(period='fall', scenario='ssp534-over')]
    
        ax.plot([1850,2300],[0,0],color='grey',linewidth=0.5)
        legLabs.append('_')
        if yLines != 0:
            # Add more horizontal lines
            for this_yLine in yLines:
                ax.plot([1850,2300],[this_yLine,this_yLine],color='grey',linewidth=0.5)
                legLabs.append('_')
        
    
        ax.fill_between(varArr0.year, 
                        varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()-varArr0.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(),
                        varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()+varArr0.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(), 
                        color=cols[0], alpha=0.2)
        ax.plot(varArr0.year, varArr0.mean('model'), color=cols[0], alpha=0.5)
        ax.plot(varArr0.year, varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[0], linewidth=2)
        ax.scatter(thisEqYr_r0,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r0)],
                    marker='>', color='dark'+cols[0], zorder=2.1, s=100)
        ax.scatter(leftYr,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r0)],
                    marker='>', color='dark'+cols[0], zorder=2.1, s=100)
        ax.scatter(thisEqYr_f0,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f0)],
                    marker='s', color='dark'+cols[0], zorder=2.1, s=100)
        ax.scatter(leftYr,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f0)],
                    marker='s', color='dark'+cols[0], zorder=2.1, s=100)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[0])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.fill_between(varArr1.year, 
                        varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()-varArr1.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(),
                        varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()+varArr1.std('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean(), 
                        color=cols[1], alpha=0.2)
        ax.plot(varArr1.year, varArr1.mean('model'), color=cols[1], alpha=0.5)
        ax.plot(varArr1.year, varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), 
                color=cols[1], linewidth=2)
        ax.scatter(thisEqYr_r1,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r1)],
                    marker='>', color='dark'+cols[1], zorder=2.1, s=100)
        ax.scatter(leftYr,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_r1)],
                    marker='>', color='dark'+cols[1], zorder=2.1, s=100)
        ax.scatter(thisEqYr_f1,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f1)],
                    marker='s', color='dark'+cols[1], zorder=2.1, s=100)
        ax.scatter(leftYr,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean().loc[dict(year=thisEqYr_f1)],
                    marker='s', color='dark'+cols[1], zorder=2.1, s=100)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[1])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.set_ylabel(yLab)
        ax.legend(legLabs, loc=legPlace)
        # ax.set_xlabel('Years since experiment start')
        # ax.set_title('1pctCO2-cdr experiment')
        if len(axisBnds) == 4:
            ax.axis(axisBnds)
        
        return fig
    
    
    # A function to make a generic timeseries plot
    def generic_timeseries_comp_max(varArr0, varArr1, figi, labs, cols, yLab, axisBnds=[1985,2300,-1,1]):
        fig = plt.figure(figsize=(9,4))
        ax = plt.subplot(111)
        legLabs = []
    
        thisEqYr_r0 = eqYearsMMM.loc[dict(period='rise', scenario='ssp126')]
        thisEqYr_f0 = eqYearsMMM.loc[dict(period='fall', scenario='ssp126')]
        thisEqYr_r1 = eqYearsMMM.loc[dict(period='rise', scenario='ssp534-over')]
        thisEqYr_f1 = eqYearsMMM.loc[dict(period='fall', scenario='ssp534-over')]
    
        ax.fill_between(varArr0.year, 
                        varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()-varArr0.std('model'),
                        varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()+varArr0.std('model'), 
                        color=cols[0], alpha=0.2)
        ax.plot(varArr0.year, varArr0.mean('model'), color=cols[0], alpha=0.5)
        ax.plot(varArr0.year, varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).max(), 
                color=cols[0], linewidth=2)
        ax.scatter(thisEqYr_r0,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_r0)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(1990,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_r0)],
                    marker='>', color=cols[0], zorder=2.1)
        ax.scatter(thisEqYr_f0,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_f0)],
                    marker='s', color=cols[0], zorder=2.1)
        ax.scatter(1990,varArr0.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_f0)],
                    marker='s', color=cols[0], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[0])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.fill_between(varArr1.year, 
                        varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()-varArr1.std('model'),
                        varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean()+varArr1.std('model'), 
                        color=cols[1], alpha=0.2)
        ax.plot(varArr1.year, varArr1.mean('model'), color=cols[1], alpha=0.5)
        ax.plot(varArr1.year, varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).max(), 
                color=cols[1], linewidth=2)
        ax.scatter(thisEqYr_r1,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_r1)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(1990,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_r1)],
                    marker='>', color=cols[1], zorder=2.1)
        ax.scatter(thisEqYr_f1,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_f1)],
                    marker='s', color=cols[1], zorder=2.1)
        ax.scatter(1990,varArr1.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).max().loc[dict(year=thisEqYr_f1)],
                    marker='s', color=cols[1], zorder=2.1)
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append(labs[1])
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        
        ax.set_ylabel(yLab)
        ax.legend(legLabs, loc='upper right')
        # ax.set_xlabel('Years since experiment start')
        # ax.set_title('1pctCO2-cdr experiment')
        if len(axisBnds) == 4:
            ax.axis(axisBnds)
        
        return fig
    
    
    # Polar plotting for sea ice plots
    import matplotlib.path as mpath
    def polarCentral_set_latlim(lat_lims, ax):
        ax.set_extent([-180, 180, lat_lims[0], lat_lims[1]], ccrs.PlateCarree())
        theta = np.linspace(0, 2*np.pi, 100)
        center, radius = [0.5, 0.5], 0.5
        verts = np.vstack([np.sin(theta), np.cos(theta)]).T
        circle = mpath.Path(verts * radius + center)
        ax.set_boundary(circle, transform=ax.transAxes)
    
    
    # Plot difference in sea ice between two scenarios 
    def seaiceplotter_gwl(thisArray0, thisArray1, hemisphere, figi, binW, cmp=mpl.cm.seismic_r, 
                          lvls=np.arange(-100,101,1), agreeOn=False, tHold=0.75, exceptions=[],
                          cbOn=False, regiON=False, landMask=False):
        
        # exclude the exception models
        modListTrim = list(thisArray0.model.values)
        for thisEx in exceptions:
            if thisEx in thisArray0.model.values:
                modListTrim.remove(thisEx)
        thisArray0 = thisArray0.loc[dict(model=modListTrim)]
        thisArray1 = thisArray1.loc[dict(model=modListTrim)]
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray0.lon>180):
            thisArray0 = thisArray0.assign_coords(lon=(((thisArray0.lon + 180) % 360) - 180))
            thisArray0 = thisArray0.sortby('lon')
        if np.max(thisArray1.lon>180):
            thisArray1 = thisArray1.assign_coords(lon=(((thisArray1.lon + 180) % 360) - 180))
            thisArray1 = thisArray1.sortby('lon')
        
        # Set the hemispherical constraints
        if hemisphere == 'NH':
            proj = ccrs.NorthPolarStereo(central_longitude=0)
            latLims = [40,90]
        elif hemisphere == 'SH':
            proj = ccrs.SouthPolarStereo(central_longitude=0)
            latLims = [-90,-40]
            
        assert set(thisArray0.model.values) == set(thisArray1.model.values)
        
        # Set up data arrays for saving period values and the difference between them
        plotArr = xr.DataArray(data=np.nan, dims=['lat','lon','model'], 
                               coords=[thisArray0.lat,thisArray0.lon,thisArray0.model])
        
        plotArr0 = xr.DataArray(data=np.nan, dims=['lat','lon','model'], 
                                coords=[thisArray0.lat,thisArray0.lon,thisArray0.model])
        plotArr1 = xr.DataArray(data=np.nan, dims=['lat','lon','model'], 
                                coords=[thisArray1.lat,thisArray1.lon,thisArray1.model])
        
        # Yend_ra = Yend+1-mdpt # last year of the rolling average data
        
        binHalf = round((binW+0.1)/2)
        
        for thisMod in thisArray0.model.values:
            siconc_ra0 = thisArray0.loc[dict(model=thisMod)].rolling(year=binW, center=True).mean()
            siconc_ra1 = thisArray1.loc[dict(model=thisMod)].rolling(year=binW, center=True).mean()
            
            # thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f0 = int(eqYearsAll.loc[dict(period='fall', scenario=scenarios[0], model=thisMod)])
            thisEqYr_f1 = int(eqYearsAll.loc[dict(period='fall', scenario=scenarios[1], model=thisMod)])
    
            plotArr0.loc[dict(model=thisMod)] = siconc_ra0.loc[dict(year=slice(thisEqYr_f0-binHalf+1, thisEqYr_f0+binHalf-1))].mean('year')
            plotArr1.loc[dict(model=thisMod)] = siconc_ra1.loc[dict(year=slice(thisEqYr_f1-binHalf+1, thisEqYr_f1+binHalf-1))].mean('year')
            plotArr.loc[dict(model=thisMod)] = plotArr1.loc[dict(model=thisMod)] - plotArr0.loc[dict(model=thisMod)]
            
        plotArrMMM = plotArr.mean('model')
        
        # plt.rc('font', size=10)
        levels = lvls 
        cmap = cmp 
        
        figSI = plt.figure(figi, figsize=(7,7))
        ax = figSI.add_subplot(111, projection=proj, aspect='auto')
        lon = plotArrMMM.coords['lon']
        lon_idx = plotArrMMM.dims.index('lon')
        cf = ax.pcolormesh(lon, plotArrMMM.lat.values, plotArrMMM, 
                           vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cmap)
        
        if cbOn:
            cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend='both')
    
        # Gridline customisation
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linewidth=2, color='lightgrey', alpha=0.5, linestyle=':')
        gl.xlocator = mticker.FixedLocator([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
        gl.xlabel_style = {'size': 15, 'color': 'gray'}
        gl.xlabel_style = {'color': 'red', 'weight': 'bold'}
           
        ax.coastlines(linewidth=0.5, zorder=2.3)
        
        polarCentral_set_latlim((latLims[0],latLims[1]),ax)
        
        if agreeOn:
            agreeArr = change_sign_agree(plotArr0, plotArr1, tHold)
            # # I get errors if the longitude isn't from -180 to 180, so reassign coords:
            # if np.max(agreeArr.lon>180):
            #     agreeArr = agreeArr.assign_coords(lon=(((agreeArr.lon + 180) % 360) - 180))
            #     agreeArr = agreeArr.sortby('lon')
            wrap_data_st, wrap_lon_st = add_cyclic_point(agreeArr, coord=lon, axis=lon_idx)
            st = ax.contourf(wrap_lon_st, agreeArr.lat.values, wrap_data_st, 
                             [0.0,0.9,1.1],hatches=['///',None], #['xxxxx',None], 
                             colors='none', transform=ccrs.PlateCarree(), zorder=2.1)
        
        # ax.set_title(hemisphere+' - change at '+str(targetGWL)+' GWL ('+str(len(plotArr.model.values))+' models)')
        
        if landMask:
            ax.add_feature(cartopy.feature.LAND, color='white', zorder=2.2)
        
        if regiON:
            mySHregs2.plot_regions(ax=ax, add_label=False, line_kws={'zorder':2.3})
            ax.text(219.5,-83,'P',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
            ax.text(336,-83,'A',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
            ax.text(83.5,-83,'I',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
        
        return figSI
    
    
    # Plot difference in sea ice at the same GWL. This version for a single model. 
    def seaiceplotter_gwl_1mod(thisArray, thisMod, hemisphere, figi, binW, cmp=mpl.cm.seismic_r, lvls=np.arange(-100,101,1)):
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray.lon>180):
            thisArray = thisArray.assign_coords(lon=(((thisArray.lon + 180) % 360) - 180))
            thisArray = thisArray.sortby('lon')
        
        # Set the hemispherical constraints
        if hemisphere == 'NH':
            proj = ccrs.NorthPolarStereo(central_longitude=0)
            latLims = [40,90]
        elif hemisphere == 'SH':
            proj = ccrs.SouthPolarStereo(central_longitude=0)
            latLims = [-90,-40]
        
        siconc_ra = thisArray.rolling(year=binW, center=True).mean()
        # thisEqYr = int(eqYearsAll.loc[dict(scenario=thisScen,model=thisMod)])
        thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
        thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
    
        siconc_P0 = siconc_ra.loc[dict(year=thisEqYr_r)]
        siconc_P1 = siconc_ra.loc[dict(year=thisEqYr_f)]
        plotArr = siconc_P1 - siconc_P0
        
        # plt.rc('font', size=10)
        levels = lvls 
        cmap = cmp 
        
        fig = plt.figure(figi, figsize=(7,7))
        ax = fig.add_subplot(111, projection=proj, aspect='auto')
        lon = plotArr.coords['lon']
        lon_idx = plotArr.dims.index('lon')
        cf = ax.pcolormesh(lon, plotArr.lat.values, plotArr, 
                            vmin=np.min(levels), vmax=np.max(levels),
                            rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                            transform=ccrs.PlateCarree(), cmap = cmap)
    
        # Gridline customisation
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linewidth=2, color='lightgrey', alpha=0.5, linestyle=':')
        gl.xlocator = mticker.FixedLocator([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
        gl.xlabel_style = {'size': 15, 'color': 'gray'}
        gl.xlabel_style = {'color': 'red', 'weight': 'bold'}
           
        ax.coastlines(linewidth=0.5)
        
        polarCentral_set_latlim((latLims[0],latLims[1]),ax)
        
        ax.set_title(thisMod)
        
        return fig
    
    # Plot difference in sea ice at the same GWL. This version for a single model. 
    def seaiceplotter_gwl_1mod_compScen(thisArray0, thisArray1, thisMod, hemisphere, 
                                        figi, binW, cmp=mpl.cm.seismic_r, lvls=np.arange(-100,101,1),
                                        cbOn=False, landMask=False, regiON=False):
    
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray0.lon>180):
            thisArray0 = thisArray0.assign_coords(lon=(((thisArray0.lon + 180) % 360) - 180))
            thisArray0 = thisArray0.sortby('lon')
        if np.max(thisArray1.lon>180):
            thisArray1 = thisArray1.assign_coords(lon=(((thisArray1.lon + 180) % 360) - 180))
            thisArray1 = thisArray1.sortby('lon')
        
        # Set the hemispherical constraints
        if hemisphere == 'NH':
            proj = ccrs.NorthPolarStereo(central_longitude=0)
            latLims = [40,90]
        elif hemisphere == 'SH':
            proj = ccrs.SouthPolarStereo(central_longitude=0)
            latLims = [-90,-40]
        
        # Set up data arrays for saving period values and the difference between them
        plotArr = xr.DataArray(data=np.nan, dims=['lat','lon'], 
                               coords=[thisArray0.lat,thisArray0.lon])
        
        plotArr0 = xr.DataArray(data=np.nan, dims=['lat','lon'], 
                                coords=[thisArray0.lat,thisArray0.lon])
        plotArr1 = xr.DataArray(data=np.nan, dims=['lat','lon'], 
                                coords=[thisArray1.lat,thisArray1.lon])
        
        binHalf = round((binW+0.1)/2)
        
        siconc_ra0 = thisArray0.rolling(year=binW, center=True).mean()
        siconc_ra1 = thisArray1.rolling(year=binW, center=True).mean()
        
        # thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
        thisEqYr_f0 = int(eqYearsAll.loc[dict(period='fall', scenario=scenarios[0], model=thisMod)])
        thisEqYr_f1 = int(eqYearsAll.loc[dict(period='fall', scenario=scenarios[1], model=thisMod)])
    
        plotArr0 = siconc_ra0.loc[dict(year=slice(thisEqYr_f0-binHalf+1, thisEqYr_f0+binHalf-1))].mean('year')
        plotArr1 = siconc_ra1.loc[dict(year=slice(thisEqYr_f1-binHalf+1, thisEqYr_f1+binHalf-1))].mean('year')
        plotArr = plotArr1 - plotArr0
        
        # plt.rc('font', size=10)
        levels = lvls 
        cmap = cmp 
        
        figSI = plt.figure(figi, figsize=(7,7))
        ax = figSI.add_subplot(111, projection=proj, aspect='auto')
        lon = plotArr.coords['lon']
        lon_idx = plotArr.dims.index('lon')
        cf = ax.pcolormesh(lon, plotArr.lat.values, plotArr, 
                           vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cmap)
        
        if cbOn:
            cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend='both')
    
        # Gridline customisation
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linewidth=2, color='lightgrey', alpha=0.5, linestyle=':')
        gl.xlocator = mticker.FixedLocator([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
        gl.xlabel_style = {'size': 15, 'color': 'gray'}
        gl.xlabel_style = {'color': 'red', 'weight': 'bold'}
           
        ax.coastlines(linewidth=0.5, zorder=2.3)
        
        polarCentral_set_latlim((latLims[0],latLims[1]),ax)
        
        ax.set_title(thisMod)
        
        if landMask:
            ax.add_feature(cartopy.feature.LAND, color='white', zorder=2.2)
        
        if regiON:
            mySHregs2.plot_regions(ax=ax, add_label=False, line_kws={'zorder':2.3})
            ax.text(219.5,-83,'P',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
            ax.text(336,-83,'A',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
            ax.text(83.5,-83,'I',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
        
        return figSI
    
    
    # Plot difference in sea ice between two scenarios 
    def seaiceplotter_basic(thisArray, hemisphere, figi, binW, cmp=mpl.cm.seismic_r, 
                            lvls=np.arange(-100,101,1), exceptions=[],
                            cbOn=False, regiON=False, landMask=False):
        
        # exclude the exception models
        modListTrim = list(thisArray.model.values)
        for thisEx in exceptions:
            if thisEx in thisArray.model.values:
                modListTrim.remove(thisEx)
        thisArray = thisArray.loc[dict(model=modListTrim)]
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(thisArray.lon>180):
            thisArray = thisArray.assign_coords(lon=(((thisArray.lon + 180) % 360) - 180))
            thisArray = thisArray.sortby('lon')
        
        # Set the hemispherical constraints
        if hemisphere == 'NH':
            proj = ccrs.NorthPolarStereo(central_longitude=0)
            latLims = [40,90]
        elif hemisphere == 'SH':
            proj = ccrs.SouthPolarStereo(central_longitude=0)
            latLims = [-90,-40]
        
        # Set up data arrays for saving period values and the difference between them
        plotArr = xr.DataArray(data=np.nan, dims=['lat','lon','model'], 
                               coords=[thisArray.lat,thisArray.lon,thisArray.model])
        
        binHalf = round((binW+0.1)/2)
        
        for thisMod in thisArray.model.values:
            siconc_ra0 = thisArray.loc[dict(model=thisMod)].rolling(year=binW, center=True).mean()
            
            # thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f0 = int(eqYearsAll.loc[dict(period='fall', scenario=scenarios[0], model=thisMod)])
    
            plotArr.loc[dict(model=thisMod)] = siconc_ra0.loc[dict(year=slice(thisEqYr_f0-binHalf+1, thisEqYr_f0+binHalf-1))].mean('year')
            
        plotArrMMM = plotArr.mean('model')
        
        levels = lvls 
        cmap = cmp 
        
        figSI = plt.figure(figi, figsize=(7,7))
        ax = figSI.add_subplot(111, projection=proj, aspect='auto')
        lon = plotArrMMM.coords['lon']
        lon_idx = plotArrMMM.dims.index('lon')
        cf = ax.pcolormesh(lon, plotArrMMM.lat.values, plotArrMMM, 
                           vmin=np.min(levels), vmax=np.max(levels),
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cmap)
        
        if cbOn:
            cb = plt.colorbar(cf, ax=ax, orientation='horizontal', extend='both')
    
        # Gridline customisation
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=False,
                          linewidth=2, color='lightgrey', alpha=0.5, linestyle=':')
        gl.xlocator = mticker.FixedLocator([-180, -135, -90, -45, 0, 45, 90, 135, 180])
        gl.ylocator = mticker.FixedLocator([-90, -45, 0, 45, 90])
        gl.xformatter = LongitudeFormatter()
        gl.yformatter = LatitudeFormatter()
        gl.xlabel_style = {'size': 15, 'color': 'gray'}
        gl.xlabel_style = {'color': 'red', 'weight': 'bold'}
           
        ax.coastlines(linewidth=0.5, zorder=2.3)
        
        polarCentral_set_latlim((latLims[0],latLims[1]),ax)
    
        if landMask:
            ax.add_feature(cartopy.feature.LAND, color='white', zorder=2.2)
        
        if regiON:
            mySHregs2.plot_regions(ax=ax, add_label=False, line_kws={'zorder':2.3})
            ax.text(219.5,-83,'P',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
            ax.text(336,-83,'A',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
            ax.text(83.5,-83,'I',backgroundcolor='lightgrey',transform=ccrs.Geodetic(), zorder=2.3)
        
        return figSI
    
    
    
    # Plot the emergence/de-emergence model agreement
    def deemergence_tHold_plot(emergeArray, scenName, figi, nonEmerge=False, modFrac=0.5, regiON=False, prefix=''):
        
        nBins = 2*len(emergeArray.model)+1    
    
        palette = ['darkturquoise','lightgrey','salmon']
        cmp = LinearSegmentedColormap.from_list("mycmap", palette)
    
        # Plotting
        proj = ccrs.Robinson(central_longitude=0)
        fig = plt.figure(figi, figsize=(10,7))
        ax = fig.add_subplot(111, projection=proj, aspect='auto')
    
        norm = mpl.colors.BoundaryNorm(np.arange(-1,1.01,2/nBins), cmp.N)
    
        cf = ax.pcolormesh(emergeArray.lon.values, emergeArray.lat.values, emergeArray.mean('model'), 
                            # vmin=-1, vmax=1,
                            norm=norm,
                            rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                            transform=ccrs.PlateCarree(), cmap=cmp)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', ticks=[-1,1])
        cb.ax.set_xticklabels(['All models de-emerge', 'All models emerge'])
           
        ax.coastlines(linewidth=0.5)
        
        # Work out areas where x% of models agree that temperatures never emerged
        nonEmArr= emergeArray.where(emergeArray==0.0,other=-1.0)
        nonEmArr = nonEmArr+1
        onesArr = xr.DataArray(data=1.0, dims=['lat','lon'], coords=[emergeArray.lat, emergeArray.lon])
        nonEmArr = onesArr.where(nonEmArr.sum('model')<(modFrac)*len(emergeArray.model),other=0.0)
        # It's counter-intuitive to use the less-than symbol, but that's what works 
        # with the hatching command we're using - we want 1.0 where hatches don't appear.
        
        # Add hatching to areas with little agreement
        if nonEmerge:
            lon = nonEmArr.coords['lon']
            print("Original shape: ", nonEmArr.shape)
            lon_idx = nonEmArr.dims.index('lon')
            wrap_data_st, wrap_lon_st = add_cyclic_point(nonEmArr, coord=lon, axis=lon_idx)
            print('New shape: ', wrap_data_st.shape)
            st = ax.contourf(wrap_lon_st, nonEmArr.lat.values, wrap_data_st, 
                             [0.0,0.9,1.1],hatches=['///',None], #['xxxxx',None], 
                             colors='none', transform=ccrs.PlateCarree(), zorder=2.1)
            # ax.text(0.93,0.0,str(tHold), va='bottom', ha='center', transform=ax.transAxes)
              
        if regiON:
            # Add the regions
            # if scenName == 'giorgi':
            #     regionmask.defined_regions.giorgi.plot(ax=ax, add_label=False)
            #     fontS = 9
            # elif scenName == 'ar6.all':
            #     regionmask.defined_regions.ar6.all.plot(ax=ax, add_label=False)
            #     fontS = 7
            regionmask.defined_regions.ar6.all[17,18,29,45].plot(ax=ax, add_label=False)
            fontS = 7
        
            # # Add the peak years as labels
            # for i in np.arange(len(Centroids)):
            #     t = ax.text(Centroids[i][0]-5,Centroids[i][1]-5,peakYrList[i], 
            #                 transform=ccrs.PlateCarree(), fontsize=fontS)
            #     t.set_bbox(dict(facecolor='white', alpha=0.5, linewidth=0))
        
        tHold = emergeArray.attrs['threshold']
        
        # scenName = scenName.split('_')[0]
        
        # ax.set_title(scenName+' ('+str(len(emergeArray.model))+' models), S/N threshold: '+str(tHold))
        # ax.set_title(scenName.split('_')[0]+', S/N: '+str(tHold), fontsize=16)
        ax.set_title(scenName+', '+prefix+' (de-)emergence over S/N = '+str(tHold))
        
        return fig
    
    # Plot the emergence/de-emergence model agreement
    def deemergence_tHold_plot_1mod(emergeArray, scenName, figi, thisMod, regiON=True):
        
        nBins = 3  
    
        palette = ['darkturquoise','lightgrey','salmon']
        cmp = LinearSegmentedColormap.from_list("mycmap", palette)
    
        # Plotting
        proj = ccrs.Robinson(central_longitude=0)
        fig = plt.figure(figi, figsize=(10,7))
        ax = fig.add_subplot(111, projection=proj, aspect='auto')
    
        norm = mpl.colors.BoundaryNorm(np.arange(-1,1.01,2/nBins), cmp.N)
    
        cf = ax.pcolormesh(emergeArray.lon.values, emergeArray.lat.values, emergeArray, 
                            # vmin=-1, vmax=1,
                            norm=norm,
                            rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                            transform=ccrs.PlateCarree(), cmap=cmp)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', ticks=[-1,1])
        cb.ax.set_xticklabels(['All models de-emerge', 'All models emerge'])
           
        ax.coastlines(linewidth=0.5)
        
        # Work out areas where x% of models agree that temperatures never emerged
        nonEmArr= emergeArray.where(emergeArray==0.0,other=-1.0)
        nonEmArr = nonEmArr+1
        # onesArr = xr.DataArray(data=1.0, dims=['lat','lon'], coords=[emergeArray.lat, emergeArray.lon])
        # nonEmArr = onesArr.where(nonEmArr.sum('model')<(modFrac)*len(emergeArray.model),other=0.0)
        # It's counter-intuitive to use the less-than symbol, but that's what works 
        # with the hatching command we're using - we want 1.0 where hatches don't appear.
        
        if regiON:
            regionmask.defined_regions.ar6.all[17,18,29,45].plot(ax=ax, add_label=False)
            fontS = 7
            
        ax.set_title(thisMod+', '+scenName)
        
        return fig
    
    # A couple of plotting functions for running checks
    def ts_checker(thisArr, ilat, ilon, figi):
        fig = plt.figure(figsize=(10,7))
        ax = plt.subplot(111)
        for thisMod in np.sort(thisArr.model.values):
            ax.plot(thisArr.year, thisArr.loc[dict(model=thisMod)].sel(lat=ilat,lon=ilon,method='nearest').rolling(year=binWidth,center=True).mean())
        ax.plot([0,500],[1,1],color='grey',linestyle='dashed')
        ax.plot([320,320],[-2,10],color='grey',linestyle='dashed')
        ax.plot([340,340],[-2,10],color='grey',linestyle='dashed')
        ax.legend(np.sort(thisArr.model.values))
        return fig
    
    def ts_checker2(thisArr, figi):
        fig = plt.figure(figsize=(10,7))
        ax = plt.subplot(111)
        for thisMod in np.sort(thisArr.model.values):
            ax.plot(thisArr.year, thisArr.loc[dict(model=thisMod)])
        # ax.plot([0,500],[1,1],color='grey',linestyle='dashed')
        # ax.plot([320,320],[-2,10],color='grey',linestyle='dashed')
        # ax.plot([340,340],[-2,10],color='grey',linestyle='dashed')
        ax.legend(np.sort(thisArr.model.values))
        return fig
        
    # A general timeseries plotter for regional averages
    def reg_timeseries_basic(thisArr, yLab='', ttl=''):
        # Plot timeseries
        fig = plt.figure(figi,figsize=(7,5))
        ax = plt.subplot(111)
        legLabs=[]
        i=0
        for thisMod in natsorted(thisArr.model.values):
            ax.plot(thisArr.year, thisArr.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=1.0)
            legLabs.append(thisMod)
            i+=1
        ax.plot(thisArr.year, thisArr.mean('model'), color='black', linewidth=2.0, alpha=1.0)
        legLabs.append('MMM')
        # ax.axis([0,500,-1,17])
        ax.set_ylabel(yLab)
        ax.set_title(ttl)
        ax.legend(legLabs)
        return fig    
    
    
    def reg_timeseries(thisArr, yLab='', ttl='', thisLoc='lower right', thisAx=[1850,2300,0,70]):
        # Plot timeseries
        fig = plt.figure(figi,figsize=(10,7))
        ax = plt.subplot(111)
        legLabs=[]
        i=0
        # ax.plot([140,140],[0,10000],color='grey',linewidth=0.5,linestyle='dashed')
        legLabs.append('_')
        for thisMod in thisArr.model.values:
            print(thisMod)
            thisArrMod = thisArr.loc[dict(model=thisMod)]
            thisArrMod_ra = thisArrMod.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean()
            ax.plot(thisArrMod.year, thisArrMod, color=mpl.cm.Paired(i), alpha=0.2)
            legLabs.append('_')
            ax.plot(thisArrMod.year, thisArrMod_ra, color=mpl.cm.Paired(i), alpha=1.0)
            legLabs.append(thisMod)
            # Add play/stop markers
            thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
            ax.scatter(thisEqYr_r,thisArrMod_ra.loc[dict(year=thisEqYr_r)],
                       marker='>', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(2005,thisArrMod_ra.loc[dict(year=thisEqYr_r)],
                       marker='>', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(thisEqYr_f,thisArrMod_ra.loc[dict(year=thisEqYr_f)],
                       marker='s', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(2010,thisArrMod_ra.loc[dict(year=thisEqYr_f)],
                       marker='s', color=mpl.cm.Paired(i), alpha=1.0)
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            i+=1
        ax.plot(thisArr.year, thisArr.mean('model'), color='black', linewidth=2.0, alpha=0.2)
        legLabs.append('_')
        ax.plot(thisArr.year, thisArr.mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), color='black', linewidth=2.0, alpha=1.0)
        legLabs.append('MMM')
        # Add play/stop markers
        eqYrMMM = eqYearsMMM.loc[dict(period='rise',scenario=thisScen)]
        ax.scatter(eqYrMMM,thisArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                   marker='>', color='black')
        ax.scatter(2005,thisArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                   marker='>', color='black')
        ax.scatter(thisEqYr_f,thisArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                   marker='s', color='black')
        ax.scatter(2010,thisArr.mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                   marker='s', color='black')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        ax.set_ylabel(yLab)
        ax.set_title(ttl)
        ax.legend(legLabs, loc=thisLoc)
        ax.axis(thisAx)
    
        return fig    
    
    def time_over_SN(inArr, tHold, sumOn=True):
        # # trim years beyond 340 for comparison
        # inArr = inArr.loc[dict(year=slice(0,340))]
        outArr = inArr.where(inArr>tHold, other=0.0)
        outArr = outArr.where(outArr==0.0, other=1.0)
        if sumOn:
            outArr = outArr.sum('year')
        return outArr
    
    # For each region in the globe, check if distributions are statistically signficantly
    # different and warmer/cooler. Here comparing two scenarios at the targetGWL
    def significance_tester_1mod(da, tHold, thisMod):
        
        KSmask = maskNd.copy(deep=True)
        KSmask = KSmask.where(KSmask==1, other=np.nan)
        
        period=[0,0]
        period[0] = eqYearsAll.loc[dict(model=thisMod, scenario='ssp126', period='fall')]
        period[1] = eqYearsAll.loc[dict(model=thisMod, scenario='ssp534-over', period='fall')]
        
        for thisReg in da.region.values:
            print(thisReg)
            da_reg = da.loc[dict(region=thisReg)]
            da_reg = da_reg.dropna('year',how='any')
            
            arr0 = da.loc[dict(scenario='ssp126', year=slice(period[0]-10,period[0]+10), region=thisReg)]
            arr1 = da.loc[dict(scenario='ssp534-over', year=slice(period[1]-10,period[1]+10), region=thisReg)]
            
            arr0 = arr0.dropna('year',how='any')
            arr1 = arr1.dropna('year',how='any')
                
            # Perform a two-sided K-S test on the two samples
            KS_params_cool = ss.kstest(arr0, arr1, alternative='less')
            KS_params_warm = ss.kstest(arr0, arr1, alternative='greater')
    
            # Check for significance
            plotMod = False
            
            if KS_params_cool[1] < tHold:
                KSmask.loc[dict(region=thisReg)] = KSmask.loc[dict(region=thisReg)] * -1
            elif KS_params_warm[1] < tHold:
                KSmask.loc[dict(region=thisReg)] = KSmask.loc[dict(region=thisReg)] * 1    
            else:
                KSmask.loc[dict(region=thisReg)] = KSmask.loc[dict(region=thisReg)] * 0
            if KS_params_cool[1] < tHold and KS_params_warm[1] < tHold:
                print('    CAUTION! SS increase AND decrease!!!')
                plotMod = True
                
        return KSmask, plotMod
    
    # Compares one scenario at two times
    def dist_plotter_1mod(da, period, thisReg, scenLab, testOn=False):
        arr0 = da.loc[dict(scenario='ssp126', year=slice(period[0]-10,period[0]+10), region=thisReg)]
        arr1 = da.loc[dict(scenario='ssp534-over', year=slice(period[1]-10,period[1]+10), region=thisReg)]
        
        arr0 = arr0.dropna('year',how='any')
        arr1 = arr1.dropna('year',how='any')
        
        minVal = np.min([np.min(arr0),np.min(arr1)])
        maxVal = np.max([np.max(arr0),np.max(arr1)])
        binRng = np.arange(int(minVal),int(maxVal)+0.01,(maxVal-minVal)/100)
            
        fig = plt.figure(figsize=(10,7))
        ax = plt.subplot(111)
        ax.hist(arr0, color='blue', alpha=0.5, bins=binRng)
        ax.hist(arr1, color='red', alpha=0.5, bins=binRng)
        ax.legend([str(period[0]), str(period[1])], loc='upper left')
        ax.set_title('tas, '+scenLab+': '+thisReg)
        
        if testOn:
            # Perform a two-sided K-S test on the two samples
            KS_params = ss.kstest(arr0, arr1)
            xPt = np.nanpercentile(arr0.values, 90)
            yPt = len(arr0)/50
            print(xPt, yPt)
            ax.text(xPt, yPt, 'p-value: {:.2e}'.format(KS_params[1]))
            if KS_params[1] < tHold:
                ax.text(xPt, yPt*0.95, 'Significantly different at {:.0f}% level'.format(100-tHold*100))
            else:
                ax.text(xPt, yPt*0.95, 'Not significantly different at {:.0f}% level'.format(100-tHold*100))
        
        return fig
    
    # A function to plot all the regions in the globe, whether they're cooler or hotter
    # and whether the distributions are statistically significantly different
    def globe_plotter(KSmask, thisScen, lbl, levels=[-1,-0.33,0.33,1], tickLabs=['Cooler', 'Not significantly different', 'Warmer']):
        
        # Change nan to 0 and sum along region dimension to get plot array
        KSmask = KSmask.fillna(0.0)
        KSmask = KSmask.sum('region')
        
        # cMap = mpl.cm.coolwarm
        cMap = mpl.cm.seismic
        
        proj = ccrs.Robinson(central_longitude=0)
        fig = plt.figure(figsize=(10,7))
        ax = fig.add_subplot(111, projection=proj, aspect='auto')
        ax.coastlines(linewidth=0.5)
        ax.set_title('Changes in tas distributions, '+targetGWL+' GWL ('+lbl+'), '+thisScen)
        
        # levels = [-1,-0.33,0.33,1]
        # levels = np.arange(-1,1.01,2/7)
        norm = mpl.colors.BoundaryNorm(levels, cMap.N)
        
        # I get errors if the longitude isn't from -180 to 180, so reassign coords:
        if np.max(KSmask.lon>180):
            KSmask = KSmask.assign_coords(lon=(((KSmask.lon + 180) % 360) - 180))
            KSmask = KSmask.sortby('lon')
        lon = KSmask.coords['lon']
        lon_idx = KSmask.dims.index('lon')
        cf = ax.pcolormesh(lon, KSmask.lat.values, KSmask, 
                           rasterized = True, # if False, every gridcell becomes a vector file. File workability is bad.
                           transform=ccrs.PlateCarree(), cmap = cMap, norm = norm)
        
        cb = plt.colorbar(cf, ax=ax, orientation='horizontal', ticks=[levels[0]*0.67,0,levels[-1]*0.67])
        cb.ax.set_xticklabels(tickLabs)
           
        ax.coastlines(linewidth=0.5)    
        
        text_kws = dict(color='black', fontsize=9, alpha=1.0, bbox=dict(pad=0.2, color="w", alpha=0.0))
        regionmask.defined_regions.ar6.all.plot(ax=ax, label='abbrev', text_kws=text_kws) #add_label=True, 
        
        return fig
    
    
    # A function to combine the GISS models into a single average value
    def giss_squasher(da):
        modsGISS = []
        modsNon = []
        for thisMod in da.model.values:
            if thisMod[0:4] == 'GISS':
                modsGISS.append(thisMod)
            else:
                modsNon.append(thisMod)
        
        da_giss = da.loc[dict(model=modsGISS)]
        da_giss = da.mean('model')
        
        da_non = da.loc[dict(model=modsNon)]
        da_all = xr.concat([da_non,da_giss.expand_dims(dim={'model':['GISS_all']})],dim='model')
        
        return da_all
        
        
    ###----Run for each variable----###
    
    
    
    # # thisSN = xr.open_dataarray(tasDir+'MM_tas_SN_all_1pctCO2-cdr_'+sciRegions+'.nc')
    # thisSN = xr.open_dataarray(tasDir+'MM_SN_1ens_1pctCO2.nc')
    # SNarr = thisSN.loc[dict(year=slice(1,500))]
    
    # # Trim the model list
    # SNarr = SNarr.loc[dict(model=list(set(SNarr.model.values)&set(commonMods)))]
    
    # S/N
    
    if 'SN' in plotVars:
        
        # Store the regional-average S/N values for plotting
        labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                  'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        SNregArr = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
                                coords=[scenarios, commonMods, labels, np.arange(2015,2301)])
        
        for thisScen in scenarios:
            
            SNarr = xr.open_dataarray(tasDir+'MM_SN_1ens_OSbase_'+thisScen+'_ext.nc')
            
            # Trim to just common models
            SNarr = SNarr.loc[dict(model=commonMods)]
            
            emergeArr2way = get_emerge_arr_perMod_OSbase(SNarr, SNth_x, thisScen, False) # Just checking for increases)
        
            if SNth_x == 1.0:
                deemergeFig = deemergence_tHold_plot(emergeArr2way, thisScen, figi, True, 0.5, False, 'tas')
            else:
                deemergeFig = deemergence_tHold_plot(emergeArr2way, thisScen, figi, True, 0.5, False, 'tas')
            figi+=1
            if figSave:
                deemergeFig.savefig(plotOutPathPaper+'SN_de-emerge_'+thisScen+'_'+str(SNth_x)+'_'+targetGWL+'.svg')
            
            # Plot end S/N
            # endSNfig = single_plotter(SNarr.loc[dict(year=slice(Yend-binWidth+1, Yend))].mean(['year','model']), 
            #                           thisScen+', MMM S/N at years '+str(Yend-binWidth+1)+'-'+str(Yend), 
            #                           np.arange(0,4.1,0.25), '$\sigma$', figi, mpl.cm.turbo)
            # figi+=1
            
            # endSNfig = single_plotter3(SNarr.loc[dict(year=slice(Yend-binWidth+1, Yend))].mean(['year','model']), 
            #                            thisScen+', MMM S/N at years '+str(Yend-binWidth+1)+'-'+str(Yend), 
            #                            np.arange(-2,4.001,0.5), 1.0, 0.0, '$\sigma$', figi, mpl.cm.RdYlBu_r, 
            #                            'neither')
            # figi+=1
            # if figSave:
            #     endSNfig.savefig(plotOutPathPaper+'SN-end_'+thisScen+'_'+thisScen+'.svg')
                
            # Get an array of SN values at targetGWL
            SNarr_targetGWL = xr.DataArray(data=np.nan, dims=['model','lat','lon'], coords=[SNarr.model,SNarr.lat,SNarr.lon])
            for thisMod in SNarr.model.values:
                P1 = [0,0]
                endEqYr = eqYearsAll.loc[dict(scenario=thisScen, model=thisMod, period='fall')]
                P1[0] = endEqYr - 10
                P1[1] = endEqYr + 10
                SNarr_targetGWL.loc[dict(model=thisMod)] = SNarr.loc[dict(model=thisMod, year=slice(P1[0],P1[1]))].mean('year')  
            
            SNfig2 = single_plotter3(SNarr_targetGWL, thisScen+', MMM S/N at '+GWL_label, 
                                        np.arange(-2,4.001,0.5), 1.0, 0.0, '$\sigma$', 
                                        figi, mpl.cm.RdYlBu_r, 'neither')
            figi+=1
            if figSave:
                SNfig2.savefig(plotOutPathPaper+'SN_'+thisScen+'_'+targetGWL+'.svg')
            
            # Plot peak S/N
            # peakSNfig = single_plotter(SNarr.max('year').mean('model'), thisScen+', MMM peak S/N', 
            #                            np.arange(0,4.1,0.25), '$\sigma$', figi, mpl.cm.turbo)
            # figi+=1
            peakSNfig = single_plotter3(SNarr.max('year').mean('model'), thisScen+', MMM peak S/N', 
                                        np.arange(-2,4.001,0.5), 1.0, 0.0, '$\sigma$', figi, mpl.cm.RdYlBu_r, 'max')
            figi+=1
            
            if figSave:
                peakSNfig.savefig(plotOutPathPaper+'SN_'+thisScen+'_peak.svg')
            
            # Calculate global mean S/N
            weights = np.cos(np.deg2rad(SNarr['lat']))
            SNarr_gm = (SNarr*weights).sum('lat').mean('lon')/np.sum(weights)    
            SNarr_gm = SNarr_gm.where(SNarr_gm!=0.0,other=np.nan)
            
            # Plot timeseries
            # P1s = [7,140]
            # P2s = [147,280]
            # yrsRise = np.arange(P1s[0],P1s[1]+1)
            # yrsFall = np.arange(P2s[0],P2s[1]+1)
            
            figSNTS = plt.figure(figi,figsize=(7,5))
            ax = plt.subplot(111)
            legLabs = []
            i = 0
            yPos = 16
            ratesList = []
            for thisMod in natsorted(SNarr_gm.model.values):
                ax.plot(SNarr_gm.year, SNarr_gm.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=1.0)
                legLabs.append(thisMod)
                
                # linRise, linFall, gradRise, gradFall = grad_rat_calc_1D(SNarr_gm.loc[dict(model=thisMod)],P1s,P2s)
                # ax.plot(yrsRise, linRise, color=mpl.cm.Paired(i), linestyle='dashed', alpha=0.5)
                # legLabs.append('_')
                # ax.plot(yrsFall, linFall, color=mpl.cm.Paired(i), linestyle='dashed', alpha=0.5)
                # legLabs.append('_')
                # # ax.text(40,yPos,'%.2f' %(gradRise*100), color=mpl.cm.Paired(i))
                # # ax.text(220,yPos,'%.2f' %(gradFall*100), color=mpl.cm.Paired(i))
                # ax.text(275,yPos,'%.2f' %(gradFall/gradRise), color=mpl.cm.Paired(i))
                # ratesList.append(float(gradFall/gradRise))
                # yPos-=1
                
                i+=1
            ax.plot(SNarr_gm.year, SNarr_gm.mean('model'), color='black', linewidth=2.0, alpha=1.0)
            legLabs.append('MMM')
            # linRise, linFall, gradRise, gradFall = grad_rat_calc_1D(SNarr_gm.mean('model'),P1s,P2s)
            # ax.plot(yrsRise, linRise, color='black', linestyle='dashed', alpha=0.5)
            # legLabs.append('_')
            # ax.plot(yrsFall, linFall, color='black', linestyle='dashed', alpha=0.5)
            # legLabs.append('_')
            # ax.text(275,yPos,'%.2f' %(gradFall/gradRise), color='black')
            ax.axis([1995,2300,-1,5])
            ax.set_ylabel('Global avg signal-to-noise, $\sigma$')
            ax.legend(legLabs, loc='upper right')
            figi += 1
            
            if figSave:
                figSNTS.savefig(plotOutPathPaper+'SN-timeseries_'+thisScen+'_OSend.svg')
        
            # Plots by model
            if singleModPlot:
                for thisMod in natsorted(emergeArr2way.model.values):
                    deemergeModPlot = deemergence_tHold_plot_1mod(emergeArr2way.loc[dict(model=thisMod)], thisScen, figi, thisMod, False)
                    figi+=1
                    if figSave:
                        deemergeModPlot.savefig(plotOutPathPaper+'SingleMods/de-emerge_'+thisMod+'_'+thisScen+'_'+str(SNth_x)+'_OSend.svg')
                
            # Calculate and plot time over S/N thresholds
            timeOver1 = time_over_SN(SNarr, 1.0)
            timeOver2 = time_over_SN(SNarr, 2.0)
            timeOver3 = time_over_SN(SNarr, 3.0)
            timeOver5 = time_over_SN(SNarr, 5.0)
            fig_to1 = single_plotter(timeOver1.mean('model'),'Years over S/N=1',np.arange(0,251,25),'',figi,mpl.cm.YlOrRd,'neither')
            figi+=1
            fig_to2 = single_plotter(timeOver2.mean('model'),'Years over S/N=2',np.arange(0,251,25),'',figi,mpl.cm.YlOrRd,'neither')
            figi+=1
            fig_to3 = single_plotter(timeOver3.mean('model'),'Years over S/N=3',np.arange(0,251,25),
                                     '',figi,mpl.cm.YlOrRd,'neither', True)
            figi+=1
            fig_to5 = single_plotter(timeOver5.mean('model'),'Years over S/N = 5',np.arange(0,251,25),
                                     '',figi,mpl.cm.YlOrRd,'neither', True)
            figi+=1
            if figSave:
                fig_to1.savefig(plotOutPathPaper+'SN_timeover_1_'+thisScen+'.svg')
                fig_to2.savefig(plotOutPathPaper+'SN_timeover_2_'+thisScen+'.svg')
                fig_to3.savefig(plotOutPathPaper+'SN_timeover_3_'+thisScen+'.svg')
                fig_to5.savefig(plotOutPathPaper+'SN_timeover_5_'+thisScen+'.svg')          
        
            # "Continent"-average S/N
            SN_NAme = regional_avg(SNarr, '', maskNAme)
            SN_SAme = regional_avg(SNarr, '', maskSAme)
            SN_NAfM = regional_avg(SNarr, '', maskNAfM)
            SN_SAfr = regional_avg(SNarr, '', maskSAfr)
            SN_Euro = regional_avg(SNarr, '', maskEuro)
            SN_CNEA = regional_avg(SNarr, '', maskCNEA)
            SN_SSEA = regional_avg(SNarr, '', maskSSEA)
            SN_Aust = regional_avg(SNarr, '', maskAust)
            
            # Time over S/N by region
            SNtimeOver = 1
            timeOver_NAme = time_over_SN(SN_NAme, SNtimeOver, False)
            timeOver_SAme = time_over_SN(SN_SAme, SNtimeOver, False)
            timeOver_NAfM = time_over_SN(SN_NAfM, SNtimeOver, False)
            timeOver_SAfr = time_over_SN(SN_SAfr, SNtimeOver, False)
            timeOver_Euro = time_over_SN(SN_Euro, SNtimeOver, False)
            timeOver_CNEA = time_over_SN(SN_CNEA, SNtimeOver, False)
            timeOver_SSEA = time_over_SN(SN_SSEA, SNtimeOver, False)
            timeOver_Aust = time_over_SN(SN_Aust, SNtimeOver, False)
            
            # Combine into single datasets
            timeOver_all = xr.concat([timeOver_NAme, timeOver_SAme, timeOver_NAfM, timeOver_SAfr,
                                     timeOver_Euro, timeOver_CNEA, timeOver_SSEA, timeOver_Aust],
                                     'region')
            labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                      'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
            timeOver_all = timeOver_all.assign_coords({'region':labels})
            
            SN_reg_all = xr.concat([SN_NAme, SN_SAme, SN_NAfM, SN_SAfr,
                                     SN_Euro, SN_CNEA, SN_SSEA, SN_Aust],
                                     'region')
            SN_reg_all = SN_reg_all.assign_coords({'region':labels})
            
            SNregArr.loc[dict(scenario=thisScen)] = SN_reg_all.loc[dict(year=slice(2015,2300))].transpose('model','region','year')
            
            # Do the new version of the CO2 concentration plot
            # A function to get the first and last instance of fraction of models with SN over the threshold
            def get_max_min_years(da, frac):
                da_trim = da.mean('model').where(da.mean('model')==frac,drop=True)
                try:
                    minmax = [da_trim.year.values.min(),da_trim.year.values.max()]
                    if minmax[1] == minmax[0]:
                        minmax[1] = 2300
                except:
                    minmax=[0,0]
                return minmax
            
    
            # Do the plotting    
            
            thisCM = mpl.cm.YlOrRd # set the colourmap
    
            colScale = timeOver_all.sum(['model','year']) # get range for scaling the colours
            cMax = float(colScale.max())
            cMin = float(colScale.min())
            cRng = cMax-cMin
            
            
            # Plot the regions
            # Sort the regions by years over S/N threshold
            rankDA = xr.DataArray(data=np.nan,dims=['region'], coords=[colScale.region])
            colScale = colScale.sortby(colScale)
            i = 1
            for thisReg in colScale.region:
                rankDA.loc[dict(region=thisReg)]=i
                i+=1
            newLabels = []
            for thisLab in labels:
                thisRank = int(rankDA.loc[dict(region=thisLab)])
                newLabels.append(str(thisRank)+' '+thisLab)
            SN_reg_all = SN_reg_all.assign_coords({'region':newLabels})
            SN_reg_all = SN_reg_all.sortby('region')
            timeOver_all = timeOver_all.assign_coords({'region':newLabels})
            timeOver_all = timeOver_all.sortby('region')
            newLabels_sorted = natsorted(newLabels)
            colScale = colScale.assign_coords({'region':newLabels_sorted})
            # colScale = colScale.sortby('region')
        
            thisCM = mpl.cm.YlOrRd    
        
            fig11 = plt.figure(figi,figsize=(7,5))
            ax1 = plt.subplot(212)
            ax1.plot([1995,2300],[SNtimeOver,SNtimeOver],color='grey',linestyle='dashed')
            for thisReg in SN_reg_all.region.values:
                print(thisReg)
                print(float(colScale.loc[dict(region=thisReg)]))
                thisCol = thisCM(round((float(colScale.loc[dict(region=thisReg)])-cMin)/cRng*200)+55)
                ax1.plot(SN_reg_all.year, SN_reg_all.loc[dict(region=thisReg)].mean('model'), color=thisCol)
            # ax1.legend(labels, loc='upper right')
            ax1.set_ylabel('Regional-average S/N')
            ax1.axis([1995,2300,-1,5])
            
            ax2 = plt.subplot(211)
            ax2.axis([1995,2300,0.5,len(timeOver_all.region)+0.5])
        
            sFac = 0.9 # scale factor
            yH = 0
            for thisReg in timeOver_all.region.values:
                yH+=1
                thisCol = thisCM(round((float(colScale.loc[dict(region=thisReg)])-cMin)/cRng*200)+55)
                print((float(colScale.loc[dict(region=thisReg)])-cMin)/cRng*255)
                for i in np.arange(0,1.0001,1/len(SNarr.model.values)):
                    x1x2 = get_max_min_years(timeOver_all.loc[dict(region=thisReg)], i)
                    print(x1x2)
                    rect = patches.Rectangle((x1x2[0], yH-(i*sFac/2)), x1x2[1]-x1x2[0], i*sFac, facecolor=thisCol)
                    ax2.add_patch(rect)
                ax2.text(2250,yH-0.25,thisReg)
            ax2.set_axis_off()
            
            plt.subplots_adjust(hspace=0.05)
            
            if figSave:
                fig11.savefig(plotOutPathPaper+'SN_timeOver_'+str(SNtimeOver)+'_'+thisScen+'_v2_OSend.svg')
        
            figi += 1
        
        
            #Test
            fig12 = plt.figure(figi,figsize=(7,5))
            ax1 = plt.subplot(111)
            ax1.plot([1995,2300],[SNtimeOver,SNtimeOver],color='grey',linestyle='dashed')
            for thisMod in SN_SSEA.model.values:
                print(thisMod)
                ax1.plot(SN_SSEA.year, SN_SSEA.loc[dict(model=thisMod)])
            # ax1.legend(labels, loc='upper right')
            ax1.set_ylabel('SSEA regional-average S/N')
            ax1.axis([1995,2300,-1,5])
            
            figi+=1
            
        # Now do by region
        for thisReg in SNregArr.region.values:
            print(thisReg)
            # maxVal = np.max(SNregArr.loc[dict(region=thisReg)])
            # minVal = np.min(SNregArr.loc[dict(region=thisReg)])
            figAerTS = generic_timeseries_comp_smooth(SNregArr.loc[dict(scenario='ssp126', region=thisReg)], 
                                               SNregArr.loc[dict(scenario='ssp534-over', region=thisReg)], 
                                               figi, scenarios, ['blue','red'], 
                                               thisReg+' - average S/N', [1985,2300,-4,6])
            figi+=1
    
    
    
    # Temperature
    if 'temp' in plotVars:
        print('temp')
        
        temp_data_126 = xr.open_dataarray(tasDir+'MM_tas_1ens_ssp126_ext.nc')
        temp_data_534 = xr.open_dataarray(tasDir+'MM_tas_1ens_ssp534-over_ext.nc')
        # Trim the model list
        temp_data_126 = temp_data_126.loc[dict(model=list(set(temp_data_126.model.values)&set(commonMods)))]
        temp_data_534 = temp_data_534.loc[dict(model=list(set(temp_data_534.model.values)&set(commonMods)))]
        
        # compPeriod = [2280,2300]
        # compPeriod = [2147,2176]
        # Use the identified year when the MMM GWL is equal across 126 and 534
        # eqYearsMMM_match126_534 = xr.open_dataarray(tasDir+'eqYearsAll_MMM_match126-534_BLadj_ext.nc')
        # compPeriod = [int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])-10,int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])+10]
        
        # Create another dataarray with the 20-year climate for each model, centred 
        # on the falling period when GWLs are equal between 126 and 534.
        
        # Load the years of equal GWL and then save the temps in a new dataarray
        temp_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,commonMods,temp_data_126.lat, temp_data_126.lon])
        for thisMod in commonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            tempArr_126 = temp_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            tempArr_534 = temp_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            temp_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = tempArr_126
            temp_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = tempArr_534
            
            
        # Do the same for the rising period
        temp_data_eqGWL_r = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,commonMods,temp_data_126.lat, temp_data_126.lon])
        for thisMod in commonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_r_126 = int(compPeriods.loc[dict(scenario='ssp126',period='rise')])
            Yr_r_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='rise')])
            
            tempArr_126 = temp_data_126.loc[dict(model=thisMod,year=slice(Yr_r_126-(binWidth-1)/2,Yr_r_126+(binWidth-1)/2))].mean('year')
            tempArr_534 = temp_data_534.loc[dict(model=thisMod,year=slice(Yr_r_534-(binWidth-1)/2,Yr_r_534+(binWidth-1)/2))].mean('year')
            
            temp_data_eqGWL_r.loc[dict(scenario='ssp126', model=thisMod)] = tempArr_126
            temp_data_eqGWL_r.loc[dict(scenario='ssp534-over', model=thisMod)] = tempArr_534
            
        
        # # Plot the difference between the two scenarios at overshoot start
        # fig = basic_plotter_plusDiff(temp_data_eqGWL_r.loc[dict(scenario='ssp126')], 
        #                               temp_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
        #                               np.arange(-1,1.01,0.1), mpl.cm.RdBu_r, figi, 
        #                               'SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', True, 0.7)
        # figi+=1
        # fig = basic_plotter_plusDiff(temp_data_eqGWL_r.loc[dict(scenario='ssp126')], 
        #                              temp_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
        #                              np.arange(-1,1.01,0.01), mpl.cm.RdBu_r, figi, 
        #                              'SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)')
        # figi+=1
        
        if GISSsquash:
            temp_data_eqGWL_f = giss_squasher(temp_data_eqGWL_f)
        
        # Plot the difference between the two scenarios
        fig = basic_plotter_plusDiff(temp_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      temp_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-1,1.01,0.1), mpl.cm.RdBu_r, figi, 
                                      'SSP5-3.4-OS tas - SSP1-2.6 tas at '+GWL_label, True, 0.7,
                                      False, False, False, False, '$\degree$C')
        if figSave and GISSsquash:
            fig.savefig(plotOutPathPaper+'temp_globalChange_534-126_'+str(targetGWL)+'_0.7agree_GISS1.svg')
        elif figSave: 
            fig.savefig(plotOutPathPaper+'temp_globalChange_534-126_'+str(targetGWL)+'_0.7agree.svg')
        figi+=1
        # fig = basic_plotter_plusDiff(temp_data_eqGWL_f.loc[dict(scenario='ssp126')], 
        #                              temp_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
        #                              np.arange(-1,1.01,0.01), mpl.cm.RdBu_r, figi, 
        #                              'SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling)')
        # figi+=1
        
        # # Plot the difference between the two scenarios
        # figNZ = basic_plotter_plusDiff(temp_data_eqGWL_f.loc[dict(scenario='ssp126')], 
        #                                temp_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
        #                                np.arange(-1,1.01,0.1), mpl.cm.RdBu_r, figi, 
        #                                'SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling)', True, 0.7, True)
        # figi+=1
        # figNZ = basic_plotter_plusDiff(temp_data_eqGWL_f.loc[dict(scenario='ssp126')], 
        #                                temp_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
        #                                np.arange(-1,1.01,0.01), mpl.cm.RdBu_r, figi, 
        #                                'SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling)', False, 0.7, True)
        # figi+=1
        
        
        # # Now do versions at years 2280-2300
        # fig = basic_plotter_plusDiff(temp_data_126.loc[dict(year=slice(2280,2300))].mean('year'), 
        #                              temp_data_534.loc[dict(year=slice(2280,2300))].mean('year'), 
        #                              np.arange(-1,1.01,0.1), mpl.cm.RdBu_r, figi, 
        #                              'SSP5-3.4 - SSP1-2.6, 2280-2300', True, 0.7)
        # figi+=1
        # fig = basic_plotter_plusDiff(temp_data_126.loc[dict(year=slice(2280,2300))].mean('year'), 
        #                              temp_data_534.loc[dict(year=slice(2280,2300))].mean('year'), 
        #                              np.arange(-1,1.01,0.1), mpl.cm.RdBu_r, figi, 
        #                              'SSP5-3.4 - SSP1-2.6, 2280-2300')
        # figi+=1
        
        
        # Loop through models and save the values around the GWL levels rising and falling
        for thisMod in natsorted(temp_data_126.model.values):
            print(thisMod)
            # this_temp_data_126 = temp_data_126.loc[dict(model=thisMod)]
            # this_temp_data_534 = temp_data_534.loc[dict(model=thisMod)]
            
            if singleModPlot:
                # Plot temperature difference by model
                figM = basic_plotter_plusDiff(temp_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)], 
                                              temp_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)], 
                                              np.arange(-1,1.01,0.1), mpl.cm.RdBu_r, figi, 
                                              '$\Delta$tas, SSP5-3.4 - SSP1-2.6, '+thisMod)
                if figSave:
                    figM.savefig(plotOutPathPaper+'SingleMods/temp_globalChange_534-126_'+thisMod+'_'+str(targetGWL)+'.svg')
                figi+=1
    
        for thisScen in scenarios:
            print(thisScen)
            scenLab = scenLabs[thisScen]
            temp_data = xr.open_dataarray(tasDir+'MM_tas_1ens_'+thisScen+'_ext.nc')  
                
            # Trim the model list
            temp_data = temp_data.loc[dict(model=list(set(temp_data.model.values)&set(commonMods)))]
            
            if thisScen == thisScen:
                tempRng = np.arange(-1.0,1.0001,1e-2)
            elif thisScen == 'ssp119' or thisScen == 'ssp534-over':
                tempRng = np.arange(-1.0,1.001,1e-2)
            else:
                tempRng = np.arange(-1.0,1.001,1e-2)
            
           
            # Make a new dataarray for plotting
            temp_dataPlot = xr.DataArray(data=np.nan, dims=['lat','lon','model','period'],
                                          coords=[temp_data.lat, temp_data.lon, temp_data.model, ['rising','falling']])
            # temp_dataPlot = xr.DataArray(data=np.nan, dims=['lat','lon','model','period'],
            #                              coords=[temp_data.lat, temp_data.lon, validMods, ['rising','falling']])
            # Loop through models and save the values around the GWL levels rising and falling
            for thisMod in natsorted(temp_dataPlot.model.values):
                this_temp_data = temp_data.loc[dict(model=thisMod)]
                thisEqYr_r = eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)]
                upPrd = [thisEqYr_r-mdpt-1, thisEqYr_r+mdpt-1]
                valUp = this_temp_data.loc[dict(year=slice(upPrd[0], upPrd[1]))].mean('year')
                temp_dataPlot.loc[dict(model=thisMod, period = 'rising')] = valUp
                
                thisEqYr_f = eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)]
                downPrd = [thisEqYr_f-mdpt-1, thisEqYr_f+mdpt-1]
                valDown = this_temp_data.loc[dict(year=slice(downPrd[0], downPrd[1]))].mean('year')
                temp_dataPlot.loc[dict(model=thisMod, period = 'falling')] = valDown
                
                print(thisMod)
                print(float(thisEqYr_r.values))
                print(float(thisEqYr_f.values))
                print('')
                
                if singleModPlot:
                    # Plot temperature difference by model
                    if targetGWL == 'commonMin':
                        thisTtl = '$\Delta$tas at $t_{OE}$, '+scenLab #thisScen
                    elif targetGWL == 'end':
                        thisTtl = '$\Delta$tas at $t_{end}$, '+scenLab #thisScen
                    figM = difference_plotter_gwl_1mod(this_temp_data, binWidth, tempRng, mpl.cm.RdBu_r, 
                                                       thisTtl, 
                                                       figi, thisMod, False, 0.1, False, False)
                                                       
                    if figSave:
                        figM.savefig(plotOutPathPaper+'SingleMods/temp_globalChange_'+thisScen+'_'+thisMod+'_'+str(targetGWL)+'.svg')
                    figi+=1
            
                
            if GISSsquash:
                temp_dataPlot = giss_squasher(temp_dataPlot)
            
            arrFall = temp_dataPlot.loc[dict(period='falling')]
            arrRise = temp_dataPlot.loc[dict(period='rising')]
            # diffPlot = arrFall.mean('model') - arrRise.mean('model')
            
            # A check to see which models have real data
            for thisMod in arrFall.model.values:
                if not np.isnan(arrFall.loc[dict(model=thisMod)]).all():
                    print(thisMod)
            
            # fig = basic_plotter_plusDiff(arrRise, arrFall, tempRng, mpl.cm.RdBu_r, figi, 'Change in temperature at '+str(targetGWL)+' GWL, '+thisScen)
            # if figSave:
            #     fig.savefig(plotOutPathPaper+'temp_globalChange_'+thisScen+'_'+str(targetGWL)+'.svg')
            # figi+=1
            
            if targetGWL == 'commonMin':
                thisTtl = '$\Delta$tas at $t_{OE}$, '+scenLab #thisScen
            elif targetGWL == 'end':
                thisTtl = '$\Delta$tas at $t_{end}$, '+scenLab #thisScen
            fig = basic_plotter_plusDiff(arrRise, arrFall, tempRng, mpl.cm.RdBu_r, 
                                         figi, thisTtl, True, 0.7, False, False, 
                                         False, False, '$\degree$C')
            if figSave and GISSsquash:
                fig.savefig(plotOutPathPaper+'temp_globalChange_'+thisScen+'_'+str(targetGWL)+'_0.7agree_GISS1.svg')
            elif figSave:
                fig.savefig(plotOutPathPaper+'temp_globalChange_'+thisScen+'_'+str(targetGWL)+'_0.7agree.svg')
            figi+=1
            
    
    
            # # Now do GMST by model
            # # gmstAnom = xr.open_dataarray(tasDir+'gmstAnom_revem_'+thisScen+'.nc')
            # gmstAnom = xr.open_dataarray(tasDir+'MM_gmstAnom_1ens_'+thisScen+'_ext.nc')
            # gmstAnom = gmstAnom.loc[dict(model=temp_data.model)]
            # gmstAnom = gmstAnom.sortby('model')
            
            # # Remove the absolute zero values
            # gmstAnom = gmstAnom.where(gmstAnom > -50, other=np.nan)
            
            # # Change time to year if applicable
            # try:
            #     gmstAnom = gmstAnom.rename({'time':'year'})
            # except:
            #     pass
            
            # gmstAnom_ra = gmstAnom.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean()
            
            # figGMST = plt.figure(figi, figsize=(7,5))
            # ax = figGMST.add_subplot(111)
            # i=0
            # legLabs=[]
            # yPos = 6.6
            # ratesList=[]
            # for thisMod in gmstAnom.model.values:
            #     ax.plot(gmstAnom.year, gmstAnom.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=0.2)
            #     legLabs.append('_')
            #     ax.plot(gmstAnom.year, gmstAnom_ra.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=0.8)
            #     legLabs.append(thisMod)
            #     riseYr = eqYearsAll.loc[dict(period='rise',model=thisMod,scenario=thisScen)]
            #     fallYr = eqYearsAll.loc[dict(period='fall',model=thisMod,scenario=thisScen)]
            #     ax.scatter(riseYr,gmstAnom_ra.loc[dict(model=thisMod,year=riseYr)], 
            #                color=mpl.cm.Paired(i), marker='>', zorder=2.1)
            #     legLabs.append('_')
            #     ax.scatter(fallYr,gmstAnom_ra.loc[dict(model=thisMod,year=fallYr)], 
            #                color=mpl.cm.Paired(i), marker='s', zorder=2.1)
            #     legLabs.append('_')
                
            #     i+=1
                
            # ax.legend(legLabs)
            # ax.set_ylabel('GSAT anomaly (K)')
            # ax.set_title('CAUTION: anomaly is relative to piControl, not 1850-1900')
            # # ax.axis([0,500,0,7])
            # if figSave:
            #     figGMST.savefig(plotOutPathPaper+'gmstAnom_1pctCO2-cdr.svg')
            # figi+=1
            
            
            # # NZ temp
            # T_NZ = regional_avg(temp_data, 'NZ', maskNd)
    
            # fig9b = plt.figure(figi,figsize=(10,7))
            # ax = plt.subplot(111)
            # legLabs=[]
            # i=0
            # for thisMod in np.sort(T_NZ.model.values):
            #     ax.plot(T_NZ.year, T_NZ.loc[dict(model=thisMod)].rolling(year=21,center=True).mean(), color=mpl.cm.Paired(i), alpha=1.0)
            #     legLabs.append(thisMod)
            #     i+=1
            # ax.plot(T_NZ.year, T_NZ.mean('model').rolling(year=21,center=True).mean(), color='black', linewidth=2.0, alpha=1.0)
            # legLabs.append('MMM')
            # # ax.plot([0,500],[0,0],color='grey')
            # # ax.axis([0,500,0,2750])
            # ax.set_ylabel('NZ temp')
            # # ax.set_title('Cumulative FF ems (GtC), '+thisScen)
            # ax.legend(legLabs)
            # figi += 1
    
            # if figSave:
            #     fig9b.savefig(plotOutPathPaper+'temp_NZ.svg')
            
            
        # Do another version with baseline adjusted to 1850-1900
    
        gmstAnom126 = xr.open_dataarray(tasDir+'MM_gmstAnom_1ens_ssp126_ext.nc')
        gmstAnom126 = gmstAnom126.loc[dict(model=temp_data.model)]
        gmstAnom126 = gmstAnom126.sortby('model')
        
        gmstAnom534 = xr.open_dataarray(tasDir+'MM_gmstAnom_1ens_ssp534-over_ext.nc')
        gmstAnom534 = gmstAnom534.loc[dict(model=temp_data.model)]
        gmstAnom534 = gmstAnom534.sortby('model')
        
        # Remove the absolute zero values
        gmstAnom126 = gmstAnom126.where(gmstAnom126 > -50, other=np.nan)
        gmstAnom534 = gmstAnom534.where(gmstAnom534 > -50, other=np.nan)
        
        # Change time to year if applicable
        try:
            gmstAnom126 = gmstAnom126.rename({'time':'year'})
            gmstAnom534 = gmstAnom534.rename({'time':'year'})
        except:
            pass
        
        # Adjust baseline
        gmstAnom126_bl = gmstAnom126.loc[dict(year=slice(1850,1900))].mean('year')
        gmstAnom534_bl = gmstAnom534.loc[dict(year=slice(1850,1900))].mean('year')
        
        gmstAnom126 = gmstAnom126 - gmstAnom126_bl
        gmstAnom534 = gmstAnom534 - gmstAnom534_bl    
        
        gmstAnom126_ra = gmstAnom126.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        gmstAnom534_ra = gmstAnom534.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        
        # figGMST_v2 = plt.figure(figi, figsize=(7,5))
        # ax = figGMST_v2.add_subplot(111)
        # i=0
        # legLabs=[]
        # yPos = 6.6
        # ratesList=[]
        # for thisMod in gmstAnom126.model.values:
        #     ax.plot(gmstAnom126.year, gmstAnom126.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=0.2)
        #     legLabs.append('_')
        #     ax.plot(gmstAnom126.year, gmstAnom126_ra.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=0.8)
        #     legLabs.append(thisMod)
        #     riseYr = eqYearsAll.loc[dict(period='rise',model=thisMod,scenario='ssp126')]
        #     fallYr = eqYearsAll.loc[dict(period='fall',model=thisMod,scenario='ssp126')]
        #     ax.scatter(riseYr,gmstAnom126_ra.loc[dict(model=thisMod,year=riseYr)], 
        #                color=mpl.cm.Paired(i), marker='>', zorder=2.1)
        #     legLabs.append('_')
        #     ax.scatter(fallYr,gmstAnom126_ra.loc[dict(model=thisMod,year=fallYr)], 
        #                color=mpl.cm.Paired(i), marker='s', zorder=2.1)
        #     legLabs.append('_')
            
        #     i+=1
            
        # ax.legend(legLabs)
        # ax.set_ylabel('GSAT anomaly (K)')
        # ax.set_title('ssp126, 1850-1900 baseline')
        # # ax.axis([0,500,0,7])
        # if figSave:
        #     figGMST_v2.savefig(plotOutPathPaper+'gmstAnom_ssp126_bladj.svg')
        # figi+=1
        
        # figGMST_v2b = plt.figure(figi, figsize=(7,5))
        # ax = figGMST_v2b.add_subplot(111)
        # i=0
        # legLabs=[]
        # yPos = 6.6
        # ratesList=[]
        # for thisMod in gmstAnom534.model.values:
        #     ax.plot(gmstAnom534.year, gmstAnom534.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=0.2)
        #     legLabs.append('_')
        #     ax.plot(gmstAnom534.year, gmstAnom534_ra.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=0.8)
        #     legLabs.append(thisMod)
        #     riseYr = eqYearsAll.loc[dict(period='rise',model=thisMod,scenario='ssp534-over')]
        #     fallYr = eqYearsAll.loc[dict(period='fall',model=thisMod,scenario='ssp534-over')]
        #     ax.scatter(riseYr,gmstAnom534_ra.loc[dict(model=thisMod,year=riseYr)], 
        #                color=mpl.cm.Paired(i), marker='>', zorder=2.1)
        #     legLabs.append('_')
        #     ax.scatter(fallYr,gmstAnom534_ra.loc[dict(model=thisMod,year=fallYr)], 
        #                color=mpl.cm.Paired(i), marker='s', zorder=2.1)
        #     legLabs.append('_')
            
        #     i+=1
            
        # ax.legend(legLabs)
        # ax.set_ylabel('GSAT anomaly (K)')
        # ax.set_title('ssp534, 1850-1900 baseline')
        # # ax.axis([0,500,0,7])
        # if figSave:
        #     figGMST_v2b.savefig(plotOutPathPaper+'gmstAnom_ssp534_bladj.svg')
        # figi+=1
        
        
        # Compare the two in one plot
        
        # figGMST_v3 = generic_timeseries_comp_smooth(gmstAnom126_ra, gmstAnom534_ra, figi, 
        #                                      scenarios, ['blue','red'], 'GSAT anomaly (K)', 
        #                                      [1850,2300,-0.5, 4])
        # figi += 1
        
        if targetGWL == 'commonMin':
            
            eqYearsMMM_end = xr.open_dataarray(tasDir+'eqYearsAll_MMM_end_BLadj_ext.nc')
            YeqGWL_126 = eqYearsMMM_end.loc[dict(period='rise', scenario='ssp126')]
            YeqGWL_534 = eqYearsMMM_end.loc[dict(period='rise', scenario='ssp534-over')]
        
            figGMST_v3b = plt.figure(figi, figsize=(9,4))
            ax = plt.subplot(111)
            legLabs = []
        
            thisEqYr_r0 = eqYearsMMM.loc[dict(period='rise', scenario='ssp126')]
            thisEqYr_f0 = eqYearsMMM.loc[dict(period='fall', scenario='ssp126')]
            thisEqYr_r1 = eqYearsMMM.loc[dict(period='rise', scenario='ssp534-over')]
            thisEqYr_f1 = eqYearsMMM.loc[dict(period='fall', scenario='ssp534-over')]
        
            ax.plot([1850,2300],[0,0],color='grey', linewidth=0.5)
            legLabs.append('_')
            ax.plot([1850,2300],[1,1],color='grey', linewidth=0.5)
            legLabs.append('_')
            ax.plot([1850,2300],[2,2],color='grey', linewidth=0.5)
            legLabs.append('_')
            ax.plot([1850,2300],[3,3],color='grey', linewidth=0.5)
            legLabs.append('_')
            ax.fill_between(gmstAnom126_ra.year, gmstAnom126_ra.mean('model')-gmstAnom126_ra.std('model'),
                            gmstAnom126_ra.mean('model')+gmstAnom126_ra.std('model'), color='blue', alpha=0.2)
            ax.plot(gmstAnom126.year, gmstAnom126.mean('model'), color='blue', alpha=0.5)
            ax.plot(gmstAnom126_ra.year, gmstAnom126_ra.mean('model'), color='blue', linewidth=2)
            ax.scatter(thisEqYr_r0,gmstAnom126_ra.mean('model').loc[dict(year=thisEqYr_r0)], marker='>', color='darkblue', zorder=2.1, s=100)
            ax.scatter(thisEqYr_f0,gmstAnom126_ra.mean('model').loc[dict(year=thisEqYr_f0)], marker='s', color='darkblue', zorder=2.1, s=100)
            # ax.scatter(gmstAnom126_ra.mean('model').idxmax('year'),gmstAnom126_ra.mean('model').max('year'), 
            #            marker='^', color='darkblue', zorder=2.1)
            ax.scatter(Yend_ra,gmstAnom126_ra.mean('model').loc[dict(year=Yend_ra)], marker='x', color='darkblue', zorder=2.1, s=100)#, sizes=[50])
            ax.scatter(YeqGWL_126,gmstAnom126_ra.mean('model').loc[dict(year=YeqGWL_126)], marker='+', color='darkblue', zorder=2.1, s=120)#, sizes=[50])        
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('SSP1-2.6')
            legLabs.append('_')
            legLabs.append('_')
            # legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            ax.text(1865,3.5,r"$\blacktriangleright$  Overshoot start, $t_{OS}$")
            # ax.text(1865,3.25,r" $\blacktriangle$  Peak temperature, $t_{peak}$")
            ax.text(1865,3.1,r"$\blacksquare$ Overshoot end, $t_{OE}$")
            ax.text(1865,2.7,r"$\times$  2280-2300, $t_{end}$")
            ax.text(1865,2.3,r"+   $t_{eqGWL}$")
            
            ax.scatter(1850,gmstAnom126_ra.mean('model').loc[dict(year=thisEqYr_r0)], marker='_', color='grey', zorder=2.1, s=100)
            legLabs.append('_')
            ax.text(1855,gmstAnom126_ra.mean('model').loc[dict(year=thisEqYr_r0)]-0.1,'$T_{minOS}$', color='grey')
            
            ax.fill_between(gmstAnom534_ra.year, gmstAnom534_ra.mean('model')-gmstAnom534_ra.std('model'),
                            gmstAnom534_ra.mean('model')+gmstAnom534_ra.std('model'), color='red', alpha=0.2)
            ax.plot(gmstAnom534.year, gmstAnom534.mean('model'), color='red', alpha=0.5)
            ax.plot(gmstAnom534_ra.year, gmstAnom534_ra.mean('model'), color='red', linewidth=2)
            ax.scatter(thisEqYr_r1,gmstAnom534_ra.mean('model').loc[dict(year=thisEqYr_r1)], marker='>', color='darkred', zorder=2.1, s=100)#
            ax.scatter(thisEqYr_f1,gmstAnom534_ra.mean('model').loc[dict(year=thisEqYr_f1)], marker='s', color='darkred', zorder=2.1, s=100)#
            # ax.scatter(gmstAnom534_ra.mean('model').idxmax('year'),gmstAnom534_ra.mean('model').max('year'), 
            #            marker='^', color='darkred', zorder=2.1)
            ax.scatter(Yend_ra,gmstAnom534_ra.mean('model').loc[dict(year=Yend_ra)], marker='x', color='darkred', zorder=2.1, s=100)#, sizes=[50])
            ax.scatter(YeqGWL_534,gmstAnom534_ra.mean('model').loc[dict(year=YeqGWL_534)], marker='+', color='darkred', zorder=2.1, s=120)#, sizes=[50])     
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('SSP5-3.4')
            legLabs.append('_')
            legLabs.append('_')
            # legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            
            ax.set_ylabel('GSAT anomaly (K)')
            ax.legend(legLabs, loc='upper right')
            ax.axis([1850,2300,-0.3, 3.7])
            
            if figSave:
                figGMST_v3b.savefig(plotOutPathPaper+'GSATanom_534-126_timeseries.svg')
            figi+=1
           
        
        # # Regional-average temps
        # # Store the regional-average tasmax values for plotting
        # labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
        #           'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        # tas_regArr = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
        #                           coords=[scenarios, commonMods, labels, np.arange(2015,2301)])
        # for thisScen in scenarios:
        #     tasArr_orig = xr.open_dataarray(tasDir+'MM_tas_1ens_'+thisScen+'_ext.nc') 
        #     tasArr_orig = tasArr_orig.loc[dict(model=list(set(tasArr_orig.model.values)&set(commonMods)))]
            
        #     # Regrid to lower resolution
        #     ds_in = tasArr_orig.to_dataset(name='tas')
        #     regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
        #     regridder  # print basic regridder information.
        #     tasArr = regridder(tasArr_orig)    
            
        #     # "Continent"-average tas
        #     tas_NAme = regional_avg(tasArr, '', maskNAme)
        #     tas_SAme = regional_avg(tasArr, '', maskSAme)
        #     tas_NAfM = regional_avg(tasArr, '', maskNAfM)
        #     tas_SAfr = regional_avg(tasArr, '', maskSAfr)
        #     tas_Euro = regional_avg(tasArr, '', maskEuro)
        #     tas_CNEA = regional_avg(tasArr, '', maskCNEA)
        #     tas_SSEA = regional_avg(tasArr, '', maskSSEA)
        #     tas_Aust = regional_avg(tasArr, '', maskAust)
            
        #     # Combine into single datasets
        #     labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
        #               'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
    
        #     tas_reg_all = xr.concat([tas_NAme, tas_SAme, tas_NAfM, tas_SAfr,
        #                              tas_Euro, tas_CNEA, tas_SSEA, tas_Aust],
        #                              'region')
        #     tas_reg_all = tas_reg_all.assign_coords({'region':labels})
            
        #     tas_regArr.loc[dict(scenario=thisScen)] = tas_reg_all.loc[dict(year=slice(2015,2300))].transpose('model','region','year')
            
        # # Now do by region (in C, not K)
        # for thisReg in tas_regArr.region.values:
        #     print(thisReg)
        #     figtasTS = generic_timeseries_comp_smooth(tas_regArr.loc[dict(scenario='ssp126', region=thisReg)]+K2C, 
        #                                           tas_regArr.loc[dict(scenario='ssp534-over', region=thisReg)]+K2C, 
        #                                           figi, scenarios, ['blue','red'], 
        #                                           thisReg+' - average tas', [0,0])
        #     figi+=1
    
        # # Timeseries of gsat
        # figGSAT_TS = generic_timeseries_comp_smooth(gmstAnom126, gmstAnom534, figi, scenarios, 
        #                                   ['blue','red'], 'GSAT anomaly ($\degree$ C)', [1985,2300,-0.5,3.5])
        # figi += 1
        
        
        # Run some comparisons on 126 and 534 to see where they're significantly different
        # Question is, do we take model uncertainty into account or not? We did for the winds paper. 
        # i.e. do we compare populations of time periods or models for each point in time?
        # Also, over what spatial dimension do we aggregate data? Globally? Regionally?
        # Probably both, seeing as the paper is about regions. 
        # So we essentially want to replicate the tests done for daily temps between OSs/OSe but on annual values between scenarios?
        # Let's give it a go.
    
        # # KS test by region by model
        # statMaskAll = xr.DataArray(data=np.nan, dims=['model','lat','lon','region'],
        #                            coords=[tas_regArr.model.values, lat, lon, tas_regArr.region.values])
                
        # for thisMod in tas_regArr.model.values:
        #     print(thisMod)
        #     statMask, plotThisMod = significance_tester_1mod(tas_regArr.loc[dict(model=thisMod)], tHold)
        #     statMaskAll.loc[dict(model=thisMod)] = statMask
        #     if plotThisMod:
        #         times = eqYearsAll.loc[dict(scenario=thisScen, model=thisMod)]
        #         testFig = dist_plotter_1mod(tas_regArr.loc[dict(model=thisMod)], [int(times.values[0]),int(times.values[1])], 
        #                                     thisReg, thisMod+', '+thisScen, True)
                
            
        # theseLevs = np.arange(-1*len(tas_regArr.model.values)-0.5,len(tas_regArr.model.values)+0.51,1)
        # theseLabs = ['All models significantly cooler', 'Not significantly different', 'All models significantly warmer']
        # testFig = globe_plotter(statMaskAll.sum('model'), thisScen, 'by model', theseLevs, theseLabs)
        # testFig.savefig(plotOutPathPaper+'tas_'+targetGWL+'_glob_'+thisScen+'_byModel.svg')
        # print('')
        
        
        
        
        
    
    # AMOC
    
    if 'amoc' in plotVars:
        print('amoc')
        
        # Open and pre-process piC AMOC
        piCamoc = xr.open_dataarray(amocDir+'MM_amoc_piControl.nc')
        piCamoc = piCamoc.loc[dict(model=list(set(piCamoc.model.values)&set(commonMods)))]
        piCamoc = piCamoc.rename({'time':'year'})   
    
        for thisScen in scenarios:
            print(thisScen)
            thisAmoc = xr.open_dataarray(amocDir+'MM_amoc_'+thisScen+'_ext.nc')
            
            # Trim the model list
            print(thisAmoc.model.values)
            thisAmoc = thisAmoc.loc[dict(model=list(set(thisAmoc.model.values)&set(commonMods)))]
            print(thisAmoc.model.values)
            # for thisMod in thisAmoc.model.values:
            #     print(eqYearsAll.loc[dict(period='rise', model=thisMod, scenario=thisScen)])
            
            thisAmoc = thisAmoc.rename({'time':'year'})   
        
            # Yend_ra = Yend+1-mdpt # last year of the rolling average data
            
            figAmoc = amoc_timeseries(thisAmoc, [1985,2300,0,3.5e10], '', [0,5e9,1e10,1.5e10,2e10,2.5e10,3e10,3.5e10])
            if figSave:
                figAmoc.savefig(plotOutPathPaper+'AMOC_index_'+thisScen+'.svg', dpi=150)
            figi+=1
            
            # Do another version where all the values are change relative to piC
            thisAmoc_rel = thisAmoc - piCamoc.mean('year')
            
            figAmoc3 = amoc_timeseries(thisAmoc_rel, [1985,2300,-14.5e9,10e9], 'Change in ')
            if figSave:
                figAmoc3.savefig(plotOutPathPaper+'AMOC_index_rel_'+thisScen+'_'+str(targetGWL)+'.svg', dpi=150)
            figi+=1
                
                
            # figAmoc2a = lead_lag_plot(SNarr, thisAmoc, 'EURA', 'AMOC strength (kg s$^{-1}$)', figi, [], '', maskEURA, False)
            # if figSave:
            #     figAmoc2a.savefig(plotOutPathPaper+'amoc-EURA_leadLag_all_'+thisScen+'.svg')
            # figi+=1
            
            # figAmoc2b = model_scatter_delSN(SNarr, thisAmoc, 'EURA', binWidth, 'AMOC strength (kg s$^{-1}$)', figi, [], '', maskEURA, False)
            # if figSave:
            #     figAmoc2b.savefig(plotOutPathPaper+'amoc-EURA_modelScatter_'+thisScen+'.svg')
            # figi+=1     
            print('')
            
        amocArr_126 = xr.open_dataarray(amocDir+'MM_amoc_ssp126_ext.nc')
        amocArr_126 = amocArr_126.rename({'time':'year'})
        amocArr_534 = xr.open_dataarray(amocDir+'MM_amoc_ssp534-over_ext.nc')
        amocArr_534 = amocArr_534.rename({'time':'year'})
        figAMOCcomp = amoc_timeseries_comp_smooth(amocArr_126, amocArr_534, ['SSP1-2.6','SSP5-3.4-OS'], ['blue','red']) 
        figi+=1
        
        # Another version with the relative change
        amocArr_126_rel = amocArr_126 - piCamoc.mean('year')
        amocArr_534_rel = amocArr_534 - piCamoc.mean('year')
        
        figAMOCcomp = amoc_timeseries_comp_smooth(amocArr_126_rel, amocArr_534_rel, ['SSP1-2.6','SSP5-3.4-OS'], 
                                           ['blue','red'], [1985,2300,-13.5e9,9e9], 'Change in ')
        if figSave:
            figAMOCcomp.savefig(plotOutPathPaper+'AMOC_index_rel_534-126_'+str(targetGWL)+'.svg', dpi=150)
        figi+=1
        
        # Try this again while excluding CESM2-WACCM. Do we still get the same result?
        modsTrim=list(amocArr_126_rel.model.values)
        modsTrim.remove('CESM2-WACCM')
        figAMOCcomp = amoc_timeseries_comp_smooth(amocArr_126_rel.loc[dict(model=modsTrim)], 
                                                  amocArr_534_rel.loc[dict(model=modsTrim)],
                                                  ['SSP1-2.6','SSP5-3.4-OS'], ['blue','red'], 
                                                  [1985,2300,-13.5e9,9e9], 'Change in ')
        
        # Print difference in AMOC strength
        amocArr_126_ra = amocArr_126.loc[dict(model=list(set(amocArr_126.model.values)&set(commonMods)))]
        amocArr_126_ra = amocArr_126_ra.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        amocArr_534_ra = amocArr_534.loc[dict(model=list(set(amocArr_534.model.values)&set(commonMods)))]
        amocArr_534_ra = amocArr_534_ra.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        
        print(targetGWL)
        for thisMod in np.sort(amocArr_126_ra.model.values):
            print(thisMod)
            thisEqYr = eqYearsAll.loc[dict(period='fall',model=thisMod)]
            val126 = amocArr_126_ra.loc[dict(model=thisMod, year=thisEqYr.loc[dict(scenario='ssp126')])]
            val534 = amocArr_534_ra.loc[dict(model=thisMod, year=thisEqYr.loc[dict(scenario='ssp534-over')])]
            thisDiff = val534 - val126
            print(float(thisDiff))
            print('')
            
               
        # allDiffs = []
        amocArr_OS = xr.DataArray(data=np.nan, dims=['period','scenario','model'],
                                coords=[['rise','fall'],scenarios,amocArr_126_ra.model.values])
        
        
        print(targetGWL)
        for thisMod in np.sort(amocArr_126_ra.model.values):
            print(thisMod)
            thisEqYr_r = eqYearsAll.loc[dict(period='rise',model=thisMod)]
            thisEqYr_f = eqYearsAll.loc[dict(period='fall',model=thisMod)]
            val126_r = amocArr_126_ra.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp126')])]
            val126_f = amocArr_126_ra.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp126')])]
            amocArr_OS.loc[dict(period='rise',scenario='ssp126',model=thisMod)] = val126_r
            amocArr_OS.loc[dict(period='fall',scenario='ssp126',model=thisMod)] = val126_f
            val534_r = amocArr_534_ra.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp534-over')])]
            val534_f = amocArr_534_ra.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp534-over')])]
            amocArr_OS.loc[dict(period='rise',scenario='ssp534-over',model=thisMod)] = val534_r
            amocArr_OS.loc[dict(period='fall',scenario='ssp534-over',model=thisMod)] = val534_f
            print('')
        
        print(targetGWL)
        print('126 delta')
        del126 = amocArr_OS.loc[dict(period='fall',scenario='ssp126')]-amocArr_OS.loc[dict(period='rise',scenario='ssp126')]
        print(float(del126.mean('model')))
        print(float(del126.std('model')))
        print('')
        print('534 delta')
        del534 = amocArr_OS.loc[dict(period='fall',scenario='ssp534-over')]-amocArr_OS.loc[dict(period='rise',scenario='ssp534-over')]
        print(float(del534.mean('model')))
        print(float(del534.std('model')))
        print('')
        print('534  - 126')
        diffScen = amocArr_OS.loc[dict(period='fall',scenario='ssp534-over')]-amocArr_OS.loc[dict(period='fall',scenario='ssp126')]
        print(float(diffScen.mean('model')))
        print(float(diffScen.std('model')))
        print('')
        print('')
        
        amocArr_del = (amocArr_OS.loc[dict(period='fall')] - amocArr_OS.loc[dict(period='rise')]) / amocArr_OS.loc[dict(period='rise')]
            
        amocArr_del.to_netcdf(amocDir+'amocArr_del.nc')
        
        
    
    # Sea ice
    if 'siconc' in plotVars:
        print('siconc')
    
        siconcArr_126 = xr.open_dataarray(siDir+'siData_1ens_ssp126_ext.nc')
        siconcArr_534 = xr.open_dataarray(siDir+'siData_1ens_ssp534-over_ext.nc')
        
        # Trim the model list
        siconcArr_126 = siconcArr_126.loc[dict(model=list(set(siconcArr_126.model.values)&set(commonMods)))]
        siconcArr_534 = siconcArr_534.loc[dict(model=list(set(siconcArr_534.model.values)&set(commonMods)))]
        
        # Mask for the S Pacific basin
        # Define regions that break up by oceans
        # SAtl = np.array([[-68, -90], [20, -90], [20, 0], [-68, 0]])
        # SInd = np.array([[20, -90], [147, -90], [147, 0], [20, 0]])
        NAtl = np.array([[280, 0], [360, 0], [360, 90], [280, 90]])
        SPac = np.array([[147, -90], [292, -90], [292, 0], [147, 0]])
        # SPac2 = np.array([[-180, -90], [-68, -90], [-68, 0], [-180, 0]])
        # names = ['South Indian','South Pacific']
        # abbrevs = ['SIND','SPAC']
        names = ['North Atlantic','South Pacific']
        abbrevs = ['NATL','SPAC']
        mySHregs = regionmask.Regions([NAtl,SPac], names=names, abbrevs=abbrevs)
        # ax=mySHregs.plot(projection=ccrs.Robinson(central_longitude=180),label="abbrev")
        # ax.set_extent([0, 360, -90, 90], crs=ccrs.PlateCarree())
        myOceanMask = mySHregs.mask(lon,lat,wrap_lon=False)
        NAtlMask = myOceanMask.where(myOceanMask==0.0, other=1.0)
        NAtlMask = np.abs(NAtlMask-1)
        SPacMask = myOceanMask.where(myOceanMask==1.0, other=0.0)
        
        # Define regions that break up the southern ocean and Antarctica
        SInd = np.array([[20, -90], [147, -90], [147, -58], [20, -58]])
        SAtl1 = np.array([[-68, -58], [20, -58], [20, -90], [-68, -90]])
        # SAtl2 = np.array([[0, -58], [20, -58], [20, -90], [0, -90]])
        SPac2 = np.array([[147, -90], [292, -90], [292, -58], [147, -58]])
        names = ['South Indian', 'South Atlantic 1','South Pacific']
        abbrevs = ['SIND','SATL1','SPAC']
        mySHregs2 = regionmask.Regions([SInd,SAtl1,SPac2], names=names, abbrevs=abbrevs)
        myOceanMask2 = mySHregs.mask(lon,lat,wrap_lon=False)
        SIndMask = myOceanMask2.where(myOceanMask2==0.0, other=1.0)
        SIndMask = np.abs(SIndMask-1)
        SAtlMask1 = myOceanMask2.where(myOceanMask2==1.0, other=0.0)
        SAtlMask2 = myOceanMask2.where(myOceanMask2==2.0, other=0.0)
        SAtlMask = SAtlMask1 + SAtlMask2
        SAtlMask = SAtlMask.where(SAtlMask==0.0, other=1.0)
        SPacMask2 = myOceanMask2.where(myOceanMask2==3.0, other=0.0)
        SPacMask2 = SPacMask2.where(SPacMask2==0.0, other=1.0)
        MaskAll = SIndMask+SAtlMask+SPacMask2
    
    
        # Lead-lag plots
        for thisScen in scenarios:
            if thisScen == 'ssp126':
                SNarr = SNarr_126.loc[dict(year=slice(2015,2300))]
                siconcArr = siconcArr_126
            elif thisScen == 'ssp534-over':
                SNarr = SNarr_534.loc[dict(year=slice(2015,2300))]
                siconcArr = siconcArr_534
            # Lead-lag plots
            fig6a = lead_lag_plot_SSP(SNarr, siconcArr, 'EURA', 'NH siconc, %', figi, [], 'NH', maskEURA, True)
            if figSave:
                fig6a.savefig(plotOutPathPaper+'siconc_NH-EURA_leadLag_all_'+str(targetGWL)+'_'+thisScen+'.svg')
            figi+=1 
            fig6b = lead_lag_plot_SSP(SNarr, siconcArr, 'EURA', 'N Atlantic siconc, %', figi, [], 'NATL', maskEURA, True)
            if figSave:
                fig6b.savefig(plotOutPathPaper+'siconc_NAtl-EURA_leadLag_all_'+str(targetGWL)+'_'+thisScen+'.svg')
            figi+=1 
        
            fig9a = lead_lag_plot_SSP(SNarr, siconcArr, 'WAN', 'SH siconc, %', figi, [], 'SH')
            if figSave:
                fig9a.savefig(plotOutPathPaper+'siconc_SH-WAN_leadLag_all_'+str(targetGWL)+'_'+thisScen+'.svg')
            figi+=1
            fig9b = lead_lag_plot_SSP(SNarr, siconcArr, 'WAN', 'S Pacific siconc, %', figi, 
                                  [], 'SPAC', maskNd, True, False)
            if figSave:
                fig9b.savefig(plotOutPathPaper+'siconc_SPac-WAN_leadLag_all_'+str(targetGWL)+'_'+thisScen+'.svg')
            figi+=1
        
        # # Model scatter plots
        # fig10a = model_scatter_delSN(SNarr, siconcArr, 'EURA', binWidth, 'NH sea ice conc, %', figi, ['NorESM2-LM','CESM2'], 'NH', maskEURA, True)
        # # if figSave:
        #     # fig10a.savefig(plotOutPathPaper+'modelScatter_dem-siconc_WCE_'+str(targetGWL)+'.svg')
        # figi+=1
    
        # fig10a = model_scatter_delSN(SNarr, siconcArr, 'WAN', binWidth, 'SH sea ice conc, %', figi, ['NorESM2-LM','CESM2'], 'SH')
        # # if figSave:
        #     # fig10a.savefig(plotOutPathPaper+'modelScatter_dem-siconc_WAN_'+str(targetGWL)+'.svg')
        # figi+=1
        # fig10a = model_scatter_delSN(SNarr, siconcArr, 'WAN', binWidth, 'S Pacific sea ice conc, %', figi, ['NorESM2-LM','CESM2'], 'SPAC')
        # # if figSave:
        #     # fig10a.savefig(plotOutPathPaper+'modelScatter_dem-siconcSPac_WAN_'+str(targetGWL)+'.svg')
        figi+=1 
        time.sleep(1)
        figi+=1 
        
        # Global difference plots
        figSI16 = seaiceplotter_gwl(siconcArr_126,siconcArr_534,'NH',figi,binWidth,
                                    mpl.cm.seismic_r,np.arange(-20,20.001), False, 
                                    0.666, [], False, False, True)
        if figSave:
            figSI16.savefig(plotOutPathPaper+'siconc_diff_GWL_NH_534-126.svg')
        figi+=1
        figSI16b = seaiceplotter_gwl(siconcArr_126,siconcArr_534,'NH',figi,binWidth,
                                    mpl.cm.seismic_r,np.arange(-20,20.001), True, 
                                    0.666, [], False, False, True)
        if figSave:
            figSI16b.savefig(plotOutPathPaper+'siconc_diff_GWL_NH_534-126_0.66agree.svg')
        figi+=1
        figSI17 = seaiceplotter_gwl(siconcArr_126,siconcArr_534,'SH',figi,binWidth,
                                    mpl.cm.seismic_r,np.arange(-20,20.001), False, 
                                    0.666, [], True, True, True)
        if figSave:
            figSI17.savefig(plotOutPathPaper+'siconc_diff_GWL_SH_534-126.svg')
        figi+=1
        figSI17b = seaiceplotter_gwl(siconcArr_126,siconcArr_534,'SH',figi,binWidth,
                                    mpl.cm.seismic_r,np.arange(-20,20.001), True, 
                                    0.666, [], False, True, True)
        if figSave:
            figSI17b.savefig(plotOutPathPaper+'siconc_diff_GWL_SH_534-126_0.66agree.svg')
        figi+=1
        
        for thisMod in commonMods:
            print(thisMod)
            try:
                fig = seaiceplotter_gwl_1mod_compScen(siconcArr_126.loc[dict(model=thisMod)],
                                                      siconcArr_534.loc[dict(model=thisMod)], 
                                                      thisMod, 'SH', figi, 21, mpl.cm.seismic_r, np.arange(-20,21))
                figi+=1
            except:
                print('No data for this model')
    
    
    # CRE
    if 'cre' in plotVars:
        print('cre')
    
        for thisScen in scenarios:
            if thisScen == '1pctCO2':
                suffix = '-cdr'
            else:
                suffix = '_ext'
            
            # Load data
            rlut = xr.open_dataarray(creDir+'MM_rad_rlut_'+thisScen+suffix+'.nc')
            rsut = xr.open_dataarray(creDir+'MM_rad_rsut_'+thisScen+suffix+'.nc')
            rlutcs = xr.open_dataarray(creDir+'MM_rad_rlutcs_'+thisScen+suffix+'.nc')
            rsutcs = xr.open_dataarray(creDir+'MM_rad_rsutcs_'+thisScen+suffix+'.nc')
            
            # Calculate CRE
            rlce = rlutcs-rlut
            rsce = rsutcs-rsut
            cre_net = rlce + rsce
            
            # Trim the model list
            rlce = rlce.loc[dict(model=list(set(rlce.model.values)&set(commonMods)))]
            rsce = rsce.loc[dict(model=list(set(rsce.model.values)&set(commonMods)))]
            cre_net = cre_net.loc[dict(model=list(set(cre_net.model.values)&set(commonMods)))]
            
            # Figures
            
            if thisScen == '1pctCO2':
                # Lead-lag plots
                fig6a = lead_lag_plot(SNarr, rlce, 'EURA', 'LW CRE (Wm$^{-2}$)', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig6a.savefig(plotOutPathPaper+'cre_LW-EURA_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                fig6b = lead_lag_plot(SNarr, rsce, 'EURA', 'SW CRE (Wm$^{-2}$)', figi, [], '', maskEURA, True)
                if figSave:
                    fig6b.savefig(plotOutPathPaper+'cre_SW-EURA_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                fig6c = lead_lag_plot(SNarr, cre_net, 'EURA', 'Net CRE (Wm$^{-2}$)', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig6c.savefig(plotOutPathPaper+'cre_net-EURA_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                            
                fig9a = lead_lag_plot(SNarr, rlce, 'WAN', 'LW CRE (Wm$^{-2}$)', figi, ['UKESM1-0-LL'])
                if figSave:
                    fig9a.savefig(plotOutPathPaper+'cre_LW-WAN_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                fig9b = lead_lag_plot(SNarr, rsce, 'WAN', 'SW CRE (Wm$^{-2}$)', figi)
                if figSave:
                    fig9b.savefig(plotOutPathPaper+'cre_SW-WAN_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                fig9c = lead_lag_plot(SNarr, cre_net, 'WAN', 'Net CRE (Wm$^{-2}$)', figi, 
                                      ['UKESM1-0-LL'], '', maskNd, True, False)
                if figSave:
                    fig9c.savefig(plotOutPathPaper+'cre_net-WAN_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                
                # Model scatter plots
                fig10a = model_scatter_delSN(SNarr, rlce, 'EURA', binWidth, 'LW CRE (Wm$^{-2}$)', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig10a.savefig(plotOutPathPaper+'cre_scatter_LW-EURA_'+str(targetGWL)+'.svg')
                figi+=1
                fig10b = model_scatter_delSN(SNarr, rsce, 'EURA', binWidth, 'SW CRE (Wm$^{-2}$)', figi, [], '', maskEURA, True)
                if figSave:
                    fig10b.savefig(plotOutPathPaper+'cre_scatter_SW-EURA_'+str(targetGWL)+'.svg')
                figi+=1
                fig10c = model_scatter_delSN(SNarr, cre_net, 'EURA', binWidth, 'Net CRE (Wm$^{-2}$)', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig10c.savefig(plotOutPathPaper+'cre_scatter_net-EURA_'+str(targetGWL)+'.svg')
                figi+=1
                
                fig10a = model_scatter_delSN(SNarr, rlce, 'WAN', binWidth, 'LW CRE (Wm$^{-2}$)', figi, ['UKESM1-0-LL'])
                if figSave:
                    fig10a.savefig(plotOutPathPaper+'cre_scatter_LW-WAN_'+str(targetGWL)+'.svg')
                figi+=1
                fig10b = model_scatter_delSN(SNarr, rsce, 'WAN', binWidth, 'SW CRE (Wm$^{-2}$)', figi)
                if figSave:
                    fig10b.savefig(plotOutPathPaper+'cre_scatter_SW-WAN_'+str(targetGWL)+'.svg')
                figi+=1
                fig10c = model_scatter_delSN(SNarr, cre_net, 'WAN', binWidth, 'Net CRE (Wm$^{-2}$)', figi, ['UKESM1-0-LL'])
                if figSave:
                    fig10c.savefig(plotOutPathPaper+'cre_scatter_net-WAN_'+str(targetGWL)+'.svg')
                figi+=1
                time.sleep(1)
                figi+=1
            
            # Global difference plots
            fig13 = difference_plotter_gwl(rlce, binWidth, np.arange(-5,5.001), mpl.cm.PRGn, 'MMM change in LW CRE at '+str(targetGWL), 
                                           figi, False, 0.1, False, 0.7, thisScen, False, False, [], False, False, False, True)
            if figSave:
                fig13.savefig(plotOutPathPaper+'cre_global-GWL_LW_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            fig14 = difference_plotter_gwl(rsce, binWidth, np.arange(-5,5.001), mpl.cm.PRGn, 'MMM change in SW CRE at '+str(targetGWL), 
                                           figi, False, 0.1, False, 0.7, thisScen, False, False, [], False, False, False, True)
            if figSave:
                fig14.savefig(plotOutPathPaper+'cre_global-GWL_SW_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            fig15 = difference_plotter_gwl(cre_net, binWidth, np.arange(-5,5.001), mpl.cm.PRGn, 'MMM change in Net CRE at '+str(targetGWL), 
                                           figi, False, 0.1, False, 0.7, thisScen, False, False)
            if figSave:
                fig15.savefig(plotOutPathPaper+'cre_global-GWL_net_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            fig13b = difference_plotter_gwl(rlce, binWidth, np.arange(-5,5.001), mpl.cm.PRGn, 'MMM change in LW CRE at '+str(targetGWL), figi, False, 0.1, True, 0.67, thisScen, False, False)
            if figSave:
                fig13b.savefig(plotOutPathPaper+'cre_global-GWL_LW_0.67agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            fig14b = difference_plotter_gwl(rsce, binWidth, np.arange(-5,5.001), mpl.cm.PRGn, 'MMM change in SW CRE at '+str(targetGWL), figi, False, 0.1, True, 0.67, thisScen, False, False)
            if figSave:
                fig14b.savefig(plotOutPathPaper+'cre_global-GWL_SW_0.67agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            fig15b = difference_plotter_gwl(cre_net, binWidth, np.arange(-5,5.001), 
                                            mpl.cm.PRGn, 'MMM change in Net CRE at '+str(targetGWL), 
                                            figi, False, 0.1, True, 0.67, thisScen, 
                                            False, False, [], False, False, True)
            if figSave:
                fig15b.savefig(plotOutPathPaper+'cre_global-GWL_net_0.67agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            # Now, just FYI, each model individually
            if singleModPlot:
                for thisMod in np.sort(cre_net.model.values):
                    fig16 = difference_plotter_gwl_1mod(cre_net.loc[dict(model=thisMod)], binWidth, np.arange(-5,5.001), mpl.cm.PRGn, 'Change in Net CRE at '+str(targetGWL), figi, thisMod)
                    figi+=1
                    if figSave:
                        fig16.savefig(plotOutPathPaper+'SingleMods/cre_global-GWL_net_'+thisMod+'_'+thisScen+'_'+str(targetGWL)+'.svg')
    
    
    # Aerosols 
    if 'od550' in plotVars:
        print('od550')
    
            
        aer_data_126 = xr.open_dataarray(aerDir+'aerData_1ens_ssp126_ext.nc')    
        aer_data_534 = xr.open_dataarray(aerDir+'aerData_1ens_ssp534-over_ext.nc')    
        # Trim the model list
        mods126 = modCheck(aer_data_126)
        mods534 = modCheck(aer_data_534)
        modListAer = natsorted(list(set(mods126) & set(mods534) & set(commonMods)))
        
        aer_data_126 = aer_data_126.loc[dict(model=modListAer)]
        aer_data_534 = aer_data_534.loc[dict(model=modListAer)]
        
        for thisScen in scenarios:
            # Load data 
            # aerArr0 = xr.open_dataarray(aerDir+'aerData_1ens_1pctCO2.nc')
            # aerArr1 = xr.open_dataarray(aerDir+'aerData_1ens_1pctCO2-cdr.nc')
            # aerArr = xr.concat([aerArr0,aerArr1],'year')
            # aerArr = xr.open_dataarray(aerDir+'aerData_1ens_'+thisScen+'_ext.nc')       
            
            if thisScen == 'ssp126':
                aerArr = aer_data_126
            elif thisScen == 'ssp534-over':
                aerArr = aer_data_534
            else:
                aerArr = 'Error'
            
            # Custom colourmap for aerosol plots
            from matplotlib.colors import ListedColormap, LinearSegmentedColormap
            palette = ['darkturquoise','lightgrey','salmon']
            palette = ['lightskyblue','white','peru']
            palette = ['mediumblue','white','saddlebrown']
            # cmp = ListedColormap([palette[0],palette[1],palette[2]])
            cmp = LinearSegmentedColormap.from_list("mycmap", palette)
        
            # figAer = difference_plotter_gwl(aerArr, binWidth, np.arange(-0.025,0.025001,1e-5), cmp, 'MMM od550 difference at '+str(targetGWL), figi, False, 0.1, False, 0.7, thisScen)
            # if figSave:
            #     figAer.savefig(plotOutPathPaper+'od550_global_GWL_'+thisScen+'_'+str(targetGWL)+'.svg')
            # figi+=1
            # figAer = difference_plotter_gwl(aerArr, binWidth, np.arange(-0.1,0.10001,1e-5), cmp, 'MMM od550 difference at '+str(targetGWL), figi, False, 0.1, False, 0.7, thisScen)
            # if figSave:
            #     figAer.savefig(plotOutPathPaper+'od550_global_GWL_'+thisScen+'_b_'+str(targetGWL)+'.svg')
            # figi+=1
        
            figAerb = difference_plotter_gwl(aerArr, binWidth, np.arange(-0.25,0.25001,0.001), 
                                             cmp, '$\Delta$od550 at '+GWL_label, 
                                             figi, False, 0.1, True, 0.7, thisScen, 
                                             False, False, [], False, False, False, 
                                             False, 'AOD', True)
            if figSave:
                figAerb.savefig(plotOutPathPaper+'od550_global_'+thisScen+'_0.7agree_'+str(targetGWL)+'.svg')
            figi+=1
            
            # figAerc = difference_plotter_gwl(aerArr, binWidth, np.arange(-20,20.1,1), cmp, 'MMM od550 difference at '+str(targetGWL), figi, False, 0.1, True, 0.7, thisScen, False, True)
            # if figSave:
            #     figAerc.savefig(plotOutPathPaper+'od550_global_GWL_'+thisScen+'_percent_0.7agree_'+str(targetGWL)+'.svg')
            # figi+=1
        
        # aer_data_126 = aer_data_126.loc[dict(model=list(set(aer_data_126.model.values)&set(commonMods)&set(aer_data_534.model.values)))]
        # aer_data_534 = aer_data_534.loc[dict(model=list(set(aer_data_534.model.values)&set(commonMods)&set(aer_data_126.model.values)))]
        
        # modListAer = np.sort(aer_data_126.model.values)
        
        # Load the years of equal GWL and then save the temps in a new dataarray
        aer_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,modListAer,aer_data_126.lat, aer_data_126.lon])
        for thisMod in modListAer:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            this_data_126 = aer_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            this_data_534 = aer_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            aer_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = this_data_126
            aer_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = this_data_534
            
        
        # Do the same for the rising period
        aer_data_eqGWL_r = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,modListAer,aer_data_126.lat, aer_data_126.lon])
        for thisMod in modListAer:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_r_126 = int(compPeriods.loc[dict(scenario='ssp126',period='rise')])
            Yr_r_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='rise')])
            
            this_data_126 = aer_data_126.loc[dict(model=thisMod,year=slice(Yr_r_126-(binWidth-1)/2,Yr_r_126+(binWidth-1)/2))].mean('year')
            this_data_534 = aer_data_534.loc[dict(model=thisMod,year=slice(Yr_r_534-(binWidth-1)/2,Yr_r_534+(binWidth-1)/2))].mean('year')
            
            aer_data_eqGWL_r.loc[dict(scenario='ssp126', model=thisMod)] = this_data_126
            aer_data_eqGWL_r.loc[dict(scenario='ssp534-over', model=thisMod)] = this_data_534
        
    
        # Plot the difference between the two scenarios at the rising leg
        figAerd = basic_plotter_plusDiff(aer_data_eqGWL_r.loc[dict(scenario='ssp126')], 
                                         aer_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
                                         np.arange(-0.05,0.0501,0.001), cmp, figi,
                                         'od550, SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', True, 0.7)
        figi+=1
        # figAere = basic_plotter_plusDiff(aer_data_eqGWL_f.loc[dict(scenario='ssp126')], 
        #                                  aer_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
        #                                  np.arange(-0.05,0.0501,0.001), cmp, figi, 
        #                                  'od550, SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling)')
        # figi+=1
    
        # Plot the difference between the two scenarios
        figAerd = basic_plotter_plusDiff(aer_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                         aer_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                         np.arange(-0.05,0.0501,0.001), cmp, figi,
                                         'ssp534 od550 - ssp126 od550 at '+GWL_label, 
                                         True, 0.7, False, False, False, True, 'AOD')
        
        if figSave:
            figAerd.savefig(plotOutPathPaper+'od550_global_534-126_0.7agree_'+str(targetGWL)+'.svg')
        figi+=1
        # figAere = basic_plotter_plusDiff(aer_data_eqGWL_f.loc[dict(scenario='ssp126')], 
        #                                  aer_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
        #                                  np.arange(-0.05,0.0501,0.001), cmp, figi, 
        #                                  'od550, SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling)')
        # figi+=1
        
        # Do the same for GISS and non-GISS:
        # Plot the difference between the two scenarios
        modsGISS = []
        modsNon = []
        for thisMod in aer_data_eqGWL_f.model.values:
            if thisMod[0:4] == 'GISS':
                modsGISS.append(thisMod)
            else:
                modsNon.append(thisMod)
        print(modsGISS)
        print(modsNon)
        
        figAerd_GISS = basic_plotter_plusDiff(aer_data_eqGWL_f.loc[dict(scenario='ssp126', model=modsGISS)], 
                                              aer_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=modsGISS)], 
                                              np.arange(-0.05,0.0501,0.001), cmp, figi,
                                              'SSP5-3.4 od550 - SSP1-2.6 od550 at '+GWL_label+', GISS models', 
                                              False, 0.7, False, False, False, True, 'AOD')
        
        if figSave:
            figAerd_GISS.savefig(plotOutPathPaper+'od550_global_534-126_0.7agree_'+str(targetGWL)+'_GISS.svg')
        figi+=1
        
        figAerd_notGISS = basic_plotter_plusDiff(aer_data_eqGWL_f.loc[dict(scenario='ssp126', model=modsNon)], 
                                                 aer_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=modsNon)], 
                                                 np.arange(-0.05,0.0501,0.001), cmp, figi,
                                                 'SSP5-3.4 od550 - SSP1-2.6 od550 at '+GWL_label+', other models', 
                                                 False, 0.7, False, False, False, True, 'AOD')
        
        if figSave:
            figAerd_notGISS.savefig(plotOutPathPaper+'od550_global_534-126_0.7agree_'+str(targetGWL)+'_notGISS.svg')
        figi+=1
        
        # Plot by model
        if singleModPlot:
            for thisMod in aer_data_eqGWL_f.model.values:
                print(thisMod)
                figAerd_mod = basic_plotter_plusDiff(aer_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)], 
                                                     aer_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)], 
                                                     np.arange(-0.05,0.0501,0.001), cmp, figi,
                                                     'ssp534 od550 - ssp126 od550 at '+GWL_label+' - '+thisMod, 
                                                     False, 0.7, False, False, False, False, 'AOD')
                figi += 1 
                if figSave:
                    figAerd_mod.savefig(plotOutPathPaper+'SingleMods/'+'od550_global_534-126_'+str(targetGWL)+'_'+thisMod+'.svg')
                
        
        # Calculate global mean aerosols
        weights = np.cos(np.deg2rad(aer_data_126['lat']))
        aer_data_126_gm = (aer_data_126*weights).sum('lat').mean('lon')/np.sum(weights)    
        aer_data_126_gm = aer_data_126_gm.where(aer_data_126_gm!=0.0,other=np.nan)
        aer_data_534_gm = (aer_data_534*weights).sum('lat').mean('lon')/np.sum(weights)    
        aer_data_534_gm = aer_data_534_gm.where(aer_data_534_gm!=0.0,other=np.nan)
        
        
        # Do a timeseries comparison
        figAerTS = generic_timeseries_comp_smooth(aer_data_126_gm, aer_data_534_gm, figi, scenarios, 
                                                  ['blue','red'], 'Global average od550', [2000,2300,0.05,0.325], 
                                                  2007, 'upper right')
        if figSave and targetGWL=='commonMin':
            figAerTS.savefig(plotOutPathPaper+'od550_ts.svg')
        figi+=1
        
        
        
        # Now do by region
        labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                  'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        aer_reg_all = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
                                   coords=[scenarios, modListAer, labels, np.arange(2015,2301)])
        
        
        for thisScen in scenarios:
            print(thisScen)
            
            aerArr = xr.open_dataarray(aerDir+'aerData_1ens_'+thisScen+'_ext.nc')  
            aerArr = aerArr.loc[dict(model=modListAer)]
            aerArr = aerArr.sortby('model')
            
            # "Continent"-average aerosols
            aer_NAme = regional_avg(aerArr, '', maskNAme)
            aer_SAme = regional_avg(aerArr, '', maskSAme)
            aer_NAfM = regional_avg(aerArr, '', maskNAfM)
            aer_SAfr = regional_avg(aerArr, '', maskSAfr)
            aer_Euro = regional_avg(aerArr, '', maskEuro)
            aer_CNEA = regional_avg(aerArr, '', maskCNEA)
            aer_SSEA = regional_avg(aerArr, '', maskSSEA)
            aer_Aust = regional_avg(aerArr, '', maskAust)
            
            # Combine into single datasets       
            aer_reg = xr.concat([aer_NAme, aer_SAme, aer_NAfM, aer_SAfr,
                                     aer_Euro, aer_CNEA, aer_SSEA, aer_Aust],
                                     'region')
            aer_reg = aer_reg.assign_coords({'region':labels})
            
            aer_reg_all.loc[dict(scenario=thisScen)] = aer_reg.transpose('model','region','year')
            
        for thisReg in aer_reg_all.region.values:
            print(thisReg)
            maxVal = np.max(aer_reg_all.loc[dict(region=thisReg)])
            minVal = np.min(aer_reg_all.loc[dict(region=thisReg)])
            figAerTS = generic_timeseries_comp_smooth(aer_reg_all.loc[dict(scenario='ssp126', region=thisReg)], 
                                               aer_reg_all.loc[dict(scenario='ssp534-over', region=thisReg)], 
                                               figi, scenarios, ['blue','red'], 
                                               thisReg+' - average od550', [1985,2300,minVal,maxVal])
            figi+=1
            
            
        fig = plt.figure(figsize=(10,7))
        ax = plt.subplot(111)
        i=0
        legLabs=[]
        for thisMod in aer_data_126_gm.model.values:
            print('  ',thisMod)
            ax.plot(aer_data_126_gm.year, 
                    aer_data_126_gm.loc[dict(model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='solid')
            legLabs.append(thisMod)
            ax.plot(aer_data_534_gm.year, 
                    aer_data_534_gm.loc[dict(model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='dashed')
            legLabs.append('_')
            i+=1
        ax.plot(aer_data_126_gm.year, 
                aer_data_126_gm.mean('model').rolling(year=binWidth, center=True).mean(), 
                color='black', linestyle='solid', linewidth=2)
        legLabs.append('MMM')
        ax.plot(aer_data_534_gm.year, 
                aer_data_534_gm.mean('model').rolling(year=binWidth, center=True).mean(), 
                color='black', linestyle='dashed', linewidth=2)
        ax.set_ylabel('Global-avg od550')
        # ax.set_title(thisMod)
        ax.legend(legLabs)
        
        # Check a NH point to compare AOD by model to check it's nothing to do 
        # with how I'm averaging the data
        
        locus = [43,144]
        aer_data_126 = aer_data_126.sortby('model')
        aer_data_534 = aer_data_534.sortby('model')
        for thisYear in np.arange(2015,2100,20):
            print(thisYear)
            print('  SSP126')
            for thisMod in aer_data_126.model.values:
                print('  > '+thisMod)
                print('    '+str(aer_data_126.loc[dict(model=thisMod,year=thisYear)].sel(lat=locus[0], lon=locus[1], method='nearest').values))
            print('  SSP534')
            for thisMod in aer_data_534.model.values:
                print('  > '+thisMod)
                print('    '+str(aer_data_534.loc[dict(model=thisMod,year=thisYear)].sel(lat=locus[0], lon=locus[1], method='nearest').values))
            print('')
            
    
    
    print('More important that ever to show how many models with data are contributing')
    
    
    
    # Bowen ratio
    # The ratio of sensible to latent heat flux: Qh/Qe
    # <1 = more latent (moist), >1 = more sensible (dry)
    # If the numbers blow up, I could use the evaporative fraction: Qe/(Qe+Qh)
    
    if 'br' in plotVars:
        print('br')
        
        for thisScen in scenarios:
            if thisScen == '1pctCO2':
                suffix = '-cdr'
            else:
                suffix = '_ext'
            
            hfss = xr.open_dataarray(brDir+'MM_hf_hfss_'+thisScen+suffix+'.nc')
            hfls = xr.open_dataarray(brDir+'MM_hf_hfls_'+thisScen+suffix+'.nc')
            
            weights = np.cos(np.deg2rad(hfss['lat']))
            hfss_ga = (hfss*weights).sum('lat', skipna=True).mean('lon', skipna=True)/np.sum(weights)
            hfls_ga = (hfls*weights).sum('lat', skipna=True).mean('lon', skipna=True)/np.sum(weights)
        
            # fig=plt.figure()
            # ax = plt.subplot(111)
            # for thisMod in hfss.model.values:
            #     ax.plot(hfss.year, hfss_ga.loc[dict(model=thisMod)])
            # ax.legend(hfss.model.values)
            
            
            # fig=plt.figure()
            # ax = plt.subplot(111)
            # for thisMod in hfls.model.values:
            #     ax.plot(hfls.year, hfls_ga.loc[dict(model=thisMod)])
            # ax.legend(hfls.model.values)
            
            
            # Calculate Bowen ratio
            br = hfss/hfls
            # Calculate evaporative fraction
            efArr = hfls/(hfls+hfss)
            
            # Trim the model list
            efArr = efArr.loc[dict(model=list(set(efArr.model.values)&set(commonMods)))]
            
            # # Mask for the Sahel
            # Sahel = np.array([[-16,18],[40,18],[40,8],[-16,8]])
            # dumReg = np.array([[-16,18],[40,18],[40,8],[-16,8]])
            # names = ['Sahel','Dummy']
            # abbrevs = ['SHL','DMY']
            # SahelReg = regionmask.Regions([Sahel,dumReg], names=names, abbrevs=abbrevs)
            # SahelMask = SahelReg.mask(lon,lat,wrap_lon=False)
            # SahelMask = SahelMask.where(SahelMask==1.0, other=0.0)        
            
            # Figures
            
            # Evaporative fraction
            if thisScen == '1pctCO2':
                # Lead-lag plots
                fig16a = lead_lag_plot(SNarr, efArr, 'EURA', 'Evaporative fraction', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig16a.savefig(plotOutPathPaper+'br-EURA_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                
                fig16d = lead_lag_plot(SNarr, efArr, 'WAN', 'Evaporative fraction', figi, ['UKESM1-0-LL'])
                if figSave:
                    fig16d.savefig(plotOutPathPaper+'br-WAN_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                
                # Model scatter plots
                fig17a = model_scatter_delSN(SNarr, efArr, 'EURA', binWidth, 'Evaporative fraction', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig17a.savefig(plotOutPathPaper+'br_scatter-EURA_'+str(targetGWL)+'.svg')
                figi+=1
        
                fig17d = model_scatter_delSN(SNarr, efArr, 'WAN', binWidth, 'Evaporative fraction', figi, ['UKESM1-0-LL'])
                if figSave:
                    fig17d.savefig(plotOutPathPaper+'br_scatter-WAN_'+str(targetGWL)+'.svg')
                figi+=1
            
            figi+=1
            time.sleep(1)
            figi+=1
            
            # Latent heat flux
            if thisScen == '1pctCO2':
                # Lead-lag plots
                fig16a = lead_lag_plot(SNarr, hfls, 'EURA', 'Latent heat flux', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig16a.savefig(plotOutPathPaper+'hfls-EURA_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                
                fig16d = lead_lag_plot(SNarr, hfls, 'WAN', 'Latent heat flux', figi, ['UKESM1-0-LL'])
                if figSave:
                    fig16d.savefig(plotOutPathPaper+'hfls-WAN_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                
                # Model scatter plots
                fig17a = model_scatter_delSN(SNarr, hfls, 'EURA', binWidth, 'Latent heat flux', figi, ['UKESM1-0-LL'], '', maskEURA, True)
                if figSave:
                    fig17a.savefig(plotOutPathPaper+'hfls_scatter-EURA_'+str(targetGWL)+'.svg')
                figi+=1
        
                fig17d = model_scatter_delSN(SNarr, hfls, 'WAN', binWidth, 'Latent heat flux', figi, ['UKESM1-0-LL'])
                if figSave:
                    fig17d.savefig(plotOutPathPaper+'hfls_scatter-WAN_'+str(targetGWL)+'.svg')
                figi+=1
            
            figi+=1
            time.sleep(1)
            figi+=1
            
            # Global difference plots
            fig18 = difference_plotter_gwl(efArr, binWidth, np.arange(-0.05,0.05001,0.001), 
                                           mpl.cm.BrBG, 'MMM change in Evaporative Fraction at '+str(targetGWL), 
                                           figi, False, 0.1, False, 0.7, thisScen, 
                                           False, False, [], False, True)
            if figSave:
                fig18.savefig(plotOutPathPaper+'br_global-GWL_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            fig18b = difference_plotter_gwl(efArr, binWidth, np.arange(-0.05,0.05001,0.001), 
                                            mpl.cm.BrBG, 'MMM change in Evaporative Fraction at '+str(targetGWL), 
                                            figi, False, 0.1, True, 0.7, thisScen, 
                                            False, False, [], True, True)
            if figSave:
                fig18b.savefig(plotOutPathPaper+'br_global-GWL_0.7agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            # Now each model individually
            if singleModPlot:
                for thisMod in np.sort(efArr.model.values):
                    fig18c = difference_plotter_gwl_1mod(efArr.loc[dict(model=thisMod)], 
                                                         binWidth, np.arange(-0.05,0.05001,0.001), 
                                                         mpl.cm.BrBG, 'Change in Evaporative Fraction at '+str(targetGWL), 
                                                         figi, thisMod)
                    figi+=1
                    if figSave:
                        fig18c.savefig(plotOutPathPaper+'SingleMods/br_global-GWL_'+thisMod+'_'+thisScen+'_'+str(targetGWL)+'.svg')
            
            # Global difference plots for hfss and hfls individually
            mycmap = sns.diverging_palette(255, 75, s=100, l=75, as_cmap=True)
            palette = ['teal','darkturquoise','white','gold','darkgoldenrod']
            mycmap = LinearSegmentedColormap.from_list("mycmap", palette)
            
            fig18c = difference_plotter_gwl(hfss, binWidth, np.arange(-10,10.1,0.001), mycmap, 'MMM change in sensible heat flux at '+str(targetGWL), figi, False, 0.1, False, 0.7, thisScen)
            if figSave:
                fig18c.savefig(plotOutPathPaper+'hfss_global-GWL_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
    
            fig18d = difference_plotter_gwl(hfls, binWidth, np.arange(-10,10.1,0.001), mycmap, 'MMM change in latent heat flux at '+str(targetGWL), figi, False, 0.1, False, 0.7, thisScen)
            if figSave:
                fig18d.savefig(plotOutPathPaper+'hfls_global-GWL_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            fig18e = difference_plotter_gwl(hfls+hfss, binWidth, np.arange(-10,10.1,0.001), mycmap, 'MMM change in total heat flux at '+str(targetGWL), figi, False, 0.1, False, 0.7, thisScen)
            if figSave:
                fig18e.savefig(plotOutPathPaper+'hf-tot_global-GWL_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            fig19c = difference_plotter_gwl(hfss, binWidth, np.arange(-10,10.1,0.001), mycmap, 'MMM change in sensible heat flux at '+str(targetGWL), figi, False, 0.1, True, 0.7, thisScen)
            if figSave:
                fig19c.savefig(plotOutPathPaper+'hfss_global-GWL_0.7agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
    
            fig19d = difference_plotter_gwl(hfls, binWidth, np.arange(-10,10.1,0.001), 
                                            mycmap, 'MMM change in latent heat flux at '+str(targetGWL), 
                                            figi, False, 0.1, True, 0.7, thisScen, 
                                            False, False, [], True)
            if figSave:
                fig19d.savefig(plotOutPathPaper+'hfls_global-GWL_0.7agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            fig19e = difference_plotter_gwl(hfls+hfss, binWidth, np.arange(-10,10.1,0.001), mycmap, 'MMM change in total heat flux at '+str(targetGWL), figi, False, 0.1, True, 0.7, thisScen)
            if figSave:
                fig19e.savefig(plotOutPathPaper+'hf-tot_global-GWL_0.7agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            # # Sahel timeseries plots
            # hfls_Sahel_avg = regional_avg(hfls, 'Sahel', SahelMask)
            # fig20a = reg_timeseries(hfls_Sahel_avg, 'Latent heat flux, Wm$^{-2}$', 
            #                         'Sahel-avg hfls', 'upper right')        
            # if figSave:
            #     fig20a.savefig(plotOutPathPaper+'hfls_Sahel-timeseries_'+thisScen+'_'+str(targetGWL)+'.svg')
    
    
    
    # Precipitation
    
    if 'pr' in plotVars:
        print('pr')
        
        # Load the historical data
        prArr_h = xr.open_dataarray(prDir+'MM_pr_historical_cons.nc')
        prArr_h = prArr_h.loc[dict(model=list(set(prArr_h.model.values)&set(commonMods)))]
        
        
        for thisScen in scenarios:
            if thisScen == '1pctCO2':
                suffix = '-cdr'
            else:
                suffix = '_ext'
            
            prArr = xr.open_dataarray(prDir+'MM_pr_'+thisScen+suffix+'_cons.nc')
            
            # Trim the model list
            prArr = prArr.loc[dict(model=list(set(prArr.model.values)&set(commonMods)))]
            
            # Concatenate the historical data
            print('Concatenating...')
            prArr = xr.concat([prArr_h, prArr], dim='year')
            print('Concatenated.')
            
            # # Mask for the Sahel
            # Sahel = np.array([[-16,18],[40,18],[40,9],[-16,9]])
            # dumReg = np.array([[-16,18],[40,18],[40,9],[-16,9]])
            # names = ['Sahel','Dummy']
            # abbrevs = ['SHL','DMY']
            # SahelReg = regionmask.Regions([Sahel,dumReg], names=names, abbrevs=abbrevs)
            # SahelMask = SahelReg.mask(lon,lat,wrap_lon=False)
            # SahelMask = SahelMask.where(SahelMask==1.0, other=0.0)
            
            # Figures
            
            if thisScen == '1pctCO2':
                # Lead-lag plots
                fig21a = lead_lag_plot(SNarr, prArr, 'EURA', 'Ann avg precipitation', figi, [], '', maskEURA, True)
                if figSave:
                    fig21a.savefig(plotOutPathPaper+'pr-EURA_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                
                fig21d = lead_lag_plot(SNarr, prArr, 'WAN', 'Ann avg precipitation', figi)
                if figSave:
                    fig21d.savefig(plotOutPathPaper+'pr-WAN_leadLag_all_'+str(targetGWL)+'.svg')
                figi+=1
                
                # Model scatter plots
                fig22a = model_scatter_delSN(SNarr, prArr, 'EURA', binWidth, 'Ann avg precipitation', figi, [], '', maskEURA, True)
                if figSave:
                    fig22a.savefig(plotOutPathPaper+'pr_scatter-EURA_'+str(targetGWL)+'.svg')
                figi+=1
        
                fig22d = model_scatter_delSN(SNarr, prArr, 'WAN', binWidth, 'Ann avg precipitation', figi)
                if figSave:
                    fig22d.savefig(plotOutPathPaper+'pr_scatter-WAN_'+str(targetGWL)+'.svg')
                figi+=1
            
            figi+=1
            time.sleep(1)
            figi+=1
            
            # Global difference plots
            # fig23a = difference_plotter_gwl(prArr, binWidth, np.arange(-20,20.1,1), 
            #                                 mpl.cm.BrBG, 'MMM % change in Ann avg precipitation at '+str(targetGWL), 
            #                                 figi, False, 0.1, False, 0.7, thisScen, 
            #                                 False, True, [], False, False, False)
            # if figSave:
            #     fig23a.savefig(plotOutPathPaper+'pr_global-GWL_'+thisScen+'_'+str(targetGWL)+'.svg')
            # figi+=1
            
            # fig23b = difference_plotter_gwl(prArr, binWidth, np.arange(-20,20.1,1), 
            #                                 mpl.cm.BrBG, '% change in pr at '+GWL_label, 
            #                                 figi, False, 0.1, True, 0.7, thisScen, 
            #                                 False, True, [], True, False, False, 
            #                                 False, '', False)
            # if figSave:
            #     fig23b.savefig(plotOutPathPaper+'pr_global_0.7agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            # figi+=1
            
            # Again, with absolute values
            if GISSsquash:
                fig23b = difference_plotter_gwl(prArr*prConvAnn, binWidth, np.arange(-150,150.1,1), 
                                                mpl.cm.BrBG, '$\Delta$pr at '+GWL_label, 
                                                figi, False, 0.1, True, 0.7, thisScen, 
                                                False, False, [], True, False, False, 
                                                False, 'mm/year', False, True, True)
            else:
                fig23b = difference_plotter_gwl(prArr*prConvAnn, binWidth, np.arange(-150,150.1,1), 
                                                mpl.cm.BrBG, '$\Delta$pr at '+GWL_label, 
                                                figi, False, 0.1, True, 0.7, thisScen, 
                                                False, False, [], True, False, False, 
                                                False, 'mm/year', False, False, True)
            
            if figSave and GISSsquash:
                fig23b.savefig(plotOutPathPaper+'pr_global_abs_0.7agree_'+thisScen+'_'+str(targetGWL)+'_GISS1.svg')
            elif figSave:
                fig23b.savefig(plotOutPathPaper+'pr_global_abs_0.7agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            # Now each model individually
            if singleModPlot:
                for thisMod in np.sort(prArr.model.values):
                    fig23c = difference_plotter_gwl_1mod(prArr.loc[dict(model=thisMod)], 
                                                         binWidth, np.arange(-20,20.1,1), 
                                                         mpl.cm.BrBG, '% change in Ann avg precipitation at '+str(targetGWL), 
                                                         figi, thisMod, False, 0.1, True)
                    figi+=1
                    if figSave:
                        fig23c.savefig(plotOutPathPaper+'SingleMods/pr_global-GWL_'+thisMod+'_'+thisScen+'_'+str(targetGWL)+'.svg')
            
            
            # # NZ precip timeseries plots
            # pr_NZ_avg = regional_avg(prArr, 'NZ', maskNd)
            # pr_NZ_avg = pr_NZ_avg * prConv
            # fig20b = reg_timeseries(pr_NZ_avg, 'Precipitation, mm/day', 'NZ-avg pr, '+thisScen, 
            #                         'lower right', [2000,2300,800,1600])  
            
            # # Sahel timeseries plots
            # pr_Sahel_avg = regional_avg(prArr, 'Sahel', SahelMask)
            # pr_Sahel_avg = pr_Sahel_avg * prConv
            # fig20b = reg_timeseries(pr_Sahel_avg, 'Precipitation, mm/day', 'Sahel-avg pr, '+thisScen, 
            #                         'lower right', [2015,2300,0,1000])   
            # if figSave:
            #     fig20b.savefig(plotOutPathPaper+'pr_Sahel-timeseries_'+thisScen+'_'+str(targetGWL)+'.svg')
    
        pr_data_126 = xr.open_dataarray(prDir+'MM_pr_ssp126_ext_cons.nc') 
        pr_data_534 = xr.open_dataarray(prDir+'MM_pr_ssp534-over_ext_cons.nc')  
        # Trim the model list
        pr_data_126 = pr_data_126.loc[dict(model=list(set(pr_data_126.model.values)&set(commonMods)&set(pr_data_534.model.values)))]
        pr_data_534 = pr_data_534.loc[dict(model=list(set(pr_data_534.model.values)&set(commonMods)&set(pr_data_126.model.values)))]
            
        # Concatenate the historical data
        print('Concatenating...')
        pr_data_126 = xr.concat([prArr_h, pr_data_126], dim='year')
        pr_data_534 = xr.concat([prArr_h, pr_data_534], dim='year')
        print('Concatenated.')
        
        pr_data_126 = pr_data_126.sortby('model')
        pr_data_534 = pr_data_534.sortby('model')
        
        
        itczInArr_126 = xr.open_dataarray(prDir+'ITCZ_ssp126.nc')
        itczInArr_126_ra = itczInArr_126.rolling(year=binWidth, center=True).mean()
        itczInArr_534 = xr.open_dataarray(prDir+'ITCZ_ssp534-over.nc')
        itczInArr_534_ra = itczInArr_534.rolling(year=binWidth, center=True).mean()
        itczArr_f = xr.DataArray(data=np.nan, dims=['scenario','model','lon'], 
                                 coords=[scenarios,itczInArr_126.model.values,itczInArr_126.lon.values])
        
        
        # Load the years of equal GWL and then save the precip values in a new dataarray
        pr_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,pr_data_126.model.values,pr_data_126.lat, pr_data_126.lon])
        for thisMod in pr_data_126.model.values:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            tempArr_126 = pr_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            tempArr_534 = pr_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            pr_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = tempArr_126
            pr_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = tempArr_534
    
            itczArr_f.loc[dict(scenario='ssp126',model=thisMod)] = itczInArr_126_ra.loc[dict(model=thisMod,year=Yr_f_126)]
            itczArr_f.loc[dict(scenario='ssp534-over',model=thisMod)] = itczInArr_534_ra.loc[dict(model=thisMod,year=Yr_f_534)]
        
        # # Plot the difference between the two scenarios
        # figPra = basic_plotter_plusDiff(pr_data_eqGWL_f.loc[dict(scenario='ssp126')],
        #                                 pr_data_eqGWL_f.loc[dict(scenario='ssp534-over')],
        #                                 np.arange(-20,20.1,1), mpl.cm.BrBG, figi,
        #                                 'ssp534 pr - ssp126 pr at '+GWL_label, 
        #                                 True, 0.7, False, True, True, False)
        # if figSave:
        #     figPra.savefig(plotOutPathPaper+'pr_global_534-126_'+targetGWL+'_0.7agree.svg')
        # figi+=1
        
        if GISSsquash:
            pr_data_eqGWL_f = giss_squasher(pr_data_eqGWL_f)
        
        
        
        # Repeat with absolute values
        figPra = basic_plotter_plusDiff(pr_data_eqGWL_f.loc[dict(scenario='ssp126')]*prConvAnn,
                                        pr_data_eqGWL_f.loc[dict(scenario='ssp534-over')]*prConvAnn,
                                        np.arange(-150,150.1,1), mpl.cm.BrBG, figi,
                                        'SSP5-3.4-OS pr - SSP1-2.6 pr at '+GWL_label, 
                                        True, 0.7, False, False, False, False, 'mm/year', True)
        
        if figSave and GISSsquash:
            figPra.savefig(plotOutPathPaper+'pr_global_abs_534-126_'+targetGWL+'_0.7agree_GISS1.svg')
        elif figSave:
            figPra.savefig(plotOutPathPaper+'pr_global_abs_534-126_'+targetGWL+'_0.7agree.svg')
        figi+=1
        
        
        # figPrb = basic_plotter_plusDiff(pr_data_eqGWL_f.loc[dict(scenario='ssp126')], pr_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
        #                                 np.arange(-20,20.1,1), mpl.cm.BrBG, figi,
        #                                 'pr, SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling)', False, 0.7, False, True, True)
        # figi+=1
        
        
        # # Repeat for the rising period
        # pr_data_eqGWL_r = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
        #                                  coords=[scenarios,pr_data_126.model.values,pr_data_126.lat, pr_data_126.lon])
        # for thisMod in pr_data_126.model.values:
        #     print(thisMod)        
        #     compPeriods = eqYearsAll.loc[dict(model=thisMod)]
        #     Yr_r_126 = int(compPeriods.loc[dict(scenario='ssp126',period='rise')])
        #     Yr_r_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='rise')])
            
        #     tempArr_126 = pr_data_126.loc[dict(model=thisMod,year=slice(Yr_r_126-(binWidth-1)/2,Yr_r_126+(binWidth-1)/2))].mean('year')
        #     tempArr_534 = pr_data_534.loc[dict(model=thisMod,year=slice(Yr_r_534-(binWidth-1)/2,Yr_r_534+(binWidth-1)/2))].mean('year')
            
        #     pr_data_eqGWL_r.loc[dict(scenario='ssp126', model=thisMod)] = tempArr_126
        #     pr_data_eqGWL_r.loc[dict(scenario='ssp534-over', model=thisMod)] = tempArr_534
        
        # # Plot the difference between the two scenarios
        # figPra = basic_plotter_plusDiff(pr_data_eqGWL_r.loc[dict(scenario='ssp126')],
        #                                 pr_data_eqGWL_r.loc[dict(scenario='ssp534-over')],
        #                                 np.arange(-20,20.1,1), mpl.cm.BrBG, figi,
        #                                 'pr, SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', 
        #                                 True, 0.7, False, True, True, False, '')
        # figi+=1
        # figPrb = basic_plotter_plusDiff(pr_data_eqGWL_r.loc[dict(scenario='ssp126')], pr_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
        #                                 np.arange(-20,20.1,1), mpl.cm.BrBG, figi,
        #                                 'pr, SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', 
        #                                 False, 0.7, False, True, True, False, '')
        # figi+=1
        
        if targetGWL == 'commonMin':
            # Timeseries of global-avg pr
            weights = np.cos(np.deg2rad(pr_data_126['lat']))
            pr_data_126_gm = (pr_data_126*weights).sum('lat').mean('lon')/np.sum(weights) 
            pr_data_534_gm = (pr_data_534*weights).sum('lat').mean('lon')/np.sum(weights) 
            
            # Convert 0 to nan
            pr_data_126_gm = pr_data_126_gm.where(pr_data_126_gm!=0.0,other=np.nan)
            pr_data_534_gm = pr_data_534_gm.where(pr_data_534_gm!=0.0,other=np.nan)
        
            # figprTS = generic_timeseries_comp_smooth(pr_data_126_gm, #.loc[dict(year=slice(1850,2299))], 
            #                                           pr_data_534_gm, #.loc[dict(year=slice(1850,2299))], 
            #                                           figi, scenarios, ['blue','red'], 
            #                                           'Global-average pr (kgs$^{-1}$)', [1850,2300,3.3e-5,3.8e-5])
            # figi += 1
            # figprTS = generic_timeseries_comp_smooth(pr_data_126_gm*prConv, 
            #                                           pr_data_534_gm*prConv, 
            #                                           figi, scenarios, ['blue','red'], 
            #                                           'Global-average pr (mm/day)', [1850,2300,2.8,3.3], 1855)
            # figi += 1
            # if figSave and targetGWL == 'commonMin':
            #     figprTS.savefig(plotOutPathPaper+'pr_ts_comp.svg')
            
            # Now plot the anomaly
            pr_anom_126 = pr_data_126 - pr_data_126.loc[dict(year=slice(1850,1900))].mean('year')
            pr_anom_126_gm = (pr_anom_126*weights).sum('lat').mean('lon')/np.sum(weights) 
            pr_anom_534 = pr_data_534 - pr_data_534.loc[dict(year=slice(1850,1900))].mean('year')
            pr_anom_534_gm = (pr_anom_534*weights).sum('lat').mean('lon')/np.sum(weights) 
            
            figprTS = generic_timeseries_comp_smooth(pr_anom_126_gm*prConv, 
                                                      pr_anom_534_gm*prConv, 
                                                      figi, ['SSP1-2.6', 'SSP5-3.4'], ['blue','red'], 
                                                      'Global-avg pr anomaly (mm/day)', 
                                                      [1850,2300,-0.04,0.2], 1835, 'upper left',
                                                      [0.05,0.1,0.15,0.2])
            figi += 1
            if figSave:
                figprTS.savefig(plotOutPathPaper+'prAnom_ts_comp.svg')
            
            
        # Print the global-average differences
        pr_anom_126_ra = pr_anom_126_gm.loc[dict(model=list(set(pr_anom_126_gm.model.values)&set(commonMods)))]*prConvAnn
        pr_anom_126_ra = pr_anom_126_ra.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        pr_anom_534_ra = pr_anom_534_gm.loc[dict(model=list(set(pr_anom_534_gm.model.values)&set(commonMods)))]*prConvAnn
        pr_anom_534_ra = pr_anom_534_ra.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        
        # allDiffs = []
        pr_gm_OS = xr.DataArray(data=np.nan, dims=['period','scenario','model'],
                                coords=[['rise','fall'],scenarios,pr_anom_126_gm.model.values])
        
        
        print(targetGWL)
        for thisMod in np.sort(pr_anom_126_ra.model.values):
            print(thisMod)
            thisEqYr_r = eqYearsAll.loc[dict(period='rise',model=thisMod)]
            thisEqYr_f = eqYearsAll.loc[dict(period='fall',model=thisMod)]
            val126_r = pr_anom_126_ra.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp126')])]
            val126_f = pr_anom_126_ra.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp126')])]
            pr_gm_OS.loc[dict(period='rise',scenario='ssp126',model=thisMod)] = val126_r
            pr_gm_OS.loc[dict(period='fall',scenario='ssp126',model=thisMod)] = val126_f
            val534_r = pr_anom_534_ra.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp534-over')])]
            val534_f = pr_anom_534_ra.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp534-over')])]
            pr_gm_OS.loc[dict(period='rise',scenario='ssp534-over',model=thisMod)] = val534_r
            pr_gm_OS.loc[dict(period='fall',scenario='ssp534-over',model=thisMod)] = val534_f
            print('')
        
        print(targetGWL)
        print('126 delta')
        del126 = pr_gm_OS.loc[dict(period='fall',scenario='ssp126')]-pr_gm_OS.loc[dict(period='rise',scenario='ssp126')]
        print(float(del126.mean('model')))
        print(float(del126.std('model')))
        print('')
        print('534 delta')
        del534 = pr_gm_OS.loc[dict(period='fall',scenario='ssp534-over')]-pr_gm_OS.loc[dict(period='rise',scenario='ssp534-over')]
        print(float(del534.mean('model')))
        print(float(del534.std('model')))
        print('')
        print('534  - 126')
        diffScen = pr_gm_OS.loc[dict(period='fall',scenario='ssp534-over')]-pr_gm_OS.loc[dict(period='fall',scenario='ssp126')]
        print(float(diffScen.mean('model')))
        print(float(diffScen.std('model')))
        print('')
        print('')
        
    
    
    # Carbon sink 
    
    if 'Csink' in plotVars:
        for thisScen in scenarios:
            if thisScen == '1pctCO2':
                suffix = '-cdr'
            else:
                suffix = ''
                
            if thisScen == 'ssp126':
                SNarr = SNarr_126
            if thisScen == 'ssp534-over':
                SNarr = SNarr_534
                
            CsinkAnn = xr.open_dataarray(CDir+'Csink-3D_annual_MM_'+thisScen+suffix+'.nc')
            # CsinkAnn = CsinkAnn.loc[dict(model=commonMods)]
        
            # Lead-lag plots
            fig23a = lead_lag_plot(SNarr, CsinkAnn, 'EURA', 'Annual carbon drawdown (kg C)', figi, [], '', maskEURA, True)
            if figSave:
                fig23a.savefig(plotOutPathPaper+'Csink-EURA_leadLag_all_'+str(targetGWL)+'.svg')
            figi+=1
            
            fig23d = lead_lag_plot(SNarr, CsinkAnn, 'WAN', 'Annual carbon drawdown (kg C)', figi)
            if figSave:
                fig23d.savefig(plotOutPathPaper+'Csink-WAN_leadLag_all_'+str(targetGWL)+'.svg')
            figi+=1
            
            # Model scatter plots
            fig24a = model_scatter_delSN(SNarr, CsinkAnn, 'EURA', binWidth, 'Annual carbon drawdown (kg C)', figi, [], '', maskEURA, True)
            if figSave:
                fig24a.savefig(plotOutPathPaper+'Csink_scatter-EURA_'+str(targetGWL)+'.svg')
            figi+=1
        
            fig24d = model_scatter_delSN(SNarr, CsinkAnn, 'WAN', binWidth, 'Annual carbon drawdown (kg C)', figi)
            if figSave:
                fig24d.savefig(plotOutPathPaper+'Csink_scatter-WAN_'+str(targetGWL)+'.svg')
            figi+=1
            
            figi+=1
            time.sleep(1)
            figi+=1
            
            
            # Cumulative carbon sink plot
            CsinkCumul = CsinkAnn.cumsum('year').isel(year=339)
            fig8a = single_plotter2(CsinkCumul, 'Year 340 Cumulative C sink ('+thisScen+')', 
                                    np.arange(-1.5e11,1.501e11,1e9), 0.0, 'kg C', 
                                    figi, mpl.cm.PiYG, 'both', True, 0.7)
            figi+=1
            if figSave:
                fig8a.savefig(plotOutPathPaper+'CO2-cumul-sink_1pctCO2-cdr.svg')
    
            # Per model
            if singleModPlot:
                for thisMod in np.sort(CsinkCumul.model.values):
                    fig8b = single_plotter2(CsinkCumul.loc[dict(model=thisMod)], 
                                            thisMod+' - year 340 Cumulative C sink ('+thisScen+')', 
                                            np.arange(-1.5e11,1.501e11,1e9), 0.0, 'kg C', 
                                            figi, mpl.cm.PiYG, 'both')
                    figi+=1
                    if figSave:
                        fig8b.savefig(plotOutPathPaper+'SingleMods/CO2-cumul-sink_1pctCO2-cdr_'+thisMod+'.svg')
        
        # Plot difference between scenarios
        CsinkAnn_126 = xr.open_dataarray(CDir+'Csink-3D_annual_MM_ssp126'+suffix+'.nc')
        # CsinkAnn_126 = CsinkAnn_126.loc[dict(model=commonMods)]
        CsinkCumul_126 = CsinkAnn_126.cumsum('year').isel(year=339)
        CsinkAnn_534 = xr.open_dataarray(CDir+'Csink-3D_annual_MM_ssp534-over'+suffix+'.nc')
        # CsinkAnn_534 = CsinkAnn_534.loc[dict(model=commonMods)]
        CsinkCumul_534 = CsinkAnn_534.cumsum('year').isel(year=339)    
        
        CsinkCumul_diff = CsinkCumul_534 - CsinkCumul_126
        
        fig9a = single_plotter2(CsinkCumul_diff, 'Diff. in Year 340 Cumulative C sink (534 - 126)', 
                                np.arange(-1.5e11,1.501e11,1e9), 0.0, 'kg C', 
                                figi, mpl.cm.PiYG, 'both', True, 0.7)
        
    
    
        
         
    # Lapse rate
    
    if 'LR' in plotVars:
        print('LR')
        
        mycmap = sns.diverging_palette(180, 0, s=100, l=40, as_cmap=True)
        palette = ['black','grey','white','orange','peru']
        mycmap = LinearSegmentedColormap.from_list("mycmap", palette)
        
        for thisScen in scenarios:
            if thisScen == '1pctCO2':
                suffix = '-cdr'
            else:
                suffix = '_ext'
            
            LRArr = xr.open_dataarray(LRDir+'MM_LR_'+thisScen+suffix+'.nc')
            
            # Trim the model list
            LRArr = LRArr.loc[dict(model=list(set(LRArr.model.values)&set(commonMods)))]
            
            # Figures        
            # Global difference plots
            fig23a = difference_plotter_gwl(LRArr, binWidth, np.arange(-2,2.1,1), mycmap, 
                                            'MMM % change in ann avg lapse rate at '+str(targetGWL), 
                                            figi, False, 0.1, False, 0.7, thisScen, False, True)
            if figSave:
                fig23a.savefig(plotOutPathPaper+'LR_global-GWL_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            fig23b = difference_plotter_gwl(LRArr, binWidth, np.arange(-2,2.1,1), mpl.cm.seismic, 
                                            'MMM % change in ann avg lapse rate at '+str(targetGWL), 
                                            figi, False, 0.1, True, 0.7, thisScen, False, True)
            if figSave:
                fig23b.savefig(plotOutPathPaper+'LR_global-GWL_0.7agree_'+thisScen+'_'+str(targetGWL)+'.svg')
            figi+=1
            
            # Now each model individually
            if singleModPlot:
                for thisMod in np.sort(LRArr.model.values):
                    fig23c = difference_plotter_gwl_1mod(LRArr.loc[dict(model=thisMod)], 
                                                         binWidth, np.arange(-2,2.1,1), 
                                                         mpl.cm.seismic, '% change in ann avg lapse rate at '+str(targetGWL), 
                                                         figi, thisMod, False, 0.1, True)
                    figi+=1
                    if figSave:
                        fig23c.savefig(plotOutPathPaper+'SingleMods/LR_global-GWL_'+thisMod+'_'+thisScen+'_'+str(targetGWL)+'.svg')
            
            
    # Hadley Cell edges
    
    if 'HadCell' in plotVars:
        
        HadleyCell_all = xr.open_dataarray(HadCellDir+'HadleyCell_edge_1pctCO2.nc')
        
        fig1 = plt.figure(figi,figsize=(10,10))
        ax = plt.subplot(211)
        legLabs = []
        i=0
        ax.plot([0,500],[0,0],color='grey',linewidth=0.5)
        legLabs.append('_')
        ax.plot([140,140],[-2e13,2e13],color='grey',linewidth=0.5,linestyle='dashed')
        legLabs.append('_')
        for thisMod in HadleyCell_all.model.values:
            print(thisMod)
            thisHC = HadleyCell_all.loc[dict(model=thisMod,hemisphere='NH')]
            thisHC_ra = thisHC.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean()
            ax.plot(thisHC.year, thisHC, color=mpl.cm.Paired(i), alpha=0.2)
            legLabs.append('_')
            ax.plot(thisHC.year, thisHC_ra, color=mpl.cm.Paired(i), alpha=1.0)
            legLabs.append(thisMod)
            # Add play/stop markers
            thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
            ax.scatter(thisEqYr_r,thisHC_ra.loc[dict(year=thisEqYr_r)],
                       marker='>', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(0,thisHC_ra.loc[dict(year=thisEqYr_r)],
                       marker='>', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(thisEqYr_f,thisHC_ra.loc[dict(year=thisEqYr_f)],
                       marker='s', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(0,thisHC_ra.loc[dict(year=thisEqYr_f)],
                       marker='s', color=mpl.cm.Paired(i), alpha=1.0)
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            i+=1
        ax.plot(HadleyCell_all.year, HadleyCell_all.loc[dict(hemisphere='NH')].mean('model'), color='black', linewidth=2.0, alpha=0.2)
        legLabs.append('_')
        ax.plot(HadleyCell_all.year, HadleyCell_all.loc[dict(hemisphere='NH')].mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), color='black', linewidth=2.0, alpha=1.0)
        legLabs.append('MMM')
        # Add play/stop markers
        eqYrMMM = eqYearsMMM.loc[dict(period='rise',scenario=thisScen)]
        ax.scatter(eqYrMMM,HadleyCell_all.loc[dict(hemisphere='NH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                   marker='>', color='black')
        ax.scatter(0,HadleyCell_all.loc[dict(hemisphere='NH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                   marker='>', color='black')
        ax.scatter(thisEqYr_f,HadleyCell_all.loc[dict(hemisphere='NH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                   marker='s', color='black')
        ax.scatter(0,HadleyCell_all.loc[dict(hemisphere='NH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                   marker='s', color='black')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        ax.set_ylabel('NH Hadley Cell edge, $\degree$ N')
        ax.legend(legLabs, loc='upper right')
        ax.axis([-5,500,27,34])
        
        ax = plt.subplot(212)
        legLabs = []
        i=0
        ax.plot([0,500],[0,0],color='grey',linewidth=0.5)
        legLabs.append('_')
        ax.plot([140,140],[-2e13,2e13],color='grey',linewidth=0.5,linestyle='dashed')
        legLabs.append('_')
        for thisMod in HadleyCell_all.model.values:
            print(thisMod)
            thisHC = HadleyCell_all.loc[dict(model=thisMod,hemisphere='SH')]
            thisHC_ra = thisHC.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean()
            ax.plot(thisHC.year, thisHC, color=mpl.cm.Paired(i), alpha=0.2)
            legLabs.append('_')
            ax.plot(thisHC.year, thisHC_ra, color=mpl.cm.Paired(i), alpha=1.0)
            legLabs.append(thisMod)
            # Add play/stop markers
            thisEqYr_r = int(eqYearsAll.loc[dict(period='rise', scenario=thisScen, model=thisMod)])
            thisEqYr_f = int(eqYearsAll.loc[dict(period='fall', scenario=thisScen, model=thisMod)])
            ax.scatter(thisEqYr_r,thisHC_ra.loc[dict(year=thisEqYr_r)],
                       marker='>', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(0,thisHC_ra.loc[dict(year=thisEqYr_r)],
                       marker='>', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(thisEqYr_f,thisHC_ra.loc[dict(year=thisEqYr_f)],
                       marker='s', color=mpl.cm.Paired(i), alpha=1.0)
            ax.scatter(0,thisHC_ra.loc[dict(year=thisEqYr_f)],
                       marker='s', color=mpl.cm.Paired(i), alpha=1.0)
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            legLabs.append('_')
            i+=1
        ax.plot(HadleyCell_all.year, HadleyCell_all.loc[dict(hemisphere='SH')].mean('model'), color='black', linewidth=2.0, alpha=0.2)
        legLabs.append('_')
        ax.plot(HadleyCell_all.year, HadleyCell_all.loc[dict(hemisphere='SH')].mean('model').rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(), color='black', linewidth=2.0, alpha=1.0)
        legLabs.append('MMM')
        # Add play/stop markers
        eqYrMMM = eqYearsMMM.loc[dict(period='rise',scenario=thisScen)]
        ax.scatter(eqYrMMM,HadleyCell_all.loc[dict(hemisphere='SH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                   marker='>', color='black')
        ax.scatter(0,HadleyCell_all.loc[dict(hemisphere='SH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=eqYrMMM)],
                   marker='>', color='black')
        ax.scatter(thisEqYr_f,HadleyCell_all.loc[dict(hemisphere='SH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                   marker='s', color='black')
        ax.scatter(0,HadleyCell_all.loc[dict(hemisphere='SH')].mean('model').rolling(year=binWidth, min_periods=binWidth, center=True).mean().loc[dict(year=thisEqYr_f)],
                   marker='s', color='black')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        legLabs.append('_')
        ax.set_ylabel('SH Hadley Cell edge, $\degree$ N')
        # ax.legend(legLabs, loc='center right')
        ax.axis([-5,500,-35,-28])
        
        figi += 1
        fig1.savefig(plotOutPathPaper+'HadleyCell_edge_1pctCO2.svg')
    
                
    print('Bad vars:')
    print(badVars)
    
    
    # tasmax i.e. Tx - annual maximum temp
    if 'tasmax' in plotVars:
        print('tasmax')
        
        # Remove CESM2-WACCM because there are no data for ssp126 for 2015-2100
        commonMods_bodge = commonMods.copy()
        commonMods_bodge = list(commonMods_bodge)
        commonMods_bodge.remove('CESM2-WACCM')
        
        tasmax_data_126 = xr.open_dataarray(tasmaxDir+'MM_tasmax_1Ens_dayAnnMax_ssp126_ext.nc')
        tasmax_data_534 = xr.open_dataarray(tasmaxDir+'MM_tasmax_1Ens_dayAnnMax_ssp534-over_ext.nc')
        tasmax_data_hist = xr.open_dataarray(tasmaxDir+'MM_tasmax_1Ens_dayAnnMax_historical.nc') 
        # Trim the model list
        tasmax_data_126 = tasmax_data_126.loc[dict(model=list(set(tasmax_data_126.model.values)&set(commonMods_bodge)&set(tasmax_data_534.model.values)))]
        tasmax_data_534 = tasmax_data_534.loc[dict(model=list(set(tasmax_data_534.model.values)&set(commonMods_bodge)&set(tasmax_data_126.model.values)))]
        tasmax_data_hist = tasmax_data_hist.loc[dict(model=list(set(tasmax_data_534.model.values)&set(commonMods_bodge)&set(tasmax_data_126.model.values)))]
        
        theseCommonMods = np.sort(tasmax_data_126.model.values)
        
        # Concatenate the historical data
        print('Concatenating...')
        tasmax_data_126 = xr.concat([tasmax_data_hist, tasmax_data_126], dim='year')
        tasmax_data_534 = xr.concat([tasmax_data_hist, tasmax_data_534], dim='year')
        print('Concatenated.')
        
        
        # Regrid to lower resolution
        ds_in = tasmax_data_126.to_dataset(name='tasmax')
        regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
        regridder  # print basic regridder information.
        tasmax_data_126 = regridder(tasmax_data_126)   
        tasmax_data_534 = regridder(tasmax_data_534)   
        
        
        # Timeseries of global-avg tasmax
        weights = np.cos(np.deg2rad(tasmax_data_126['lat']))
        tasmax_data_126_gm = (tasmax_data_126*weights).sum('lat').mean('lon')/np.sum(weights) 
        tasmax_data_534_gm = (tasmax_data_534*weights).sum('lat').mean('lon')/np.sum(weights) 
    
        # figtasmaxTS = generic_timeseries_comp_max(tasmax_data_126_gm, tasmax_data_534_gm, 
        #                                     figi, scenarios, ['blue','red'], 
        #                                     'Global-average tasmax', [1,1])
    
        # figi+=1 
        time.sleep(1)
        figi+=1 
        
        # compPeriod = [2280,2300]
        # compPeriod = [2147,2176]
        # Use the identified year when the MMM GWL is equal across 126 and 534
        # eqYearsMMM_match126_534 = xr.open_dataarray(tasDir+'eqYearsAll_MMM_match126-534_BLadj_ext.nc')
        # compPeriod = [int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])-10,int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])+10]
        
        # Create another dataarray with the 20-year climate for each model, centred 
        # on the falling period when GWLs are equal between 126 and 534.
        
        # Load the years of equal GWL and then save the tasmaxs in a new dataarray
        tasmax_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                          coords=[scenarios,commonMods,tasmax_data_126.lat, tasmax_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            tasmaxArr_126 = tasmax_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            tasmaxArr_534 = tasmax_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            tasmax_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = tasmaxArr_126
            tasmax_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = tasmaxArr_534
        
        # Repeat for the rising period
        tasmax_data_eqGWL_r = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                          coords=[scenarios,commonMods,tasmax_data_126.lat, tasmax_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_r_126 = int(compPeriods.loc[dict(scenario='ssp126',period='rise')])
            Yr_r_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='rise')])
            
            tasmaxArr_126 = tasmax_data_126.loc[dict(model=thisMod,year=slice(Yr_r_126-(binWidth-1)/2,Yr_r_126+(binWidth-1)/2))].mean('year')
            tasmaxArr_534 = tasmax_data_534.loc[dict(model=thisMod,year=slice(Yr_r_534-(binWidth-1)/2,Yr_r_534+(binWidth-1)/2))].mean('year')
            
            tasmax_data_eqGWL_r.loc[dict(scenario='ssp126', model=thisMod)] = tasmaxArr_126
            tasmax_data_eqGWL_r.loc[dict(scenario='ssp534-over', model=thisMod)] = tasmaxArr_534
    
    
        # # Plot the difference between the two scenarios - rising period
        # fig = basic_plotter_plusDiff(tasmax_data_eqGWL_r.loc[dict(scenario='ssp126')], 
        #                               tasmax_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
        #                               np.arange(-1.5,1.51,0.1), mpl.cm.RdBu_r, figi, 
        #                               'tasmax: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', True, 0.6)
        # figi+=1
        # if figSave:
        #     fig.savefig(plotOutPathPaper+'tasmax_global-GWL_0.6agree_'+str(targetGWL)+'_rising.svg')
        
        # Plot the difference between the two scenarios
        fig = basic_plotter_plusDiff(tasmax_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      tasmax_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-1.5,1.51,0.1), mpl.cm.RdBu_r, figi, 
                                      'SSP5-3.4-OS tasmax - SSP1-2.6 tasmax at '+GWL_label, 
                                      True, 0.6, False, False, False, True, '$\degree$C')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'tasmax_global_534-126_0.6agree_'+str(targetGWL)+'.svg')
        
        if singleModPlot:
            for thisMod in tasmax_data_eqGWL_f.model.values:
                print(thisMod)
                fig = basic_plotter_plusDiff(tasmax_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)], 
                                              tasmax_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)], 
                                              np.arange(-1.5,1.51,0.1), mpl.cm.RdBu_r, figi, 
                                              'tasmax: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling) - '+thisMod)
                figi+=1
            
        # Now do the pre-post overshoot difference by scenario
        fig = basic_plotter_plusDiff(tasmax_data_eqGWL_r.loc[dict(scenario='ssp126')], 
                                      tasmax_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      np.arange(-1.5,1.51,0.1), mpl.cm.RdBu_r, figi, 
                                      'SSP1-2.6, $\Delta$tasmax at '+GWL_label, True, 0.6, 
                                      False, False, False, True, '$\degree$C')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'tasmax_global_ssp126_0.6agree_'+str(targetGWL)+'.svg')
    
        fig = basic_plotter_plusDiff(tasmax_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
                                      tasmax_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-1.5,1.51,0.1), mpl.cm.RdBu_r, figi, 
                                      'SSP5-3.4-OS, $\Delta$tasmax at '+GWL_label, True, 0.6, 
                                      False, False, False, True, '$\degree$C')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'tasmax_global_ssp534_0.6agree_'+str(targetGWL)+'.svg')
        
        
        # Regional-average tasmax
        # Store the regional-average tasmax values for plotting
        labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                  'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        tasmax_regArr = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
                                coords=[scenarios, theseCommonMods, labels, np.arange(1850,2301)])
        for thisScen in scenarios:
            if thisScen == 'ssp126':
                tasmaxArr_orig = tasmax_data_126
            elif thisScen == 'ssp534-over':
                tasmaxArr_orig = tasmax_data_534
            # tasmaxArr_orig = xr.open_dataarray(tasmaxDir+'MM_tasmax_1Ens_dayAnnMax_'+thisScen+'_ext.nc')
            # tasmaxArr_orig = tasmaxArr_orig.loc[dict(model=theseCommonMods)]
            
            # Regrid to lower resolution
            ds_in = tasmaxArr_orig.to_dataset(name='tasmax')
            regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
            regridder  # print basic regridder information.
            tasmaxArr = regridder(tasmaxArr_orig)    
            
            # "Continent"-average tasmax
            tasmax_NAme = regional_avg(tasmaxArr, '', maskNAme)
            tasmax_SAme = regional_avg(tasmaxArr, '', maskSAme)
            tasmax_NAfM = regional_avg(tasmaxArr, '', maskNAfM)
            tasmax_SAfr = regional_avg(tasmaxArr, '', maskSAfr)
            tasmax_Euro = regional_avg(tasmaxArr, '', maskEuro)
            tasmax_CNEA = regional_avg(tasmaxArr, '', maskCNEA)
            tasmax_SSEA = regional_avg(tasmaxArr, '', maskSSEA)
            tasmax_Aust = regional_avg(tasmaxArr, '', maskAust)
            
            # Combine into single datasets
            labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                      'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
    
            tasmax_reg_all = xr.concat([tasmax_NAme, tasmax_SAme, tasmax_NAfM, tasmax_SAfr,
                                     tasmax_Euro, tasmax_CNEA, tasmax_SSEA, tasmax_Aust],
                                     'region')
            tasmax_reg_all = tasmax_reg_all.assign_coords({'region':labels})
            
            tasmax_regArr.loc[dict(scenario=thisScen)] = tasmax_reg_all.loc[dict(year=slice(1850,2300))].transpose('model','region','year')
            
        # # Now do by region (in C, not K)
        # for thisReg in tasmax_regArr.region.values:
        #     print(thisReg)
        #     figtasmaxTS = generic_timeseries_comp_max(tasmax_regArr.loc[dict(scenario='ssp126', region=thisReg)]+K2C, 
        #                                           tasmax_regArr.loc[dict(scenario='ssp534-over', region=thisReg)]+K2C, 
        #                                           figi, scenarios, ['blue','red'], 
        #                                           thisReg+' - average tasmax', [1,1])
        #     figi+=1
        
        
        # tasmax_anom_126_gm = tasmax_data_126_gm - tasmax_data_126_gm.loc[dict(year=slice(1850,1900))].mean('year')
        # tasmax_anom_534_gm = tasmax_data_534_gm - tasmax_data_534_gm.loc[dict(year=slice(1850,1900))].mean('year')
        
        # figtasmaxTS = generic_timeseries_comp_smooth(tasmax_anom_126_gm, tasmax_anom_534_gm, 
        #                                              figi, scenarios, ['blue','red'], 
        #                                              'Global-average tasmax', [1,1])
    
    
        tasmax_anom_126 = tasmax_data_126 - tasmax_data_126.loc[dict(year=slice(1850,1900))].mean('year')
        tasmax_anom_126_gm = (tasmax_anom_126*weights).sum('lat').mean('lon')/np.sum(weights) 
        tasmax_anom_534 = tasmax_data_534 - tasmax_data_534.loc[dict(year=slice(1850,1900))].mean('year')
        tasmax_anom_534_gm = (tasmax_anom_534*weights).sum('lat').mean('lon')/np.sum(weights) 
        
        figtasmaxTS = generic_timeseries_comp_smooth(tasmax_anom_126_gm, tasmax_anom_534_gm, 
                                                     figi, scenarios, ['blue','red'], 
                                                     'Global-average tasmax anomaly ($\degree$C)', 
                                                     [1850,2300,-0.5,3.5], 1860, 'upper right')
        if figSave and targetGWL=='commonMin':
            figtasmaxTS.savefig(plotOutPathPaper+'tasmax_ts.svg')
        figi+=1
        
    
        # # Now check global averages against historical to look for discontinuities
        # tasmax_data_hist = xr.open_dataarray(tasmaxDir+'MM_tasmax_1Ens_dayAnnMax_historical.nc') 
        
        # weights = np.cos(np.deg2rad(tasmax_data_hist['lat']))
        # tasmax_data_hist_gm = (tasmax_data_hist*weights).sum('lat').mean('lon')/np.sum(weights) 
        # tasmax_data_126_gm = (tasmax_data_126*weights).sum('lat').mean('lon')/np.sum(weights) 
        # tasmax_data_534_gm = (tasmax_data_534*weights).sum('lat').mean('lon')/np.sum(weights) 
        
        
        # print(theseCommonMods)
        # print(tasmax_data_hist.model.values)
        # for thisMod in tasmax_data_hist.model.values:
        #     fig = plt.figure(figsize=(10,5))
        #     ax = plt.subplot(111)
        #     ax.plot(tasmax_data_hist_gm.year, tasmax_data_hist_gm.loc[dict(model=thisMod)].rolling(year=binWidth, center=True).mean(), color='black')
        #     ax.plot(tasmax_data_126_gm.year, tasmax_data_126_gm.loc[dict(model=thisMod)].rolling(year=binWidth, center=True).mean(), color='blue')
        #     ax.plot(tasmax_data_534_gm.year, tasmax_data_534_gm.loc[dict(model=thisMod)].rolling(year=binWidth, center=True).mean(), color='red')
        #     ax.set_title(thisMod)
            
            
        # # Regional-average tasmax
        # # Store the regional-average tasmax values for plotting
        # tasmax_regArr_hist = xr.DataArray(data=np.nan, dims=['model','region','year'],
        #                         coords=[tasmax_data_hist.model.values, labels, np.arange(1850,2015)])
        # # Regrid to lower resolution
        # ds_in = tasmax_data_hist.to_dataset(name='tasmax')
        # regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
        # regridder  # print basic regridder information.
        # tasmaxArr = regridder(tasmax_data_hist)    
        
        # # "Continent"-average tasmax
        # tasmax_NAme = regional_avg(tasmaxArr, '', maskNAme)
        # tasmax_SAme = regional_avg(tasmaxArr, '', maskSAme)
        # tasmax_NAfM = regional_avg(tasmaxArr, '', maskNAfM)
        # tasmax_SAfr = regional_avg(tasmaxArr, '', maskSAfr)
        # tasmax_Euro = regional_avg(tasmaxArr, '', maskEuro)
        # tasmax_CNEA = regional_avg(tasmaxArr, '', maskCNEA)
        # tasmax_SSEA = regional_avg(tasmaxArr, '', maskSSEA)
        # tasmax_Aust = regional_avg(tasmaxArr, '', maskAust)
        
        # # Combine into single datasets
        # tasmax_reg_all = xr.concat([tasmax_NAme, tasmax_SAme, tasmax_NAfM, tasmax_SAfr,
        #                             tasmax_Euro, tasmax_CNEA, tasmax_SSEA, tasmax_Aust],
        #                            'region')
        # tasmax_reg_all = tasmax_reg_all.assign_coords({'region':labels})
        
        # tasmax_regArr_hist = tasmax_reg_all.loc[dict(year=slice(1850,2014))].transpose('model','region','year')
        
        # # Plot the timeseries
        # for thisReg in tasmax_regArr.region.values:
        #     print(thisReg)
        #     for thisMod in tasmax_data_hist.model.values:
        #         fig = plt.figure(figsize=(10,5))
        #         ax = plt.subplot(111)
        #         ax.plot(tasmax_regArr_hist.year, tasmax_regArr_hist.loc[dict(model=thisMod, region=thisReg)], color='black')
        #         ax.plot(tasmax_regArr.year, tasmax_regArr.loc[dict(scenario='ssp126', model=thisMod, region=thisReg)], color='blue')
        #         ax.plot(tasmax_regArr.year, tasmax_regArr.loc[dict(scenario='ssp534-over', model=thisMod, region=thisReg)], color='red')
        #         ax.set_title(thisReg+': '+thisMod)
                
        #     # Plot the timeseries
        #     for thisMod in tasmax_data_hist.model.values:
        #         fig = plt.figure(figsize=(10,5))
        #         ax = plt.subplot(111)
        #         ax.plot(tasmax_regArr_hist.year, tasmax_regArr_hist.loc[dict(model=thisMod, region=thisReg)].rolling(year=binWidth, center=True).mean(), color='black')
        #         ax.plot(tasmax_regArr.year, tasmax_regArr.loc[dict(scenario='ssp126', model=thisMod, region=thisReg)].rolling(year=binWidth, center=True).mean(), color='blue')
        #         ax.plot(tasmax_regArr.year, tasmax_regArr.loc[dict(scenario='ssp534-over', model=thisMod, region=thisReg)].rolling(year=binWidth, center=True).mean(), color='red')
        #         ax.set_title(thisReg+': '+thisMod)
            
        
        
        
    
    
    if 'Rx1d' in plotVars:
        print('Rx1d')
        
        Rx1d_data_126 = xr.open_dataarray(Rx1dDir+'MM_pr_1Ens_Rx1d_ssp126_ext_cons.nc')
        Rx1d_data_534 = xr.open_dataarray(Rx1dDir+'MM_pr_1Ens_Rx1d_ssp534-over_ext_cons.nc')
        Rx1d_data_hist = xr.open_dataarray(Rx1dDir+'MM_pr_1Ens_Rx1d_historical_cons.nc') 
        # Trim the model list
        Rx1d_data_126 = Rx1d_data_126.loc[dict(model=list(set(Rx1d_data_126.model.values)&set(commonMods)&set(Rx1d_data_534.model.values)))]
        Rx1d_data_534 = Rx1d_data_534.loc[dict(model=list(set(Rx1d_data_534.model.values)&set(commonMods)&set(Rx1d_data_126.model.values)))]
        Rx1d_data_126 = Rx1d_data_126.sortby('model')
        Rx1d_data_534 = Rx1d_data_534.sortby('model')
        
        theseCommonMods = Rx1d_data_126.model.values
        Rx1d_data_hist = Rx1d_data_hist.loc[dict(model=theseCommonMods)]
    
        # Concatenate the historical data
        print('Concatenating...')
        Rx1d_data_126 = xr.concat([Rx1d_data_hist, Rx1d_data_126], dim='year')
        Rx1d_data_534 = xr.concat([Rx1d_data_hist, Rx1d_data_534], dim='year')
        print('Concatenated.')
        
        # Overwrite CESM2-WACCM data for 2300 because it only has Jan 1st data
        Rx1d_data_126.loc[dict(model='CESM2-WACCM',year=2300)]=np.nan
        Rx1d_data_534.loc[dict(model='CESM2-WACCM',year=2300)]=np.nan
        
        
        # Regrid to lower resolution
        ds_in = Rx1d_data_126.to_dataset(name='Rx1d')
        regridder = xe.Regridder(ds_in, ds_out, 'conservative', periodic=True) #interpMethod, periodic=True) 
        regridder  # print basic regridder information.
        Rx1d_data_126 = regridder(Rx1d_data_126)   
        Rx1d_data_534 = regridder(Rx1d_data_534)   
        
        
        
        # compPeriod = [2280,2300]
        # compPeriod = [2147,2176]
        # Use the identified year when the MMM GWL is equal across 126 and 534
        # eqYearsMMM_match126_534 = xr.open_dataarray(tasDir+'eqYearsAll_MMM_match126-534_BLadj_ext.nc')
        # compPeriod = [int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])-10,int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])+10]
        
        # Create another dataarray with the 20-year climate for each model, centred 
        # on the falling period when GWLs are equal between 126 and 534.
        
        # Load the years of equal GWL and then save the Rx1ds in a new dataarray
        Rx1d_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,commonMods,Rx1d_data_126.lat, Rx1d_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            Rx1dArr_126 = Rx1d_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            Rx1dArr_534 = Rx1d_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            Rx1d_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = Rx1dArr_126
            Rx1d_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = Rx1dArr_534
        
        # Repeat for the rising period
        Rx1d_data_eqGWL_r = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,commonMods,Rx1d_data_126.lat, Rx1d_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_r_126 = int(compPeriods.loc[dict(scenario='ssp126',period='rise')])
            Yr_r_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='rise')])
            
            Rx1dArr_126 = Rx1d_data_126.loc[dict(model=thisMod,year=slice(Yr_r_126-(binWidth-1)/2,Yr_r_126+(binWidth-1)/2))].mean('year')
            Rx1dArr_534 = Rx1d_data_534.loc[dict(model=thisMod,year=slice(Yr_r_534-(binWidth-1)/2,Yr_r_534+(binWidth-1)/2))].mean('year')
            
            Rx1d_data_eqGWL_r.loc[dict(scenario='ssp126', model=thisMod)] = Rx1dArr_126
            Rx1d_data_eqGWL_r.loc[dict(scenario='ssp534-over', model=thisMod)] = Rx1dArr_534
        
        
        # # Plot the difference between the two scenarios - rising period
        # fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_r.loc[dict(scenario='ssp126')], 
        #                               Rx1d_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
        #                               np.arange(-20,20.01,0.1), mpl.cm.BrBG, figi, 
        #                               'Rx1d: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', True, 0.7, False, True, True)
        # figi+=1
        # fig.savefig(plotOutPathPaper+'Rx1d_global-GWL_0.7agree_'+str(targetGWL)+'_rising.svg')
        
        
        # Plot the difference between the two scenarios
        fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      Rx1d_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-20,20.01,0.1), mpl.cm.BrBG, figi, 
                                      'Rx1d: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling)', 
                                      True, 0.7, False, True, True)
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'Rx1d_global_0.7agree_534-126'+str(targetGWL)+'.svg')
        
        
        # Same again with absolute values
        fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_f.loc[dict(scenario='ssp126')]*prConv, 
                                      Rx1d_data_eqGWL_f.loc[dict(scenario='ssp534-over')]*prConv, 
                                      np.arange(-8,8.01,0.1), mpl.cm.BrBG, figi, 
                                      'ssp534 Rx1day - ssp126 Rx1day at '+GWL_label, 
                                      True, 0.7, False, False, False, True, 'mm/day')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'Rx1d_global_abs_0.7agree_534-126'+str(targetGWL)+'.svg')
        
        
        # for thisMod in Rx1d_data_eqGWL_f.model.values:
        #     print(thisMod)
        #     fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)], 
        #                                   Rx1d_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)], 
        #                                   np.arange(-20,20.01,0.1), mpl.cm.BrBG, figi, 
        #                                   'Rx1d: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling) - '+thisMod, False, '', False, True, False)
        #     figi+=1
    
    
        # Try without MRI (which has an eqYr of 2013)
        # testMods =  ['ACCESS-ESM1-5','CESM2-WACCM','CanESM5','EC-Earth3-Veg','IPSL-CM6A-LR','MIROC-ES2L']   
    
        
        # Now do the pre-post overshoot difference by scenario
        fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_r.loc[dict(scenario='ssp126')], 
                                      Rx1d_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      np.arange(-20,20.01,0.1), mpl.cm.BrBG, figi, 
                                      'ssp126, $\Delta$Rx1d at '+GWL_label, 
                                      True, 0.7, False, True)
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'Rx1d_global_0.7agree_ssp126_'+str(targetGWL)+'.svg')
    
        fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
                                      Rx1d_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-20,20.01,0.1), mpl.cm.BrBG, figi, 
                                      'ssp534, $\Delta$Rx1d at '+GWL_label, 
                                      True, 0.7, False, True)
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'Rx1d_global_0.7agree_ssp534_'+str(targetGWL)+'.svg')
    
        # Same again, with absolute values instead of % change
        fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_r.loc[dict(scenario='ssp126')]*prConv, 
                                      Rx1d_data_eqGWL_f.loc[dict(scenario='ssp126')]*prConv, 
                                      np.arange(-8,8.01,0.1), mpl.cm.BrBG, figi, 
                                      'ssp126, $\Delta$Rx1d at '+GWL_label, 
                                      True, 0.7, False, False, False, True, 'mm/day')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'Rx1d_global_abs_0.7agree_ssp126_'+str(targetGWL)+'.svg')
    
        fig = basic_plotter_plusDiff(Rx1d_data_eqGWL_r.loc[dict(scenario='ssp534-over')]*prConv, 
                                      Rx1d_data_eqGWL_f.loc[dict(scenario='ssp534-over')]*prConv, 
                                      np.arange(-8,8.01,0.1), mpl.cm.BrBG, figi, 
                                      'ssp534, $\Delta$Rx1d at '+GWL_label, 
                                      True, 0.7, False, False, False, True, 'mm/day')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'Rx1d_global_abs_0.7agree_ssp534_'+str(targetGWL)+'.svg')
    
    
    
        # # Again, with the older function
        # fig23b = difference_plotter_gwl(Rx1d_data_534, binWidth, np.arange(-1e-4,1.01e-4,1e-6), 
        #                                 mpl.cm.BrBG, 'MMM % change in Rx1d at '+str(targetGWL), 
        #                                 figi, False, 0.1, True, 0.75, 'ssp534-over', 
        #                                 True, False) 
    
    
        # Timeseries of global-avg Rx1d
        weights = np.cos(np.deg2rad(Rx1d_data_126['lat']))
        Rx1d_data_126_gm = (Rx1d_data_126*weights).sum('lat').mean('lon')/np.sum(weights) 
        Rx1d_data_534_gm = (Rx1d_data_534*weights).sum('lat').mean('lon')/np.sum(weights) 
        
        # Bodge fix
        # Rx1d_data_126_gm.loc[dict(model='ACCESS-ESM1-5', year=slice(2015,2064))] = np.nan
        
        figRx1dTS = generic_timeseries_comp_smooth(Rx1d_data_126_gm*prConv, 
                                                   Rx1d_data_534_gm*prConv, 
                                                   figi, scenarios, ['blue','red'], 
                                                   'Global-avg Rx1d (mm/day)', [1850,2300,32,60], 1855)
        if figSave and targetGWL=='commonMin':
            figRx1dTS.savefig(plotOutPathPaper+'Rx1d_ts.svg')
        figi+=1
        
        
        # Now plot the anomaly
        Rx1d_anom_126 = Rx1d_data_126 - Rx1d_data_126.loc[dict(year=slice(1850,1900))].mean('year')
        Rx1d_anom_126_gm = (Rx1d_anom_126*weights).sum('lat').mean('lon')/np.sum(weights) 
        Rx1d_anom_534 = Rx1d_data_534 - Rx1d_data_534.loc[dict(year=slice(1850,1900))].mean('year')
        Rx1d_anom_534_gm = (Rx1d_anom_534*weights).sum('lat').mean('lon')/np.sum(weights) 
        
        # Convert zero vals to nan
        Rx1d_anom_126_gm = Rx1d_anom_126_gm.where(Rx1d_anom_126_gm!=0.0, other=np.nan)
        Rx1d_anom_534_gm = Rx1d_anom_534_gm.where(Rx1d_anom_534_gm!=0.0, other=np.nan)
        
        figRx1dTS = generic_timeseries_comp_smooth(Rx1d_anom_126_gm*prConv, 
                                                   Rx1d_anom_534_gm*prConv, 
                                                   figi, scenarios, ['blue','red'], 
                                                   'Global-avg Rx1d anomaly (mm/day)', [1850,2300,-1,10.5], 1860)
        if figSave and targetGWL=='commonMin':
            figRx1dTS.savefig(plotOutPathPaper+'Rx1d_anom_ts.svg')
        figi+=1
        

            
        
    
        # # Regional-average Rx1d
        # # Store the regional-average Rx1d values for plotting
        # labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
        #           'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        # Rx1d_regArr = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
        #                         coords=[scenarios, theseCommonMods, labels, np.arange(1850,2301)])
        # for thisScen in scenarios:
        #     if thisScen == 'ssp126':
        #         Rx1dArr_orig = Rx1d_data_126
        #     elif thisScen == 'ssp534-over':
        #         Rx1dArr_orig = Rx1d_data_534
        #     # Rx1dArr_orig = xr.open_dataarray(Rx1dDir+'MM_Rx1d_1Ens_dayAnnMax_'+thisScen+'_ext.nc')
        #     # Rx1dArr_orig = Rx1dArr_orig.loc[dict(model=theseCommonMods)]
            
        #     # Regrid to lower resolution
        #     ds_in = Rx1dArr_orig.to_dataset(name='Rx1d')
        #     regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
        #     regridder  # print basic regridder information.
        #     Rx1dArr = regridder(Rx1dArr_orig)    
            
        #     # "Continent"-average Rx1d
        #     Rx1d_NAme = regional_avg(Rx1dArr, '', maskNAme)
        #     Rx1d_SAme = regional_avg(Rx1dArr, '', maskSAme)
        #     Rx1d_NAfM = regional_avg(Rx1dArr, '', maskNAfM)
        #     Rx1d_SAfr = regional_avg(Rx1dArr, '', maskSAfr)
        #     Rx1d_Euro = regional_avg(Rx1dArr, '', maskEuro)
        #     Rx1d_CNEA = regional_avg(Rx1dArr, '', maskCNEA)
        #     Rx1d_SSEA = regional_avg(Rx1dArr, '', maskSSEA)
        #     Rx1d_Aust = regional_avg(Rx1dArr, '', maskAust)
            
        #     # Combine into single datasets
        #     labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
        #               'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
    
        #     Rx1d_reg_all = xr.concat([Rx1d_NAme, Rx1d_SAme, Rx1d_NAfM, Rx1d_SAfr,
        #                              Rx1d_Euro, Rx1d_CNEA, Rx1d_SSEA, Rx1d_Aust],
        #                              'region')
        #     Rx1d_reg_all = Rx1d_reg_all.assign_coords({'region':labels})
            
        #     Rx1d_regArr.loc[dict(scenario=thisScen)] = Rx1d_reg_all.loc[dict(year=slice(1850,2300))].transpose('model','region','year')
            
        # # Now do by region (in C, not K)
        # for thisReg in Rx1d_regArr.region.values:
        #     print(thisReg)
        #     figRx1dTS = generic_timeseries_comp_smooth(Rx1d_regArr.loc[dict(scenario='ssp126', region=thisReg)]+K2C, 
        #                                           Rx1d_regArr.loc[dict(scenario='ssp534-over', region=thisReg)]+K2C, 
        #                                           figi, scenarios, ['blue','red'], 
        #                                           thisReg+' - average Rx1d', [1,1])
        #     figi+=1
    
    
    
    
    
    
    
    
    
    if 'Rx5d' in plotVars:
        print('Rx5d')
        
        Rx5d_data_126 = xr.open_dataarray(Rx5dDir+'MM_pr_1Ens_Rx5d_ssp126_ext.nc')
        Rx5d_data_534 = xr.open_dataarray(Rx5dDir+'MM_pr_1Ens_Rx5d_ssp534-over_ext.nc')
        # Trim the model list
        Rx5d_data_126 = Rx5d_data_126.loc[dict(model=list(set(Rx5d_data_126.model.values)&set(commonMods)&set(Rx5d_data_534.model.values)))]
        Rx5d_data_534 = Rx5d_data_534.loc[dict(model=list(set(Rx5d_data_534.model.values)&set(commonMods)&set(Rx5d_data_126.model.values)))]
        
        theseCommonMods = Rx5d_data_126.model.values
        
        # compPeriod = [2280,2300]
        # compPeriod = [2147,2176]
        # Use the identified year when the MMM GWL is equal across 126 and 534
        # eqYearsMMM_match126_534 = xr.open_dataarray(tasDir+'eqYearsAll_MMM_match126-534_BLadj_ext.nc')
        # compPeriod = [int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])-10,int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])+10]
        
        # Create another dataarray with the 20-year climate for each model, centred 
        # on the falling period when GWLs are equal between 126 and 534.
        
        # Load the years of equal GWL and then save the Rx5ds in a new dataarray
        Rx5d_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                         coords=[scenarios,commonMods,Rx5d_data_126.lat, Rx5d_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            Rx5dArr_126 = Rx5d_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            Rx5dArr_534 = Rx5d_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            Rx5d_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = Rx5dArr_126
            Rx5d_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = Rx5dArr_534
        
        # Plot the difference between the two scenarios
        fig = basic_plotter_plusDiff(Rx5d_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      Rx5d_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-2.5e-4,2.51e-4,1e-6), mpl.cm.BrBG, figi, 
                                      'Rx5d: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling, '+str(targetGWL)+')', True, 0.5)
        figi+=1
        fig.savefig(plotOutPathPaper+'Rx5d_global-GWL_0.5agree_'+str(targetGWL)+'.svg')
        
        for thisMod in Rx5d_data_eqGWL_f.model.values:
            print(thisMod)
            fig = basic_plotter_plusDiff(Rx5d_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)], 
                                          Rx5d_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)], 
                                          np.arange(-2.5e-4,2.51e-4,1e-6), mpl.cm.BrBG, figi, 
                                          'Rx5d: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling, '+str(targetGWL)+') - '+thisMod)
            figi+=1
        
        
    
    
    # tasstd - annual standard deviation in daily average temperatures
    if 'tasstd' in plotVars:
        print('tasstd')
        
        tasstd_data_126 = xr.open_dataarray(tasstdDir+'MM_tas_1Ens_dayStdev_ssp126_ext.nc')
        tasstd_data_534 = xr.open_dataarray(tasstdDir+'MM_tas_1Ens_dayStdev_ssp534-over_ext.nc')
        # Trim the model list
        tasstd_data_126 = tasstd_data_126.loc[dict(model=list(set(tasstd_data_126.model.values)&set(commonMods)&set(tasstd_data_534.model.values)))]
        tasstd_data_534 = tasstd_data_534.loc[dict(model=list(set(tasstd_data_534.model.values)&set(commonMods)&set(tasstd_data_126.model.values)))]
        
        theseCommonMods = np.sort(tasstd_data_126.model.values)
        
        # Regrid to lower resolution
        ds_in = tasstd_data_126.to_dataset(name='tasstd')
        regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
        regridder  # print basic regridder information.
        tasstd_data_126 = regridder(tasstd_data_126)   
        tasstd_data_534 = regridder(tasstd_data_534)   
        
        # Timeseries of global-avg tasstd
        weights = np.cos(np.deg2rad(tasstd_data_126['lat']))
        tasstd_data_126_gm = (tasstd_data_126*weights).sum('lat').mean('lon')/np.sum(weights) 
        tasstd_data_534_gm = (tasstd_data_534*weights).sum('lat').mean('lon')/np.sum(weights) 
    
        figtasstdTS = generic_timeseries_comp_smooth(tasstd_data_126_gm.loc[dict(year=slice(2015,2299))], tasstd_data_534_gm.loc[dict(year=slice(2015,2299))], 
                                            figi, scenarios, ['blue','red'], 
                                            'Global-average tasstd', [1,1])
        figi += 1
        time.sleep(1)
        figi+=1 
        
        ## compPeriod = [2280,2300]
        ## compPeriod = [2147,2176]
        ## Use the identified year when the MMM GWL is equal across 126 and 534
        ## eqYearsMMM_match126_534 = xr.open_dataarray(tasDir+'eqYearsAll_MMM_match126-534_BLadj_ext.nc')
        ## compPeriod = [int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])-10,int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])+10]
        
        # Create another dataarray with the 20-year climate for each model, centred 
        # on the falling period when GWLs are equal between 126 and 534.
        
        # Load the years of equal GWL and then save the tasstds in a new dataarray
        tasstd_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                          coords=[scenarios,commonMods,tasstd_data_126.lat, tasstd_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            tasstdArr_126 = tasstd_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            tasstdArr_534 = tasstd_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            tasstd_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = tasstdArr_126
            tasstd_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = tasstdArr_534
        
        # Repeat for the rising period
        tasstd_data_eqGWL_r = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                          coords=[scenarios,commonMods,tasstd_data_126.lat, tasstd_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_r_126 = int(compPeriods.loc[dict(scenario='ssp126',period='rise')])
            Yr_r_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='rise')])
            
            tasstdArr_126 = tasstd_data_126.loc[dict(model=thisMod,year=slice(Yr_r_126-(binWidth-1)/2,Yr_r_126+(binWidth-1)/2))].mean('year')
            tasstdArr_534 = tasstd_data_534.loc[dict(model=thisMod,year=slice(Yr_r_534-(binWidth-1)/2,Yr_r_534+(binWidth-1)/2))].mean('year')
            
            tasstd_data_eqGWL_r.loc[dict(scenario='ssp126', model=thisMod)] = tasstdArr_126
            tasstd_data_eqGWL_r.loc[dict(scenario='ssp534-over', model=thisMod)] = tasstdArr_534
    
    
        # Plot the difference between the two scenarios - rising period
        fig = basic_plotter_plusDiff(tasstd_data_eqGWL_r.loc[dict(scenario='ssp126')], 
                                      tasstd_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-1,1.01,0.1), mpl.cm.PuOr_r, figi, 
                                      'tasstd: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', True, 0.7)
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'tasstd_global-GWL_0.7agree_'+str(targetGWL)+'_rising.svg')
        
        # Plot the difference between the two scenarios
        fig = basic_plotter_plusDiff(tasstd_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      tasstd_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-1,1.01,0.1), mpl.cm.PuOr_r, figi, 
                                      'ssp534 stdev$_{tas}$ - ssp126 stdev$_{tas}$ at '+GWL_label, 
                                      True, 0.7, False, False, False, True, '$\degree$C')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'tasstd_global_0.7agree_'+str(targetGWL)+'.svg')
        
        if singleModPlot:
            for thisMod in tasstd_data_eqGWL_f.model.values:
                print(thisMod)
                fig = basic_plotter_plusDiff(tasstd_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)], 
                                              tasstd_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)], 
                                              np.arange(-1,1.01,0.1), mpl.cm.PuOr_r, figi, 
                                              'tasstd: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling) - '+thisMod)
                figi+=1
            
        # Now do the pre-post overshoot difference by scenario
        fig = basic_plotter_plusDiff(tasstd_data_eqGWL_r.loc[dict(scenario='ssp126')], 
                                      tasstd_data_eqGWL_f.loc[dict(scenario='ssp126')], 
                                      np.arange(-1,1.01,0.1), mpl.cm.PuOr_r, figi, 
                                      'ssp126, $\Delta$stdev$_{tas}$ at '+GWL_label, 
                                      True, 0.7, False, False, False, True, '$\degree$C')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'tasstd_global_0.7agree_ssp126_'+str(targetGWL)+'.svg')
    
        fig = basic_plotter_plusDiff(tasstd_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
                                      tasstd_data_eqGWL_f.loc[dict(scenario='ssp534-over')], 
                                      np.arange(-1,1.01,0.1), mpl.cm.PuOr_r, figi, 
                                      'ssp534, $\Delta$stdev$_{tas}$ at '+GWL_label, 
                                      True, 0.7, False, False, False, True, '$\degree$C')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'tasstd_global_0.7agree_ssp534_'+str(targetGWL)+'.svg')
        
        
        # Regional-average tasstd
        # Store the regional-average tasstd values for plotting
        labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                  'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        tasstd_regArr = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
                                coords=[scenarios, theseCommonMods, labels, np.arange(2015,2301)])
        for thisScen in scenarios:
            tasstdArr_orig = xr.open_dataarray(tasstdDir+'MM_tas_1Ens_dayStdev_'+thisScen+'_ext.nc')
            tasstdArr_orig = tasstdArr_orig.loc[dict(model=theseCommonMods)]
            
            # Regrid to lower resolution
            ds_in = tasstdArr_orig.to_dataset(name='tasstd')
            regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
            regridder  # print basic regridder information.
            tasstdArr = regridder(tasstdArr_orig)    
            
            # "Continent"-average tasstd
            tasstd_NAme = regional_avg(tasstdArr, '', maskNAme)
            tasstd_SAme = regional_avg(tasstdArr, '', maskSAme)
            tasstd_NAfM = regional_avg(tasstdArr, '', maskNAfM)
            tasstd_SAfr = regional_avg(tasstdArr, '', maskSAfr)
            tasstd_Euro = regional_avg(tasstdArr, '', maskEuro)
            tasstd_CNEA = regional_avg(tasstdArr, '', maskCNEA)
            tasstd_SSEA = regional_avg(tasstdArr, '', maskSSEA)
            tasstd_Aust = regional_avg(tasstdArr, '', maskAust)
            
            # Combine into single datasets
            labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                      'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
    
            tasstd_reg_all = xr.concat([tasstd_NAme, tasstd_SAme, tasstd_NAfM, tasstd_SAfr,
                                     tasstd_Euro, tasstd_CNEA, tasstd_SSEA, tasstd_Aust],
                                     'region')
            tasstd_reg_all = tasstd_reg_all.assign_coords({'region':labels})
            
            tasstd_regArr.loc[dict(scenario=thisScen)] = tasstd_reg_all.loc[dict(year=slice(2015,2300))].transpose('model','region','year')
            
        # Now do by region (in C, not K)
        for thisReg in tasstd_regArr.region.values:
            print(thisReg)
            figtasstdTS = generic_timeseries_comp_smooth(tasstd_regArr.loc[dict(scenario='ssp126', region=thisReg)]+K2C, 
                                                  tasstd_regArr.loc[dict(scenario='ssp534-over', region=thisReg)]+K2C, 
                                                  figi, scenarios, ['blue','red'], 
                                                  thisReg+' - average tasstd', [1,1])
            figi+=1
        
        
        # tas-std hysteresis plots
        
        # Load tas data
        
        temp_data_126 = xr.open_dataarray(tasDir+'MM_tas_1ens_ssp126_ext.nc')
        temp_data_534 = xr.open_dataarray(tasDir+'MM_tas_1ens_ssp534-over_ext.nc')
        # Trim the model list
        temp_data_126 = temp_data_126.loc[dict(model=theseCommonMods)]
        temp_data_534 = temp_data_534.loc[dict(model=theseCommonMods)]
        
        tasArr = xr.concat([temp_data_126, temp_data_534],'scenario')
        tasArr = tasArr.assign_coords({'scenario':scenarios})
        
        # Trim the years
        tasArr = tasArr.loc[dict(year=slice(2015,2300))]
        
        # First plot global average
        weights = np.cos(np.deg2rad(tasArr['lat']))
        tasArr_gm = (tasArr*weights).sum('lat').mean('lon')/np.sum(weights) 
        
        # Convert zero values to nan
        tasArr_gm = tasArr_gm.where(tasArr_gm!=0.0, other=np.nan)
        
        fig = lead_lag_plot_basic(tasArr_gm.sel(scenario='ssp126')+K2C, tasstd_data_126_gm,
                                  'tas', 'tas stdev', netZeroYrs[0], 'Global avg, SSP126', figi)
        figi+=1
        fig = lead_lag_plot_basic(tasArr_gm.sel(scenario='ssp534-over')+K2C, tasstd_data_534_gm,
                                  'tas', 'tas stdev', netZeroYrs[1], 'Global avg, SSP534', figi)
        figi+=1
        
        
        # Now plot by region
        
        # "Continent"-average tas
        tas_NAme = regional_avg(tasArr, '', maskNAme)
        tas_SAme = regional_avg(tasArr, '', maskSAme)
        tas_NAfM = regional_avg(tasArr, '', maskNAfM)
        tas_SAfr = regional_avg(tasArr, '', maskSAfr)
        tas_Euro = regional_avg(tasArr, '', maskEuro)
        tas_CNEA = regional_avg(tasArr, '', maskCNEA)
        tas_SSEA = regional_avg(tasArr, '', maskSSEA)
        tas_Aust = regional_avg(tasArr, '', maskAust)
        
        # Combine into single datasets
        tas_reg_all = xr.concat([tas_NAme, tas_SAme, tas_NAfM, tas_SAfr,
                                    tas_Euro, tas_CNEA, tas_SSEA, tas_Aust],
                                   'region')
        tas_reg_all = tas_reg_all.assign_coords({'region':labels})
        
        for thisReg in tas_reg_all.region.values:
            print(thisReg)    
            
            fig = lead_lag_plot_basic(tas_reg_all.loc[dict(region=thisReg, scenario='ssp126')]+K2C, 
                                      tasstd_regArr.loc[dict(scenario='ssp126', region=thisReg)],
                                      'tas', 'tas stdev', netZeroYrs[0], thisReg+', SSP126', figi)
            figi+=1
            fig = lead_lag_plot_basic(tas_reg_all.loc[dict(region=thisReg, scenario='ssp534-over')]+K2C, 
                                      tasstd_regArr.loc[dict(scenario='ssp534-over', region=thisReg)],
                                      'tas', 'tas stdev', netZeroYrs[1], thisReg+', SSP534', figi)
            figi+=1
        
    
    
        
    # prstd - annual standard deviation in daily average temperatures
    if 'prstd' in plotVars:
        print('prstd')
        
        prstd_data_126 = xr.open_dataarray(prstdDir+'MM_pr_1Ens_stdev_ssp126_ext.nc')
        prstd_data_534 = xr.open_dataarray(prstdDir+'MM_pr_1Ens_stdev_ssp534-over_ext.nc')
        # Trim the model list
        prstd_data_126 = prstd_data_126.loc[dict(model=list(set(prstd_data_126.model.values)&set(commonMods)&set(prstd_data_534.model.values)))]
        prstd_data_534 = prstd_data_534.loc[dict(model=list(set(prstd_data_534.model.values)&set(commonMods)&set(prstd_data_126.model.values)))]
        
        theseCommonMods = np.sort(prstd_data_126.model.values)
        
        # Replace very large null values
        prstd_data_126 = prstd_data_126.where(prstd_data_126<1e36,other=np.nan)   
        
        # Regrid to lower resolution
        ds_in = prstd_data_126.to_dataset(name='prstd')
        regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
        regridder  # print basic regridder information.
        prstd_data_126 = regridder(prstd_data_126)   
        prstd_data_534 = regridder(prstd_data_534)   
        
        
        # Timeseries of global-avg prstd
        weights = np.cos(np.deg2rad(prstd_data_126['lat']))
        prstd_data_126_gm = (prstd_data_126*weights).sum('lat').mean('lon')/np.sum(weights) 
        prstd_data_534_gm = (prstd_data_534*weights).sum('lat').mean('lon')/np.sum(weights) 
    
        figprstdTS = generic_timeseries_comp_smooth(prstd_data_126_gm.loc[dict(year=slice(2015,2299))], prstd_data_534_gm.loc[dict(year=slice(2015,2299))], 
                                            figi, scenarios, ['blue','red'], 
                                            'Global-average prstd', [1,1])
        figi += 1
        time.sleep(1)
        figi+=1 
        
        # compPeriod = [2280,2300]
        # compPeriod = [2147,2176]
        # Use the identified year when the MMM GWL is equal across 126 and 534
        # eqYearsMMM_match126_534 = xr.open_dataarray(prDir+'eqYearsAll_MMM_match126-534_BLadj_ext.nc')
        # compPeriod = [int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])-10,int(eqYearsMMM_match126_534.loc[dict(period='fall',scenario='ssp126')])+10]
        
        # Create another dataarray with the 20-year climate for each model, centred 
        # on the falling period when GWLs are equal between 126 and 534.
        
        # Load the years of equal GWL and then save the prstds in a new dataarray
        prstd_data_eqGWL_f = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                          coords=[scenarios,commonMods,prstd_data_126.lat, prstd_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_f_126 = int(compPeriods.loc[dict(scenario='ssp126',period='fall')])
            Yr_f_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='fall')])
            
            prstdArr_126 = prstd_data_126.loc[dict(model=thisMod,year=slice(Yr_f_126-(binWidth-1)/2,Yr_f_126+(binWidth-1)/2))].mean('year')
            prstdArr_534 = prstd_data_534.loc[dict(model=thisMod,year=slice(Yr_f_534-(binWidth-1)/2,Yr_f_534+(binWidth-1)/2))].mean('year')
            
            prstd_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)] = prstdArr_126
            prstd_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)] = prstdArr_534
        
        # Repeat for the rising period
        prstd_data_eqGWL_r = xr.DataArray(data=np.nan, dims=['scenario','model','lat','lon'],
                                          coords=[scenarios,commonMods,prstd_data_126.lat, prstd_data_126.lon])
        for thisMod in theseCommonMods:
            print(thisMod)        
            compPeriods = eqYearsAll.loc[dict(model=thisMod)]
            Yr_r_126 = int(compPeriods.loc[dict(scenario='ssp126',period='rise')])
            Yr_r_534 = int(compPeriods.loc[dict(scenario='ssp534-over',period='rise')])
            
            prstdArr_126 = prstd_data_126.loc[dict(model=thisMod,year=slice(Yr_r_126-(binWidth-1)/2,Yr_r_126+(binWidth-1)/2))].mean('year')
            prstdArr_534 = prstd_data_534.loc[dict(model=thisMod,year=slice(Yr_r_534-(binWidth-1)/2,Yr_r_534+(binWidth-1)/2))].mean('year')
            
            prstd_data_eqGWL_r.loc[dict(scenario='ssp126', model=thisMod)] = prstdArr_126
            prstd_data_eqGWL_r.loc[dict(scenario='ssp534-over', model=thisMod)] = prstdArr_534
    
    
        # # Plot the difference between the two scenarios - rising period
        # fig = basic_plotter_plusDiff(prstd_data_eqGWL_r.loc[dict(scenario='ssp126')], 
        #                               prstd_data_eqGWL_r.loc[dict(scenario='ssp534-over')], 
        #                               np.arange(-1e-5,1.01e-5,1e-7), mpl.cm.PuOr_r, figi, 
        #                               'prstd: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (rising)', True, 0.7)
        # figi+=1
        # if figSave:
        #     fig.savefig(plotOutPathPaper+'prstd_global_0.7agree_534-126'+str(targetGWL)+'_rising.svg')
        
        # Plot the difference between the two scenarios
        fig = basic_plotter_plusDiff(prstd_data_eqGWL_f.loc[dict(scenario='ssp126')]*prConv, 
                                      prstd_data_eqGWL_f.loc[dict(scenario='ssp534-over')]*prConv, 
                                      np.arange(-1,1.01,1e-2), mpl.cm.PuOr_r, figi, 
                                      'ssp534 stdev$_{pr}$ - ssp126 stdev$_{pr}$ at '+GWL_label, 
                                      True, 0.7, False, False, False, True, 'mm/day')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'prstd_global_0.7agree_534-126'+str(targetGWL)+'.svg')
        
        if singleModPlot:
            for thisMod in prstd_data_eqGWL_f.model.values:
                print(thisMod)
                fig = basic_plotter_plusDiff(prstd_data_eqGWL_f.loc[dict(scenario='ssp126', model=thisMod)], 
                                              prstd_data_eqGWL_f.loc[dict(scenario='ssp534-over', model=thisMod)], 
                                              np.arange(-1e-5,1.01e-5,1e-7), mpl.cm.PuOr_r, figi, 
                                              'prstd: SSP5-3.4 - SSP1-2.6, '+targetGWL+' GWL (falling) - '+thisMod)
                figi+=1
            
        # Now do the pre-post overshoot difference by scenario
        fig = basic_plotter_plusDiff(prstd_data_eqGWL_r.loc[dict(scenario='ssp126')]*prConv, 
                                      prstd_data_eqGWL_f.loc[dict(scenario='ssp126')]*prConv, 
                                      np.arange(-1,1.01,1e-2), mpl.cm.PuOr_r, figi, 
                                      'ssp126, $\Delta$stdev$_{pr}$ at '+GWL_label,
                                      True, 0.7, False, False, False, True, 'mm/day')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'prstd_global_0.7agree_ssp126_'+str(targetGWL)+'.svg')
    
        fig = basic_plotter_plusDiff(prstd_data_eqGWL_r.loc[dict(scenario='ssp534-over')]*prConv, 
                                      prstd_data_eqGWL_f.loc[dict(scenario='ssp534-over')]*prConv, 
                                      np.arange(-1,1.01,1e-2), mpl.cm.PuOr_r, figi, 
                                      'ssp534, $\Delta$stdev$_{pr}$ at '+GWL_label,
                                      True, 0.7, False, False, False, True, 'mm/day')
        figi+=1
        if figSave:
            fig.savefig(plotOutPathPaper+'prstd_global_0.7agree_ssp534_'+str(targetGWL)+'.svg')
        
        
        # Regional-average prstd
        # Store the regional-average prstd values for plotting
        labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                  'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        prstd_regArr = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
                                coords=[scenarios, theseCommonMods, labels, np.arange(2015,2301)])
        for thisScen in scenarios:
            prstdArr_orig = xr.open_dataarray(prstdDir+'MM_pr_1Ens_stdev_'+thisScen+'_ext.nc')
            prstdArr_orig = prstdArr_orig.loc[dict(model=theseCommonMods)]
            
            # Regrid to lower resolution
            ds_in = prstdArr_orig.to_dataset(name='prstd')
            regridder = xe.Regridder(ds_in, ds_out, interpMethod, periodic=True) 
            regridder  # print basic regridder information.
            prstdArr = regridder(prstdArr_orig)    
            
            # "Continent"-average prstd
            prstd_NAme = regional_avg(prstdArr, '', maskNAme)
            prstd_SAme = regional_avg(prstdArr, '', maskSAme)
            prstd_NAfM = regional_avg(prstdArr, '', maskNAfM)
            prstd_SAfr = regional_avg(prstdArr, '', maskSAfr)
            prstd_Euro = regional_avg(prstdArr, '', maskEuro)
            prstd_CNEA = regional_avg(prstdArr, '', maskCNEA)
            prstd_SSEA = regional_avg(prstdArr, '', maskSSEA)
            prstd_Aust = regional_avg(prstdArr, '', maskAust)
            
            # Combine into single datasets
            labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                      'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
    
            prstd_reg_all = xr.concat([prstd_NAme, prstd_SAme, prstd_NAfM, prstd_SAfr,
                                     prstd_Euro, prstd_CNEA, prstd_SSEA, prstd_Aust],
                                     'region')
            prstd_reg_all = prstd_reg_all.assign_coords({'region':labels})
            
            prstd_regArr.loc[dict(scenario=thisScen)] = prstd_reg_all.loc[dict(year=slice(2015,2300))].transpose('model','region','year')
            
        # Now do by region (in C, not K)
        for thisReg in prstd_regArr.region.values:
            print(thisReg)
            figprstdTS = generic_timeseries_comp_smooth(prstd_regArr.loc[dict(scenario='ssp126', region=thisReg, year=slice(2016,2300))]+K2C, 
                                                  prstd_regArr.loc[dict(scenario='ssp534-over', region=thisReg, year=slice(2016,2300))]+K2C, 
                                                  figi, scenarios, ['blue','red'], 
                                                  thisReg+' - average prstd', [1,1])
            figi+=1
        
    if 'prSN' in plotVars:
        
        # Prepare custom colour map
        # prSN_palette = ['#543005','#8b520c','#bc8333','#dfbf7f','#bfe5df','#7cc7bd',
        #                 '#34948c','#016259'] # 8 skipping the lightest colours
        prSN_palette = ['#995d13','#b87d2c','#efdeb2','#f6edd7','#eef1ec','#d7eeeb','#58b0a7','#2e9087']
        prSN_cmap = ListedColormap([prSN_palette[0],prSN_palette[1],prSN_palette[2],prSN_palette[3],
                                    prSN_palette[4],prSN_palette[5],prSN_palette[6],prSN_palette[7]])
        # norm = mpl.colors.BoundaryNorm(levels, cmap.N)
        
        # Store the regional-average S/N values for plotting
        labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                  'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
        prSNregArr = xr.DataArray(data=np.nan, dims=['scenario','model','region','year'],
                                coords=[scenarios, commonMods, labels, np.arange(2015,2301)])
        
        for thisScen in scenarios:
            
            prSNarr = xr.open_dataarray(prDir+'MM_pr_SN_1ens_OSbase_'+thisScen+'_ar6.all_ext.nc')
            
            # Trim to just common models
            prSNarr = prSNarr.loc[dict(model=commonMods)]
            
            emergeArr2way = get_emerge_arr_perMod_OSbase(prSNarr, SNth_x, thisScen, True) # Also checking for decreases
        
            if SNth_x == 1.0:
                deemergeFig = deemergence_tHold_plot(emergeArr2way, thisScen, figi, True, 0.5, False, 'pr')
            else:
                deemergeFig = deemergence_tHold_plot(emergeArr2way, thisScen, figi, True, 0.5, False, 'pr')
            figi+=1
            if figSave:
                deemergeFig.savefig(plotOutPathPaper+'prSN_de-emerge_'+thisScen+'_'+str(SNth_x)+'_'+targetGWL+'.svg')
            
            # endprSNfig = single_plotter2(prSNarr.loc[dict(year=slice(Yend-binWidth+1, Yend))].mean(['year','model']), 
            #                              thisScen+', MMM pr S/N at years '+str(Yend-binWidth+1)+'-'+str(Yend), 
            #                              np.arange(-2.0,2.001,0.5), 0.0, '$\sigma$', figi, prSN_cmap, 
            #                              'neither')
            # figi+=1
            # if figSave:
            #     endprSNfig.savefig(plotOutPathPaper+'prSN-end_'+thisScen+'_'+thisScen+'.svg')
                
            # Get an array of prSN values at the end of the overshoot
            prSNarr_OSend = xr.DataArray(data=np.nan, dims=['model','lat','lon'], coords=[prSNarr.model,prSNarr.lat,prSNarr.lon])
            for thisMod in prSNarr.model.values:
                P1 = [0,0]
                endEqYr = eqYearsAll.loc[dict(scenario=thisScen, model=thisMod, period='fall')]
                P1[0] = endEqYr - 10
                P1[1] = endEqYr + 10
                prSNarr_OSend.loc[dict(model=thisMod)] = prSNarr.loc[dict(model=thisMod, year=slice(P1[0],P1[1]))].mean('year')  
            
            endprSNfig2 = single_plotter2(prSNarr_OSend, thisScen+', MMM pr S/N at overshoot end', 
                                          np.arange(-2.0,2.001,0.5), 0.0, '$\sigma$', 
                                          figi, prSN_cmap, 'neither')
            figi+=1
            if figSave:
                endprSNfig2.savefig(plotOutPathPaper+'prSN_'+thisScen+'_'+targetGWL+'.svg')
            
            # Plot peak S/N
            
            # Find "peak" S/N for precip - maximum absolute value, which could be positive or negative
            prSN_max = prSNarr.loc[dict(year=slice(2000,2300))].max('year').mean('model')
            prSN_min = prSNarr.loc[dict(year=slice(2000,2300))].min('year').mean('model')
            prSN_peak = prSN_min.where(np.abs(prSN_min)>prSN_max, other=prSN_max)
            
            peakprSNfig = single_plotter2(prSN_peak, thisScen+", MMM 'peak' pr S/N", 
                                          np.arange(-2.0,2.001,0.5), 0.0, '$\sigma$', figi, prSN_cmap, 'neither')
            figi+=1
            
            if figSave:
                peakprSNfig.savefig(plotOutPathPaper+'prSN_'+thisScen+'_peak.svg')
            
            # Calculate global mean S/N
            weights = np.cos(np.deg2rad(prSNarr['lat']))
            prSNarr_gm = (prSNarr*weights).sum('lat').mean('lon')/np.sum(weights)    
            prSNarr_gm = prSNarr_gm.where(prSNarr_gm!=0.0,other=np.nan)
            
            # Plot timeseries
            # P1s = [7,140]
            # P2s = [147,280]
            # yrsRise = np.arange(P1s[0],P1s[1]+1)
            # yrsFall = np.arange(P2s[0],P2s[1]+1)
            
            figprSNTS = plt.figure(figi,figsize=(7,5))
            ax = plt.subplot(111)
            legLabs = []
            i = 0
            yPos = 16
            ratesList = []
            for thisMod in natsorted(prSNarr_gm.model.values):
                ax.plot(prSNarr_gm.year, prSNarr_gm.loc[dict(model=thisMod)], color=mpl.cm.Paired(i), alpha=1.0)
                legLabs.append(thisMod)
                
                # linRise, linFall, gradRise, gradFall = grad_rat_calc_1D(prSNarr_gm.loc[dict(model=thisMod)],P1s,P2s)
                # ax.plot(yrsRise, linRise, color=mpl.cm.Paired(i), linestyle='dashed', alpha=0.5)
                # legLabs.append('_')
                # ax.plot(yrsFall, linFall, color=mpl.cm.Paired(i), linestyle='dashed', alpha=0.5)
                # legLabs.append('_')
                # # ax.text(40,yPos,'%.2f' %(gradRise*100), color=mpl.cm.Paired(i))
                # # ax.text(220,yPos,'%.2f' %(gradFall*100), color=mpl.cm.Paired(i))
                # ax.text(275,yPos,'%.2f' %(gradFall/gradRise), color=mpl.cm.Paired(i))
                # ratesList.append(float(gradFall/gradRise))
                # yPos-=1
                
                i+=1
            ax.plot(prSNarr_gm.year, prSNarr_gm.mean('model'), color='black', linewidth=2.0, alpha=1.0)
            legLabs.append('MMM')
            # linRise, linFall, gradRise, gradFall = grad_rat_calc_1D(prSNarr_gm.mean('model'),P1s,P2s)
            # ax.plot(yrsRise, linRise, color='black', linestyle='dashed', alpha=0.5)
            # legLabs.append('_')
            # ax.plot(yrsFall, linFall, color='black', linestyle='dashed', alpha=0.5)
            # legLabs.append('_')
            # ax.text(275,yPos,'%.2f' %(gradFall/gradRise), color='black')
            ax.axis([1995,2300,-1,5])
            ax.set_ylabel('Global avg pr signal-to-noise, $\sigma$')
            ax.legend(legLabs, loc='upper right')
            figi += 1
            
            if figSave:
                figprSNTS.savefig(plotOutPathPaper+'prSN-timeseries_'+thisScen+'_OSend.svg')
        
            # Plots by model
            if singleModPlot:
                for thisMod in natsorted(emergeArr2way.model.values):
                    deemergeModPlot = deemergence_tHold_plot_1mod(emergeArr2way.loc[dict(model=thisMod)], thisScen, figi, thisMod, False)
                    figi+=1
                    if figSave:
                        deemergeModPlot.savefig(plotOutPathPaper+'SingleMods/de-emerge_'+thisMod+'_'+thisScen+'_'+str(SNth_x)+'_OSend.svg')
                
            # Calculate and plot time over S/N thresholds
            timeOver1 = time_over_SN(prSNarr, 1.0)
            timeOver2 = time_over_SN(prSNarr, 2.0)
            timeOver3 = time_over_SN(prSNarr, 3.0)
            timeOver5 = time_over_SN(prSNarr, 5.0)
            fig_to1 = single_plotter(timeOver1.mean('model'),'Years over pr S/N=1',np.arange(0,251,25),'',figi,mpl.cm.YlOrRd,'neither')
            figi+=1
            fig_to2 = single_plotter(timeOver2.mean('model'),'Years over pr S/N=2',np.arange(0,251,25),'',figi,mpl.cm.YlOrRd,'neither')
            figi+=1
            fig_to3 = single_plotter(timeOver3.mean('model'),'Years over pr S/N=3',np.arange(0,251,25),
                                     '',figi,mpl.cm.YlOrRd,'neither', True)
            figi+=1
            fig_to5 = single_plotter(timeOver5.mean('model'),'Years over pr S/N = 5',np.arange(0,251,25),
                                     '',figi,mpl.cm.YlOrRd,'neither', True)
            figi+=1
            if figSave:
                fig_to1.savefig(plotOutPathPaper+'prSN_timeover_1_'+thisScen+'.svg')
                fig_to2.savefig(plotOutPathPaper+'prSN_timeover_2_'+thisScen+'.svg')
                fig_to3.savefig(plotOutPathPaper+'prSN_timeover_3_'+thisScen+'.svg')
                fig_to5.savefig(plotOutPathPaper+'prSN_timeover_5_'+thisScen+'.svg')          
        
            # "Continent"-average S/N
            prSN_NAme = regional_avg(prSNarr, '', maskNAme)
            prSN_SAme = regional_avg(prSNarr, '', maskSAme)
            prSN_NAfM = regional_avg(prSNarr, '', maskNAfM)
            prSN_SAfr = regional_avg(prSNarr, '', maskSAfr)
            prSN_Euro = regional_avg(prSNarr, '', maskEuro)
            prSN_CNEA = regional_avg(prSNarr, '', maskCNEA)
            prSN_SSEA = regional_avg(prSNarr, '', maskSSEA)
            prSN_Aust = regional_avg(prSNarr, '', maskAust)
            
            # Time over S/N by region
            prSNtimeOver = 1
            timeOver_NAme = time_over_SN(prSN_NAme, prSNtimeOver, False)
            timeOver_SAme = time_over_SN(prSN_SAme, prSNtimeOver, False)
            timeOver_NAfM = time_over_SN(prSN_NAfM, prSNtimeOver, False)
            timeOver_SAfr = time_over_SN(prSN_SAfr, prSNtimeOver, False)
            timeOver_Euro = time_over_SN(prSN_Euro, prSNtimeOver, False)
            timeOver_CNEA = time_over_SN(prSN_CNEA, prSNtimeOver, False)
            timeOver_SSEA = time_over_SN(prSN_SSEA, prSNtimeOver, False)
            timeOver_Aust = time_over_SN(prSN_Aust, prSNtimeOver, False)
            
            # Combine into single datasets
            timeOver_all = xr.concat([timeOver_NAme, timeOver_SAme, timeOver_NAfM, timeOver_SAfr,
                                     timeOver_Euro, timeOver_CNEA, timeOver_SSEA, timeOver_Aust],
                                     'region')
            labels = ['N America','S America','N Africa & Middle East','Sub-Saharan Africa',
                      'Europe','Central, N & E Asia','S & SE Asia', 'Australasia']
            timeOver_all = timeOver_all.assign_coords({'region':labels})
            
            prSN_reg_all = xr.concat([prSN_NAme, prSN_SAme, prSN_NAfM, prSN_SAfr,
                                     prSN_Euro, prSN_CNEA, prSN_SSEA, prSN_Aust],
                                     'region')
            prSN_reg_all = prSN_reg_all.assign_coords({'region':labels})
            
            prSNregArr.loc[dict(scenario=thisScen)] = prSN_reg_all.loc[dict(year=slice(2015,2300))].transpose('model','region','year')
            
            # Do the new version of the CO2 concentration plot
            # A function to get the first and last instance of fraction of models with prSN over the threshold
            def get_max_min_years(da, frac):
                da_trim = da.mean('model').where(da.mean('model')==frac,drop=True)
                try:
                    minmax = [da_trim.year.values.min(),da_trim.year.values.max()]
                    if minmax[1] == minmax[0]:
                        minmax[1] = 2300
                except:
                    minmax=[0,0]
                return minmax
            
    
            # Do the plotting    
            
            thisCM = mpl.cm.YlOrRd # set the colourmap
    
            colScale = timeOver_all.sum(['model','year']) # get range for scaling the colours
            cMax = float(colScale.max())
            cMin = float(colScale.min())
            cRng = cMax-cMin
            
            
            # Plot the regions
            # Sort the regions by years over S/N threshold
            rankDA = xr.DataArray(data=np.nan,dims=['region'], coords=[colScale.region])
            colScale = colScale.sortby(colScale)
            i = 1
            for thisReg in colScale.region:
                rankDA.loc[dict(region=thisReg)]=i
                i+=1
            newLabels = []
            for thisLab in labels:
                thisRank = int(rankDA.loc[dict(region=thisLab)])
                newLabels.append(str(thisRank)+' '+thisLab)
            prSN_reg_all = prSN_reg_all.assign_coords({'region':newLabels})
            prSN_reg_all = prSN_reg_all.sortby('region')
            timeOver_all = timeOver_all.assign_coords({'region':newLabels})
            timeOver_all = timeOver_all.sortby('region')
            newLabels_sorted = natsorted(newLabels)
            colScale = colScale.assign_coords({'region':newLabels_sorted})
            # colScale = colScale.sortby('region')
        
            thisCM = mpl.cm.YlOrRd    
        
            # fig11 = plt.figure(figi,figsize=(7,5))
            # ax1 = plt.subplot(212)
            # ax1.plot([1995,2300],[prSNtimeOver,prSNtimeOver],color='grey',linestyle='dashed')
            # for thisReg in prSN_reg_all.region.values:
            #     print(thisReg)
            #     print(float(colScale.loc[dict(region=thisReg)]))
            #     thisCol = thisCM(round((float(colScale.loc[dict(region=thisReg)])-cMin)/cRng*200)+55)
            #     ax1.plot(prSN_reg_all.year, prSN_reg_all.loc[dict(region=thisReg)].mean('model'), color=thisCol)
            # # ax1.legend(labels, loc='upper right')
            # ax1.set_ylabel('Regional-average pr S/N')
            # ax1.axis([1995,2300,-1,5])
            
            # ax2 = plt.subplot(211)
            # ax2.axis([1995,2300,0.5,len(timeOver_all.region)+0.5])
        
            # sFac = 0.9 # scale factor
            # yH = 0
            # for thisReg in timeOver_all.region.values:
            #     yH+=1
            #     thisCol = thisCM(round((float(colScale.loc[dict(region=thisReg)])-cMin)/cRng*200)+55)
            #     print((float(colScale.loc[dict(region=thisReg)])-cMin)/cRng*255)
            #     for i in np.arange(0,1.0001,1/len(prSNarr.model.values)):
            #         x1x2 = get_max_min_years(timeOver_all.loc[dict(region=thisReg)], i)
            #         print(x1x2)
            #         rect = patches.Rectangle((x1x2[0], yH-(i*sFac/2)), x1x2[1]-x1x2[0], i*sFac, facecolor=thisCol)
            #         ax2.add_patch(rect)
            #     ax2.text(2250,yH-0.25,thisReg)
            # ax2.set_axis_off()
            
            # plt.subplots_adjust(hspace=0.05)
            
            # if figSave:
            #     fig11.savefig(plotOutPathPaper+'prSN_timeOver_'+str(prSNtimeOver)+'_'+thisScen+'_v2_OSend.svg')
        
            # figi += 1
        
        
            #Test
            fig12 = plt.figure(figi,figsize=(7,5))
            ax1 = plt.subplot(111)
            ax1.plot([1995,2300],[prSNtimeOver,prSNtimeOver],color='grey',linestyle='dashed')
            for thisMod in prSN_SSEA.model.values:
                print(thisMod)
                ax1.plot(prSN_SSEA.year, prSN_SSEA.loc[dict(model=thisMod)])
            # ax1.legend(labels, loc='upper right')
            ax1.set_ylabel('SSEA regional-average S/N')
            ax1.axis([1995,2300,-1,5])
            
            figi+=1
            
        # Now do by region
        for thisReg in prSNregArr.region.values:
            print(thisReg)
            # maxVal = np.max(prSNregArr.loc[dict(region=thisReg)])
            # minVal = np.min(prSNregArr.loc[dict(region=thisReg)])
            figprTS = generic_timeseries_comp_smooth(prSNregArr.loc[dict(scenario='ssp126', region=thisReg)], 
                                               prSNregArr.loc[dict(scenario='ssp534-over', region=thisReg)], 
                                               figi, scenarios, ['blue','red'], 
                                               thisReg+' - average pr S/N', [1985,2300,-4,6])
            figi+=1
    
    

    # Comparing variables against cumulative emissions
    if 'carbon' in plotVars:
    
        # Load cumulative emissions data
        emsFF_cs_all = xr.open_dataarray(carbonDir+'C_cumulEms_ssp.nc')
    
    
        # # Load tas data
        # temp_data_126 = xr.open_dataarray(tasDir+'MM_tas_1ens_ssp126_ext.nc')
        # temp_data_534 = xr.open_dataarray(tasDir+'MM_tas_1ens_ssp534-over_ext.nc')
        # # Trim the model list
        # temp_data_126 = temp_data_126.loc[dict(model=commonMods)]
        # temp_data_534 = temp_data_534.loc[dict(model=commonMods)]
        
        # tasArr = xr.concat([temp_data_126, temp_data_534],'scenario')
        # tasArr = tasArr.assign_coords({'scenario':scenarios})
        
        
            
        # Now do GMST by model
        gmstAnom_126 = xr.open_dataarray(tasDir+'MM_gmstAnom_1ens_ssp126_ext.nc')
        gmstAnom_126 = gmstAnom_126.loc[dict(model=commonMods)]
        gmstAnom_126 = gmstAnom_126.sortby('model')
        # Remove the absolute zero values
        gmstAnom_126 = gmstAnom_126.where(gmstAnom_126 > -50, other=np.nan)
        
        gmstAnom_534 = xr.open_dataarray(tasDir+'MM_gmstAnom_1ens_ssp534-over_ext.nc')
        gmstAnom_534 = gmstAnom_534.loc[dict(model=commonMods)]
        gmstAnom_534 = gmstAnom_534.sortby('model')
        # Remove the absolute zero values
        gmstAnom_534 = gmstAnom_534.where(gmstAnom_534 > -50, other=np.nan)
        
        
        gsatArr = xr.concat([gmstAnom_126, gmstAnom_534],'scenario')
        gsatArr = gsatArr.assign_coords({'scenario':scenarios})      
    
        
    
        for thisScen in scenarios:
            print(thisScen)
            i=0
            for thisMod in emsFF_cs_all.model.values:
                print('  ',thisMod)
                fig = plt.figure()
                ax = plt.subplot(111)
                ax.plot(emsFF_cs_all.loc[dict(scenario=thisScen, model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                        gsatArr.loc[dict(scenario=thisScen, model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                        color=mpl.cm.Paired(i))
                ax.set_xlabel('Cumulative CO2 emissions ()')
                ax.set_ylabel('GSAT ($\degree$C)')
                ax.set_title(thisMod+', '+thisScen)
                i+=1
    
    
        # Cumulative emissions vs time for both scenarios
        i=0
        for thisMod in emsFF_cs_all.model.values:
            print('  ',thisMod)
            fig = plt.figure()
            ax = plt.subplot(111)
            ax.plot(emsFF_cs_all.year, emsFF_cs_all.loc[dict(scenario='ssp126', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='solid')
            ax.plot(emsFF_cs_all.year, emsFF_cs_all.loc[dict(scenario='ssp534-over', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='dashed')
            ax.set_xlabel('Year')
            ax.set_ylabel('Cumulative CO2 emissions ()')
            ax.set_title(thisMod)
            i+=1
            
        # All on one plot
        fig = plt.figure(figsize=(7,5))
        ax = plt.subplot(111)
        i=0
        legLabs=[]
        for thisMod in emsFF_cs_all.model.values:
            print('  ',thisMod)
            ax.plot(emsFF_cs_all.year, emsFF_cs_all.loc[dict(scenario='ssp126', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='solid')
            legLabs.append(thisMod)
            ax.plot(emsFF_cs_all.year, emsFF_cs_all.loc[dict(scenario='ssp534-over', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='dashed')
            legLabs.append('_')
            i+=1
        ax.plot(emsFF_cs_all.year, emsFF_cs_all.loc[dict(scenario='ssp126')].mean('model').rolling(year=binWidth, center=True).mean(), 
                color='black', linestyle='solid', linewidth=2)
        legLabs.append('MMM')
        ax.plot(emsFF_cs_all.year, emsFF_cs_all.loc[dict(scenario='ssp534-over')].mean('model').rolling(year=binWidth, center=True).mean(), 
                color='black', linestyle='dashed', linewidth=2)
        ax.set_xlabel('Year')
        ax.set_ylabel('Cumulative CO2 emissions ()')
        # ax.set_title(thisMod)
        ax.legend(legLabs)
    
    
        # Try cumulative emissions vs. temps again
        fig = plt.figure(figsize=(10,7))
        ax = plt.subplot(111)
        i=0
        legLabs=[]
        for thisMod in emsFF_cs_all.model.values:
            print('  ',thisMod)
            ax.plot(emsFF_cs_all.loc[dict(scenario='ssp126', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    gsatArr.loc[dict(scenario='ssp126', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='solid')
            legLabs.append(thisMod)
            ax.plot(emsFF_cs_all.loc[dict(scenario='ssp534-over', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    gsatArr.loc[dict(scenario='ssp534-over', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='dashed')
            legLabs.append('_')
            i+=1
        ax.plot(emsFF_cs_all.loc[dict(scenario='ssp126')].mean('model').rolling(year=binWidth, center=True).mean(), 
                gsatArr.loc[dict(scenario='ssp126')].mean('model').rolling(year=binWidth, center=True).mean(), 
                color='black', linestyle='solid', linewidth=2)
        legLabs.append('MMM')
        ax.plot(emsFF_cs_all.loc[dict(scenario='ssp534-over')].mean('model').rolling(year=binWidth, center=True).mean(), 
                gsatArr.loc[dict(scenario='ssp534-over')].mean('model').rolling(year=binWidth, center=True).mean(), 
                color='black', linestyle='dashed', linewidth=2)
        ax.set_xlabel('Cumulative CO2 emissions ()')
        ax.set_ylabel('GSAT ($\degree$C)')
        # ax.set_title(thisMod)
        ax.legend(legLabs)
        
        
        
        
        i=0
        for thisMod in emsFF_cs_all.model.values:
            print('  ',thisMod)
            fig = plt.figure(figsize=(10,7))
            ax = plt.subplot(111)
            ax.plot(emsFF_cs_all.loc[dict(scenario='ssp126', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    gsatArr.loc[dict(scenario='ssp126', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='solid')
            ax.plot(emsFF_cs_all.loc[dict(scenario='ssp534-over', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    gsatArr.loc[dict(scenario='ssp534-over', model=thisMod)].rolling(year=binWidth, center=True).mean(), 
                    color=mpl.cm.Paired(i), linestyle='dashed')
            
        
            ax.set_xlabel('Cumulative CO2 emissions ()')
            ax.set_ylabel('GSAT ($\degree$C)')
            ax.set_title(thisMod)
            # ax.legend(legLabs)
            # 
            i+=1
        
    
    if 'itcz' in plotVars:
    
        prArr_h = xr.open_dataarray(prDir+'MM_pr_historical_cons.nc')
        prArr_h = prArr_h.loc[dict(model=list(set(prArr_h.model.values)&set(commonMods)))]
        
        pr_data_126 = xr.open_dataarray(prDir+'MM_pr_ssp126_ext_cons.nc') 
        pr_data_534 = xr.open_dataarray(prDir+'MM_pr_ssp534-over_ext_cons.nc')  
        # Trim the model list
        pr_data_126 = pr_data_126.loc[dict(model=list(set(pr_data_126.model.values)&set(commonMods)&set(pr_data_534.model.values)))]
        pr_data_534 = pr_data_534.loc[dict(model=list(set(pr_data_534.model.values)&set(commonMods)&set(pr_data_126.model.values)))]
            
        # Concatenate the historical data
        print('Concatenating...')
        pr_data_126 = xr.concat([prArr_h, pr_data_126], dim='year')
        pr_data_534 = xr.concat([prArr_h, pr_data_534], dim='year')
        print('Concatenated.')
        
        pr_data_126 = pr_data_126.sortby('model')
        pr_data_534 = pr_data_534.sortby('model')
        
        # # Metric: max precip -30 to 30
        
        # itcz_lat_126 = pr_data_126.loc[dict(lat=slice(-30,30))].idxmax('lat')
        # itcz_lat_126_zm = itcz_lat_126.mean('lon')
        # itcz_lat_534 = pr_data_534.loc[dict(lat=slice(-30,30))].idxmax('lat')
        # itcz_lat_534_zm = itcz_lat_534.mean('lon')
        
        # fig_itcz = generic_timeseries_comp_smooth(itcz_lat_126_zm, itcz_lat_534_zm, 
        #                                           figi, ['SSP1-2.6','SSP5-3.4-OS'], 
        #                                           ['blue','red'], 'Zonal-mean ITCZ latitude', [1850,2300,-1,3],1855)
        
        # Metric: centroid -20 to 20
        
                # thisLat_IND = np.sum(thisPr_IND.sum('lon')/np.sum(thisPr_IND.sum('lon')) * thisPr_IND.lat)     
        
        # For the Pacific basin, exlcude -20 to 0 because of double ITCZ bias
        pr_IND_126 = pr_data_126.loc[dict(lat=slice(-20,20), lon=slice(0,101.5))]
        pr_PAC_126 = pr_data_126.loc[dict(lat=slice(0,20), lon=slice(101.5,294))]
        pr_ATL_126 = pr_data_126.loc[dict(lat=slice(-20,20), lon=slice(294,360))]
        
        # Create array for storing values 
        ITCZarr_126 = xr.DataArray(data=np.nan, dims=['model','lon','year'], 
                                   coords=[pr_data_126.model.values,pr_data_126.lon.values,pr_data_126.year.values])
    
        # Loop over models and years (yes, inefficient)
        for thisMod in pr_data_126.model.values:
            print(thisMod)
            for thisYr in pr_data_126.year.values:
                # Indian sector
                thisPr_IND = pr_IND_126.loc[dict(model=thisMod, year=thisYr)]
                # Find the centroid as the latitude where the cumulative sum is equal to half the total
                # It's like sliding fingers along a broomstick
                pr_sum_IND = thisPr_IND.cumsum('lat')
                pr_trgt_IND = thisPr_IND.sum('lat')/2
                pr_trgt_IND = pr_trgt_IND.expand_dims(dim={'lat':pr_sum_IND.lat.values})
                pr_diff_IND = np.abs(pr_sum_IND - pr_trgt_IND)
                pr_lat_IND = pr_diff_IND.idxmin('lat')
                # Save in the dataarray
                ITCZarr_126.loc[dict(model=thisMod,year=thisYr,lon=pr_lat_IND.lon.values)] = pr_lat_IND
                
                # Pacific sector
                thisPr_PAC = pr_PAC_126.loc[dict(model=thisMod, year=thisYr)]
                # FPAC the centroid as the latitude where the cumulative sum is equal to half the total
                # It's like sliding fingers along a broomstick
                pr_sum_PAC = thisPr_PAC.cumsum('lat')
                pr_trgt_PAC = thisPr_PAC.sum('lat')/2
                pr_trgt_PAC = pr_trgt_PAC.expand_dims(dim={'lat':pr_sum_PAC.lat.values})
                pr_diff_PAC = np.abs(pr_sum_PAC - pr_trgt_PAC)
                pr_lat_PAC = pr_diff_PAC.idxmin('lat')
                # Save in the dataarray
                ITCZarr_126.loc[dict(model=thisMod,year=thisYr,lon=pr_lat_PAC.lon.values)] = pr_lat_PAC
                
                # Atlantic sector
                thisPr_ATL = pr_ATL_126.loc[dict(model=thisMod, year=thisYr)]
                # Find the centroid as the latitude where the cumulative sum is equal to half the total
                # It's like sliding fingers along a broomstick
                pr_sum_ATL = thisPr_ATL.cumsum('lat')
                pr_trgt_ATL = thisPr_ATL.sum('lat')/2
                pr_trgt_ATL = pr_trgt_ATL.expand_dims(dim={'lat':pr_sum_ATL.lat.values})
                pr_diff_ATL = np.abs(pr_sum_ATL - pr_trgt_ATL)
                pr_lat_ATL = pr_diff_ATL.idxmin('lat')
                # Save in the dataarray
                ITCZarr_126.loc[dict(model=thisMod,year=thisYr,lon=pr_lat_ATL.lon.values)] = pr_lat_ATL
                
        ITCZarr_126.to_netcdf(prDir+'ITCZ_ssp126.nc')
        
        # Repeat for 534
        
        # For the Pacific basin, exlcude -20 to 0 because of double ITCZ bias
        pr_IND_534 = pr_data_534.loc[dict(lat=slice(-20,20), lon=slice(0,101.5))]
        pr_PAC_534 = pr_data_534.loc[dict(lat=slice(0,20), lon=slice(101.5,294))]
        pr_ATL_534 = pr_data_534.loc[dict(lat=slice(-20,20), lon=slice(294,360))]
        
        # Create array for storing values 
        ITCZarr_534 = xr.DataArray(data=np.nan, dims=['model','lon','year'], 
                                   coords=[pr_data_534.model.values,pr_data_534.lon.values,pr_data_534.year.values])
    
        # Loop over models and years (yes, inefficient)
        for thisMod in pr_data_534.model.values:
            print(thisMod)
            for thisYr in pr_data_534.year.values:
                # Indian sector
                thisPr_IND = pr_IND_534.loc[dict(model=thisMod, year=thisYr)]
                # Find the centroid as the latitude where the cumulative sum is equal to half the total
                # It's like sliding fingers along a broomstick
                pr_sum_IND = thisPr_IND.cumsum('lat')
                pr_trgt_IND = thisPr_IND.sum('lat')/2
                pr_trgt_IND = pr_trgt_IND.expand_dims(dim={'lat':pr_sum_IND.lat.values})
                pr_diff_IND = np.abs(pr_sum_IND - pr_trgt_IND)
                pr_lat_IND = pr_diff_IND.idxmin('lat')
                # Save in the dataarray
                ITCZarr_534.loc[dict(model=thisMod,year=thisYr,lon=pr_lat_IND.lon.values)] = pr_lat_IND
                
                # Pacific sector
                thisPr_PAC = pr_PAC_534.loc[dict(model=thisMod, year=thisYr)]
                # FPAC the centroid as the latitude where the cumulative sum is equal to half the total
                # It's like sliding fingers along a broomstick
                pr_sum_PAC = thisPr_PAC.cumsum('lat')
                pr_trgt_PAC = thisPr_PAC.sum('lat')/2
                pr_trgt_PAC = pr_trgt_PAC.expand_dims(dim={'lat':pr_sum_PAC.lat.values})
                pr_diff_PAC = np.abs(pr_sum_PAC - pr_trgt_PAC)
                pr_lat_PAC = pr_diff_PAC.idxmin('lat')
                # Save in the dataarray
                ITCZarr_534.loc[dict(model=thisMod,year=thisYr,lon=pr_lat_PAC.lon.values)] = pr_lat_PAC
                
                # Atlantic sector
                thisPr_ATL = pr_ATL_534.loc[dict(model=thisMod, year=thisYr)]
                # Find the centroid as the latitude where the cumulative sum is equal to half the total
                # It's like sliding fingers along a broomstick
                pr_sum_ATL = thisPr_ATL.cumsum('lat')
                pr_trgt_ATL = thisPr_ATL.sum('lat')/2
                pr_trgt_ATL = pr_trgt_ATL.expand_dims(dim={'lat':pr_sum_ATL.lat.values})
                pr_diff_ATL = np.abs(pr_sum_ATL - pr_trgt_ATL)
                pr_lat_ATL = pr_diff_ATL.idxmin('lat')
                # Save in the dataarray
                ITCZarr_534.loc[dict(model=thisMod,year=thisYr,lon=pr_lat_ATL.lon.values)] = pr_lat_ATL
                
        ITCZarr_534.to_netcdf(prDir+'ITCZ_ssp534-over.nc')
                    
        
        fig_itcz = generic_timeseries_comp_smooth(ITCZarr_126.mean('lon'), ITCZarr_534.mean('lon'), 
                                                  figi, ['SSP1-2.6','SSP5-3.4-OS'], 
                                                  ['blue','red'], 'Zonal-mean ITCZ latitude', [1850,2300,2,3.5],1855)
        figi+=1
        if figSave:
            fig_itcz.savefig(plotOutPathPaper+'ITCZ_zm_ts.svg')
        
        
        # Print difference in itcz strength
        ITCZarr_126_ra = ITCZarr_126.loc[dict(model=list(set(ITCZarr_126.model.values)&set(commonMods)))]
        ITCZarr_126_ra = ITCZarr_126_ra.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        ITCZarr_126_ra_zm = ITCZarr_126_ra.mean('lon')
        ITCZarr_534_ra = ITCZarr_534.loc[dict(model=list(set(ITCZarr_534.model.values)&set(commonMods)))]
        ITCZarr_534_ra = ITCZarr_534_ra.rolling(year=binWidth, min_periods=binWidth-1, center=True).mean(skipna=True)
        ITCZarr_534_ra_zm = ITCZarr_534_ra.mean('lon')
        
        # print(targetGWL)
        # for thisMod in np.sort(ITCZarr_126_ra.model.values):
        #     print(thisMod)
        #     thisEqYr = eqYearsAll.loc[dict(period='fall',model=thisMod)]
        #     val126 = ITCZarr_126_ra.loc[dict(model=thisMod, year=thisEqYr.loc[dict(scenario='ssp126')])]
        #     val534 = ITCZarr_534_ra.loc[dict(model=thisMod, year=thisEqYr.loc[dict(scenario='ssp534-over')])]
        #     thisDiff = val534 - val126
        #     print(float(thisDiff))
        #     print('')
            
               
        # allDiffs = []
        ITCZarr_OS = xr.DataArray(data=np.nan, dims=['period','scenario','model','lon'],
                                  coords=[['rise','fall'],scenarios,ITCZarr_126_ra.model.values,ITCZarr_126_ra.lon.values])
        ITCZarr_OS_zm = xr.DataArray(data=np.nan, dims=['period','scenario','model'],
                                     coords=[['rise','fall'],scenarios,ITCZarr_126_ra_zm.model.values])
        
        
        print(targetGWL)
        for thisMod in np.sort(ITCZarr_126_ra.model.values):
            print(thisMod)
            thisEqYr_r = eqYearsAll.loc[dict(period='rise',model=thisMod)]
            thisEqYr_f = eqYearsAll.loc[dict(period='fall',model=thisMod)]
            val126_r = ITCZarr_126_ra.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp126')])]
            val126_f = ITCZarr_126_ra.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp126')])]
            ITCZarr_OS.loc[dict(period='rise',scenario='ssp126',model=thisMod)] = val126_r
            ITCZarr_OS.loc[dict(period='fall',scenario='ssp126',model=thisMod)] = val126_f
            val534_r = ITCZarr_534_ra.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp534-over')])]
            val534_f = ITCZarr_534_ra.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp534-over')])]
            ITCZarr_OS.loc[dict(period='rise',scenario='ssp534-over',model=thisMod)] = val534_r
            ITCZarr_OS.loc[dict(period='fall',scenario='ssp534-over',model=thisMod)] = val534_f
            
            val126_zm_r = ITCZarr_126_ra_zm.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp126')])]
            val126_zm_f = ITCZarr_126_ra_zm.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp126')])]
            ITCZarr_OS_zm.loc[dict(period='rise',scenario='ssp126',model=thisMod)] = val126_zm_r
            ITCZarr_OS_zm.loc[dict(period='fall',scenario='ssp126',model=thisMod)] = val126_zm_f
            val534_zm_r = ITCZarr_534_ra_zm.loc[dict(model=thisMod, year=thisEqYr_r.loc[dict(scenario='ssp534-over')])]
            val534_zm_f = ITCZarr_534_ra_zm.loc[dict(model=thisMod, year=thisEqYr_f.loc[dict(scenario='ssp534-over')])]
            ITCZarr_OS_zm.loc[dict(period='rise',scenario='ssp534-over',model=thisMod)] = val534_zm_r
            ITCZarr_OS_zm.loc[dict(period='fall',scenario='ssp534-over',model=thisMod)] = val534_zm_f
            
            print('')
        
        print(targetGWL)
        print('126 delta')
        del126 = ITCZarr_OS_zm.loc[dict(period='fall',scenario='ssp126')]-ITCZarr_OS_zm.loc[dict(period='rise',scenario='ssp126')]
        print(float(del126.mean('model')))
        print(float(del126.std('model')))
        print('')
        print('534 delta')
        del534 = ITCZarr_OS_zm.loc[dict(period='fall',scenario='ssp534-over')]-ITCZarr_OS_zm.loc[dict(period='rise',scenario='ssp534-over')]
        print(float(del534.mean('model')))
        print(float(del534.std('model')))
        print('')
        print('534  - 126')
        diffScen = ITCZarr_OS_zm.loc[dict(period='fall',scenario='ssp534-over')]-ITCZarr_OS_zm.loc[dict(period='fall',scenario='ssp126')]
        print(float(diffScen.mean('model')))
        print(float(diffScen.std('model')))
        print('')
        print('')
        
        ITCZarr_del = ITCZarr_OS.loc[dict(period='fall')] - ITCZarr_OS.loc[dict(period='rise')]
        ITCZarr_del.to_netcdf(prDir+'ITCZarr_del.nc')
        
        ITCZarr_del_zm = ITCZarr_OS_zm.loc[dict(period='fall')] - ITCZarr_OS_zm.loc[dict(period='rise')]
        ITCZarr_del_zm.to_netcdf(prDir+'ITCZarr_del_zm.nc')
        
        if np.max(ITCZarr_del.lon>180):
            ITCZarr_del = ITCZarr_del.assign_coords(lon=(((ITCZarr_del.lon + 180) % 360) - 180))
            ITCZarr_del = ITCZarr_del.sortby('lon')
        
        figi+=1
        
        # SSP126
        
        fig = plt.figure(figi, figsize=(9,2))
        ax = plt.subplot(111)
        ax.plot(ITCZarr_del.lon,ITCZarr_del.loc[dict(scenario='ssp126')].mean('model'),color='black',linewidth=1)
        ax.fill_between(ITCZarr_del.lon,np.zeros(144),
                        ITCZarr_del.loc[dict(scenario='ssp126')].mean('model').where(ITCZarr_del.loc[dict(scenario='ssp126')].mean('model')>0,other=0.0),
                        color='red',alpha=0.35)
        ax.fill_between(ITCZarr_del.lon,np.zeros(144),
                        ITCZarr_del.loc[dict(scenario='ssp126')].mean('model').where(ITCZarr_del.loc[dict(scenario='ssp126')].mean('model')<0,other=0.0),
                        color='blue',alpha=0.35)
        ax.axis([-180,180,-0.65,0.65])
        ax.set_ylabel('ITCZ shift ($\degree$lat)')
        ax.text(-175,0.45,'SSP1-2.6, '+GWL_label)
        
        if figSave:
            fig.savefig(plotOutPathPaper+'ITCZ_shift_ssp126_'+targetGWL+'.svg')
        figi+=1
        
        # SS534
        
        fig = plt.figure(figi,figsize=(9,2))
        ax = plt.subplot(111)
        ax.plot(ITCZarr_del.lon,ITCZarr_del.loc[dict(scenario='ssp534-over')].mean('model'),color='black',linewidth=1)
        ax.fill_between(ITCZarr_del.lon,np.zeros(144),
                        ITCZarr_del.loc[dict(scenario='ssp534-over')].mean('model').where(ITCZarr_del.loc[dict(scenario='ssp534-over')].mean('model')>0,other=0.0),
                        color='red',alpha=0.35)
        ax.fill_between(ITCZarr_del.lon,np.zeros(144),
                        ITCZarr_del.loc[dict(scenario='ssp534-over')].mean('model').where(ITCZarr_del.loc[dict(scenario='ssp534-over')].mean('model')<0,other=0.0),
                        color='blue',alpha=0.35)
        ax.axis([-180,180,-0.65,0.65])
        ax.set_ylabel('ITCZ shift ($\degree$lat)')
        ax.text(-175,0.45,'SSP5-3.4, '+GWL_label)
        
        if figSave:
            fig.savefig(plotOutPathPaper+'ITCZ_shift_ssp534-over_'+targetGWL+'.svg')
        figi+=1
        
        # Scenario diff
        
        ITCZarr_del_scen = ITCZarr_OS.loc[dict(scenario='ssp534-over',period='fall')] - ITCZarr_OS.loc[dict(scenario='ssp126',period='rise')]
        
        if np.max(ITCZarr_del_scen.lon>180):
            ITCZarr_del_scen = ITCZarr_del_scen.assign_coords(lon=(((ITCZarr_del_scen.lon + 180) % 360) - 180))
            ITCZarr_del_scen = ITCZarr_del_scen.sortby('lon')
        
        fig = plt.figure(figi, figsize=(9,2))
        ax = plt.subplot(111)
        ax.plot(ITCZarr_del_scen.lon,ITCZarr_del_scen.mean('model'),color='black',linewidth=1)
        ax.fill_between(ITCZarr_del_scen.lon,np.zeros(144),
                        ITCZarr_del_scen.mean('model').where(ITCZarr_del_scen.mean('model')>0,other=0.0),
                        color='red',alpha=0.35)
        ax.fill_between(ITCZarr_del_scen.lon,np.zeros(144),
                        ITCZarr_del_scen.mean('model').where(ITCZarr_del_scen.mean('model')<0,other=0.0),
                        color='blue',alpha=0.35)
        ax.axis([-180,180,-0.65,0.65])
        ax.set_ylabel('ITCZ shift ($\degree$lat)')
        ax.text(-175,0.45,'SSP5-3.4 - SSP1-2.6, '+GWL_label)
        
        if figSave:
            fig.savefig(plotOutPathPaper+'ITCZ_shift_534-126_'+targetGWL+'.svg')
        figi+=1
        
        
        
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    






        
