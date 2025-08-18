"""
How to procure GONG local Helioseismology 15 deg ring-diagram data?

1. visit    https://gong.nso.edu/
2. click    Subsurface Flow Products
3. click    GONG Data
4. click    Local Helioseismology
5. enter    Date Start: 020601
6. enter    Date Stop:  020606
7. click    Search
8. Copy link of the first .tar.gz file listed:
    https://gong2.nso.edu/oDM/rng/200206/mrrng020601/mrrng020601t0047.tar.gz
9. Open     https://gong2.nso.edu/oDM/rng

Download all from there and profit!!!
"""

# retrieve GONG local helioseismology 15 deg ring-diagram data
# and build flowmaps from it
# post-process the flowmaps to remove systematics and outliers
# interpolate the radius kernel to a common radius grid
# interpolate in longitude the ux and uy maps

#%%

import os, glob, tarfile
import numpy as np
from astropy.io import fits
from astropy.time import Time
from datetime import datetime

def find_latlon_gong(pos):
    lat_ID = 'hijklmnopqrstuv'
    plat = 52.5 - lat_ID.find(pos[0]) * 7.5
    lon1ID = '0123456789abcdefghijklmnopqrstuvwxyz'
    plon1= 10. * lon1ID.find(pos[1])
    lon2ID = 'abcdefghijklmnopqrst'
    plon2= 0.5 * lon2ID.find(pos[2])
    plon = plon1 + plon2
    return plat, plon

def read_impt_lines(p_temp, nx, ny, nr):
    fd = current_tar.extractfile(p_temp).readlines()
    data_x= np.genfromtxt(fd[nx+2:nx+2+nr])
    data_y= np.genfromtxt(fd[ny+2:ny+2+nr])
    return data_x[:,-4], data_y[:,-4], data_x[:,2], data_y[:,2], data_x[:,1], data_y[:,1]

dpatch= 7.5
nlat, nlon= int(180/dpatch), int(360/dpatch)
lat = np.arange(-90., 90., dpatch)[::-1]
lon_carr  = np.arange(0., 360., dpatch)
lon_stony = lon_carr - 180.

source= '/scratch/seismo/mandowara/GONG_LVL2'
target= '/scratch/seismo/mandowara/GONG_maps'

###############
list_all_targz = glob.glob(source + '/*.tar.gz')
list_actual_data = [t for t in list_all_targz if len(t)==59]
nt= len(list_actual_data)

fdate = [x[-18:-12] for x in list_actual_data]
fyear = [int('20'+x[:2]) for x in fdate]
fmonth= [int(x[2:4]) for x in fdate]
fday  = [int(x[4:]) for x in fdate]
ftime = [x[-11:-7] for x in list_actual_data]
fhour = [int(x[:2]) for x in ftime]
fmin  = [int(x[2:]) for x in ftime]
t_date= [datetime(a,b,c,d,e) for a,b,c,d,e in zip(fyear, fmonth, fday, fhour, fmin)]
t_fits= Time(t_date, scale='tai').fits
t_dcyr= Time(t_date, scale='tai').decimalyear

sort_time = np.argsort(t_dcyr)
t_dcyr = t_dcyr[sort_time]
t_fits = t_fits[sort_time]
list_actual_data = np.asarray(list_actual_data)[sort_time]

nr = 52
ux = np.zeros((nt, nr, nlat, nlon)) * np.nan
uy = np.zeros((nt, nr, nlat, nlon)) * np.nan
rx_cg = np.zeros((nt, nr, nlat, nlon)) * np.nan
ry_cg = np.zeros((nt, nr, nlat, nlon)) * np.nan
rx_md = np.zeros((nt, nr, nlat, nlon)) * np.nan
ry_md = np.zeros((nt, nr, nlat, nlon)) * np.nan

for it, t in enumerate(list_actual_data):
    print(t, end='\r')
    current_tar = tarfile.open(t)
    pos_list = [f for f in current_tar if f.name.find('/ve/INVERSIONS/mrrve') > -1]
    lines = current_tar.extractfile(pos_list[0]).readlines()
    nx, ny= [i for i,line in enumerate(lines) if line.find(b'lambda = 2.45E+00') != -1]
    for pos in pos_list:
        lat_p, lon_p = find_latlon_gong(pos.name[-3:])
        lat_i, lon_i = np.where(lat==lat_p)[0][0], np.where(lon_carr==lon_p)[0][0]
        ux[it,:,lat_i,lon_i], uy[it,:,lat_i,lon_i], rx_cg[it,:,lat_i,lon_i], ry_cg[it,:,lat_i,lon_i], rx_md[it,:,lat_i,lon_i], ry_md[it,:,lat_i,lon_i] = read_impt_lines(pos, nx, ny, nr)
    current_tar.close()

current_tar = tarfile.open(t)
pos_list = [f for f in current_tar if f.name.find('/ve/INVERSIONS/mrrve') > -1]
lines = current_tar.extractfile(pos_list[0]).readlines()
fd = current_tar.extractfile(pos).readlines()
data_x= np.genfromtxt(fd[nx+2:nx+2+nr])
r_target = data_x[:,0]

lon_carr+= dpatch

ux = np.roll(ux, -1, axis=-1)
uy = np.roll(uy, -1, axis=-1)
rx_md = np.roll(rx_md, -1, axis=-1)
ry_md = np.roll(ry_md, -1, axis=-1)
rx_cg = np.roll(rx_cg, -1, axis=-1)
ry_cg = np.roll(ry_cg, -1, axis=-1)

fits.writeto(target + '/ux_carr_raw.fits', ux, overwrite=True)
fits.writeto(target + '/uy_carr_raw.fits', uy, overwrite=True)
fits.writeto(target + '/radius_x_kernel_cog.fits', rx_cg, overwrite=True)
fits.writeto(target + '/radius_y_kernel_cog.fits', ry_cg, overwrite=True)
fits.writeto(target + '/radius_x_kernel_median.fits', rx_md, overwrite=True)
fits.writeto(target + '/radius_y_kernel_median.fits', ry_md, overwrite=True)

np.savez(target + '/metadata.npz', lat=lat, lon_carr=lon_carr, lon=lon_stony, r_target=r_target, t_mid_dec=t_dcyr, t_mid_fits=t_fits)
print(target)

#%%

from astropy.io import fits
import numpy as np
from scipy.interpolate import CubicSpline
import itertools

## Interpolate the radius kernel to a common radius grid --disabled--
def r_interpol(u_og, r_in, r_out):
    # if np.isnan(np.sum(u_og))==True:
    #     return u_og
    # else:
    #     intp = CubicSpline(r_in, u_og)
    #     return intp(r_out)
    return u_og

main_folder = '/scratch/seismo/mandowara/GONG_maps'
metadata = np.load(main_folder + '/metadata.npz')
ux_og = fits.getdata(main_folder + "/ux_carr_raw.fits")
uy_og = fits.getdata(main_folder + "/uy_carr_raw.fits")
ry_cg = fits.getdata(main_folder + '/radius_y_kernel_cog.fits')
ry_md = fits.getdata(main_folder + '/radius_y_kernel_median.fits')
rx_cg = fits.getdata(main_folder + '/radius_x_kernel_cog.fits')
rx_md = fits.getdata(main_folder + '/radius_x_kernel_median.fits')
nt, nr, nlat, nlon = ux_og.shape

r_out = np.linspace(0.949, 1., nr)

ux_ri = np.zeros((nt, len(r_out), nlat, nlon)) * np.nan
uy_ri = np.zeros((nt, len(r_out), nlat, nlon)) * np.nan

for i,j,k in itertools.product(range(nt), range(nlat), range(nlon)):
    ux_ri[i,:,j,k] = r_interpol(ux_og[i,:,j,k], rx_md[i,:,j,k], r_out)
    uy_ri[i,:,j,k] = r_interpol(uy_og[i,:,j,k], ry_md[i,:,j,k], r_out)

fits.writeto(main_folder + "/ux_carr_rintp.fits", ux_ri, overwrite=True)
fits.writeto(main_folder + "/uy_carr_rintp.fits", uy_ri, overwrite=True)

#%%

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.optimize import curve_fit
import itertools
from scipy.stats import median_abs_deviation, norm

def sinsoid(t, a1, a2, b):
    return a1 * np.cos(2* np.pi * t) + a2 * np.sin(2* np.pi * t) + b

def sinsoid_daily(t, a3, a4):
    return a3 * np.cos(2* np.pi * t * 365.25) + a4 * np.sin(2* np.pi * t * 365.25)

## outlier and yearly systematics removal
## no outlier removal needed for 15 deg tile data. no outliers detected

main_folder = '/scratch/seismo/mandowara/GONG_maps'
metadata = np.load(main_folder + '/metadata.npz')
lat = metadata["lat"]
lon = metadata["lon_carr"]
t   = metadata["t_mid_dec"]
ux_carr = fits.getdata(main_folder + "/ux_carr_rintp.fits")
uy_carr = fits.getdata(main_folder + "/uy_carr_rintp.fits")
nt, nr, nlat, nlon = ux_carr.shape

ux = np.asarray([np.roll(u, 2*i, axis=-1) for i,u in enumerate(ux_carr)])
uy = np.asarray([np.roll(u, 2*i, axis=-1) for i,u in enumerate(uy_carr)])
fits.writeto(main_folder + '/ux_stony_rintp.fits', ux, overwrite=True)
fits.writeto(main_folder + '/uy_stony_rintp.fits', uy, overwrite=True)

a1_init = 10.
a2_init = 10.
bx_init = np.nanmean(ux, axis=0)
by_init = np.nanmean(uy, axis=0)

ux_sysremoved = np.zeros_like(ux) * np.nan
uy_sysremoved = np.zeros_like(ux) * np.nan

a1x = np.zeros_like(ux[0]) * np.nan
a2x = np.zeros_like(ux[0]) * np.nan
a3x = np.zeros_like(ux[0]) * np.nan
a4x = np.zeros_like(ux[0]) * np.nan
bx  = np.zeros_like(ux[0]) * np.nan
a1y = np.zeros_like(ux[0]) * np.nan
a2y = np.zeros_like(ux[0]) * np.nan
a3y = np.zeros_like(ux[0]) * np.nan
a4y = np.zeros_like(ux[0]) * np.nan
by  = np.zeros_like(ux[0]) * np.nan

### median removal 1
ux_md1 = np.nanmedian(ux, axis=0)[None]
uy_md1 = np.nanmedian(uy, axis=0)[None]
ux = ux - ux_md1
uy = uy - uy_md1

### Outlier rejection 1
xsig1 = 3*median_abs_deviation(ux, axis=0, nan_policy='omit')/norm.ppf(0.75)
ysig1 = 3*median_abs_deviation(uy, axis=0, nan_policy='omit')/norm.ppf(0.75)
mask_x1 = (ux < -xsig1) | (ux > xsig1)
mask_y1 = (uy < -ysig1) | (uy > ysig1)
mask_1  = mask_y1 | mask_x1
ux[mask_1], uy[mask_1] = np.nan, np.nan

### yearly variation removal
worked_num = 0
for i,j,k in itertools.product(range(nr), range(nlat), range(nlon)):
    if len(ux[~np.isnan(ux[:,i,j,k]),i,j,k]) != 0:
        worked_num += 1
        nonan = np.isfinite(ux[:,i,j,k]) & np.isfinite(uy[:,i,j,k])
        ux_ijk_nonan, uy_ijk_nonan, t_ijk_nonan = ux[:,i,j,k][nonan], uy[:,i,j,k][nonan], t[nonan]

        fit_x = curve_fit(sinsoid, t_ijk_nonan, ux_ijk_nonan)[0]
        res_x = ux_ijk_nonan - sinsoid(t_ijk_nonan, *fit_x)
        fit_x_daily = curve_fit(sinsoid_daily, t_ijk_nonan, ux_ijk_nonan)[0]
        res_x = res_x - sinsoid_daily(t_ijk_nonan, *fit_x_daily)
        fit_y = curve_fit(sinsoid, t_ijk_nonan, uy_ijk_nonan)[0]
        res_y = uy_ijk_nonan - sinsoid(t_ijk_nonan, *fit_y)
        fit_y_daily = curve_fit(sinsoid_daily, t_ijk_nonan, uy_ijk_nonan)[0]
        res_y = res_y - sinsoid_daily(t_ijk_nonan, *fit_y_daily)

        a1x[i,j,k], a2x[i,j,k], bx[i,j,k] = fit_x
        a1y[i,j,k], a2y[i,j,k], by[i,j,k] = fit_y
        a3x[i,j,k], a4x[i,j,k] = fit_x_daily
        a3y[i,j,k], a4y[i,j,k] = fit_y_daily

        ux_sysremoved[nonan,i,j,k] = res_x
        uy_sysremoved[nonan,i,j,k] = res_y

### median removal 2
ux_sysremoved = ux_sysremoved - np.nanmedian(ux_sysremoved, axis=0)[None]
uy_sysremoved = uy_sysremoved - np.nanmedian(uy_sysremoved, axis=0)[None]

### Outlier rejection 2
xsig2 = 3*median_abs_deviation(ux_sysremoved, axis=0, nan_policy='omit')/norm.ppf(0.75)
ysig2 = 3*median_abs_deviation(uy_sysremoved, axis=0, nan_policy='omit')/norm.ppf(0.75)
mask_x2 = (ux_sysremoved < -xsig2) | (ux_sysremoved > xsig2)
mask_y2 = (uy_sysremoved < -ysig2) | (uy_sysremoved > ysig2)
mask_2  = mask_y2 | mask_x2
ux_sysremoved[mask_2], uy_sysremoved[mask_2] = np.nan, np.nan

np.savez(main_folder + '/removed_systematics.npz', xsig1=xsig1, ysig1=ysig1, a1x=a1x, a1y=a1y, a2x=a2x, a2y=a2y, a3x=a3x, a3y=a3y, a4x=a4x, a4y=a4y, bx=bx, by=by, xsig2=xsig2, ysig2=ysig2)

fits.writeto(main_folder + '/ux_stony_sysr.fits', ux_sysremoved, overwrite=True)
fits.writeto(main_folder + '/uy_stony_sysr.fits', uy_sysremoved, overwrite=True)

ux_sysremoved_carr = np.asarray([np.roll(u, -2*i, axis=-1) for i,u in enumerate(ux_sysremoved)])
uy_sysremoved_carr = np.asarray([np.roll(u, -2*i, axis=-1) for i,u in enumerate(uy_sysremoved)])

fits.writeto(main_folder + '/ux_carr_sysr.fits', ux_sysremoved_carr, overwrite=True)
fits.writeto(main_folder + '/uy_carr_sysr.fits', uy_sysremoved_carr, overwrite=True)

#%%
# This code interpolates in longitude the ux and uy maps

import numpy as np
from astropy.io import fits
from scipy.interpolate import interp1d
import itertools

## interpolation in longitude

main_folder = '/scratch/seismo/mandowara/GONG_maps'
metadata = np.load(main_folder + '/metadata.npz')
lat = metadata["lat"]
lon = metadata["lon"]
lon_carr = metadata["lon_carr"]
t   = metadata["t_mid_dec"]

ux_stony_sysr = fits.open(main_folder + '/ux_stony_sysr.fits')[0].data
uy_stony_sysr = fits.open(main_folder + '/uy_stony_sysr.fits')[0].data

ux_stony_final = np.zeros_like(ux_stony_sysr) * np.nan
uy_stony_final = np.zeros_like(ux_stony_sysr) * np.nan

nt, nr, nlat, nlon = ux_stony_sysr.shape

for i,j,k in itertools.product(range(nt), range(nr), range(nlat)):
    valid_mask = np.isfinite(ux_stony_sysr[i,j,k])
    valid_idx = np.where(valid_mask)[0]
    nvalid = len(ux_stony_sysr[i,j,k,valid_mask])
    if nvalid >= 4:
        kind_intpol = 'cubic'
    elif nvalid == 3:
        kind_intpol = 'quadratic'
    elif nvalid == 2:
        kind_intpol = 'slinear'
    elif nvalid <= 1:
        continue
    intp_x = interp1d(lon[valid_idx], ux_stony_sysr[i,j,k,valid_idx], kind=kind_intpol)
    intp_y = interp1d(lon[valid_idx], uy_stony_sysr[i,j,k,valid_idx], kind=kind_intpol)
    ux_stony_final[i,j,k,valid_idx[0]:valid_idx[-1]+1] = intp_x(lon[valid_idx[0]:valid_idx[-1]+1])
    uy_stony_final[i,j,k,valid_idx[0]:valid_idx[-1]+1] = intp_y(lon[valid_idx[0]:valid_idx[-1]+1])

fits.writeto(main_folder + '/ux_stony_final.fits', ux_stony_final, overwrite=True)
fits.writeto(main_folder + '/uy_stony_final.fits', uy_stony_final, overwrite=True)

ux_carr_final = np.asarray([np.roll(u, -2*i, axis=-1) for i,u in enumerate(ux_stony_final)])
uy_carr_final = np.asarray([np.roll(u, -2*i, axis=-1) for i,u in enumerate(uy_stony_final)])

fits.writeto(main_folder + '/ux_carr_final.fits', ux_carr_final, overwrite=True)
fits.writeto(main_folder + '/uy_carr_final.fits', uy_carr_final, overwrite=True)

# %%
