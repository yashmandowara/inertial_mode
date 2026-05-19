# %%

import numpy as np
from inertial_mode import *
# import matplotlib.pyplot as plt
import glob, os

infile = '/data/seismo/zhichao/codes/proj_drot/dwnld-globalhs/output/hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2025.09.14.fits'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - 1))

# %%

plt.figure()
plt.pcolormesh(latMesh, r_dr, om, shading='auto')
# %%
