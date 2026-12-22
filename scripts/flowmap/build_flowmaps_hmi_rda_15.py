# %%
# data rearrangement into fits Table
#
# Needs NetDRMS `show_info` on PATH (e.g. on "swanl1"). Load the modules in your
# shell BEFORE starting Python; the script only checks that show_info is found:
#   module load GCC/12.2.0 GSL/2.7 intel/2023.03 NetDRMS/2024.02.1-1

import numpy as np
import glob, re, shutil, subprocess
from astropy.time import Time, conf as time_conf
from astropy.io import fits
from astropy.table import Table
import pandas as pd
from inertial_mode.config import RAW_FOLDER_fd15, MAIN_FOLDER_fd15, ensure_dir
ensure_dir(RAW_FOLDER_fd15)   # creates raw/ (and MAIN_FOLDER_fd15) on a fresh machine
from inertial_mode.post_processing import relate_lon

loc_file_loc = MAIN_FOLDER_fd15 + '/hmi15_locs.txt'
cmlon_file = MAIN_FOLDER_fd15 + '/cmlon.txt'
timestep_file = MAIN_FOLDER_fd15 + '/timestep.txt'

if shutil.which('show_info') is None:
    raise RuntimeError(
        'NetDRMS `show_info` not found on PATH. Run this on a host with DRMS access '
        '(e.g. "swanl1") after loading the modules in your shell:\n'
        '  module load GCC/12.2.0 GSL/2.7 intel/2023.03 NetDRMS/2024.02.1-1')

def show_info(*args, outfile=None):
    """Run `show_info` (no shell) and return its stdout; optionally also write it to `outfile`."""
    cmd = ['show_info', *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f'{" ".join(cmd)} failed ({res.returncode}):\n{res.stderr}')
    if outfile is not None:
        with open(outfile, 'w') as f:
            f.write(res.stdout)
        print(f'Executed: {" ".join(cmd)} > {outfile}')
    return res.stdout

last_carr = show_info('hmi.rdVflows_fd15_frame[$][$]', '-i')
last_carr = int(re.split(r'[\t\n]+', last_carr)[1][-10:-6])

#### Need to do this on "swanl1" or whichever server has access to DRMS
#### Should be commented, if not needed.
show_info(f'hmi.rdVflows_fd15_frame[2090-{last_carr}]', '-iAP', outfile=loc_file_loc)
show_info(f'hmi.rdvfitsf_fd15[2090-{last_carr}][][][00][00]', 'key=CarrRot,CMLon', outfile=cmlon_file)
show_info(f'hmi.rdvfitsf_fd15[2090-{last_carr}][][][00][00]', 'key=MidTime', outfile=timestep_file)

with open(loc_file_loc) as f:
    loc_file = f.read()
loc_list = re.split(r'[\t\n]+', loc_file)[4::3]

lat = np.arange(-90, 97.5, 7.5)[1:-1][::-1]
lon = np.arange(-180., 180., 2.5)
lon_carr = np.arange(2.5, 360.+2.5, 2.5)

with open(timestep_file) as f:
	t_mid = f.readlines()

t_mid = list(map(lambda s: s.strip(), t_mid[1:]))
t_mid_fits= [x.replace('_TAI','').replace('_','T').replace('.','-') for x in t_mid]
# astropy's fast C string parser segfaults on long lists here (seen with
# astropy 7.1.0 / numpy 2.3.2), so parse with the pure-Python one.
with time_conf.set_temp('use_fast_parser', 'False'):
    t_mid_time = Time(t_mid_fits, scale='tai')
t_mid_dec = t_mid_time.decimalyear
t_mid_isot= t_mid_time.isot

#### Kernel parameters
## target radius [R_sun]
## trade-off parameter
## center-of-gravity [R_Sun]
## 1st quartile [R_Sun]
## 2nd quartile [R_Sun]        ----> Median
## 3rd quartile [R_Sun]
## interquartile range [R_Sun] ----> 3rd-1st
## velocity [m/s]
## uncertainty [m/s]

#### Finding gridsize
temp_ux = glob.glob(loc_list[10]+'Ux/*')[10]
array_ux = np.loadtxt(temp_ux)
r_target = array_ux[:,0]
nr = len(r_target)
nt = len(t_mid_isot)
nlat = len(lat)
nlon = len(lon)

CarrRot, CMLon = np.loadtxt(cmlon_file, skiprows=1).T

np.savez(MAIN_FOLDER_fd15 + '/metadata_raw.npz', r_target=r_target, t_mid_isot=t_mid_isot, t_mid_dec=t_mid_dec, lat=lat, lon_stony_full=lon,
         lon_stony=lon[::3], CarrRot=CarrRot.astype(int), CMLon=CMLon, lon_carr_full=lon_carr, lon_carr=lon_carr[2::3])

assert(nt==len(loc_list))
print(f'Total Nt: {nt}')

for crr in np.unique(CarrRot.astype(int)):
    # crr = 2100
    hdulist= fits.HDUList()
    for i, cm in enumerate(CMLon[CarrRot==crr]):
        ux_files = glob.glob(np.array(loc_list)[CarrRot==crr][i]+'Ux/*')
        if not ux_files:
            # record has no data in SUMS (e.g. **_NO_sudir_**): leave this frame out,
            # it ends up as a NaN time step like any other missing frame
            print(f'WARNING: no Ux files for CarrRot {crr}, CMLon {cm:g}; frame skipped')
            continue
        for j, temp_ux in enumerate(ux_files):
            # temp_ux = glob.glob(loc_list[10]+'Ux/*')[10]
            temp_uy = temp_ux.replace('Ux', 'Uy')

            array_ux = np.loadtxt(temp_ux)
            array_uy = np.loadtxt(temp_uy)

            cr = int(temp_ux[-24:][:4])

            # CMLon of record
            cmlon = re.search(r':.*\..*_', temp_ux[-24:]).group()
            cmlon = float(cmlon[1:-1])

            # Stonhurst longitude of record
            loncm = re.search(r'_.*\..*[WE]', temp_ux[-24:]).group()
            if loncm[-1] == 'W':
                loncm = float(loncm[1:-1])
            elif loncm[-1] == 'E':
                loncm = -float(loncm[1:-1])

            # latitude of record
            lathg = re.search(r'[WE].*\..*[NS]', temp_ux[-24:]).group()
            if lathg[-1] == 'N':
                lathg = float(lathg[1:-1])
            elif lathg[-1] == 'S':
                lathg = -float(lathg[1:-1])

            # Carrington longitude of record
            lonhg = cmlon + loncm
            if abs(lonhg) > 360:
                lonhg = lonhg % 360
            if lonhg <= 0:
                lonhg = lonhg + 360
            # print(lathg, lonhg)

            table_uxy = np.column_stack((array_ux, array_uy))
            table_latlon = np.column_stack((np.array([lathg, lonhg, loncm]*nr).reshape(3,nr,order='F')))

            if j==0:
                table_uxy_crcm = np.column_stack((table_uxy, table_latlon))
            else:
                table_uxy = np.column_stack((table_uxy, table_latlon))
                table_uxy_crcm = np.vstack((table_uxy_crcm, table_uxy))

        xy_table = Table(table_uxy_crcm)
        ncols = table_uxy_crcm.shape[1]
        oldnames = np.arange(ncols)
        newnames = ['r_x', 'mu_x', 'rcg_x', 'rq1_x', 'rmd_x', 'rq3_x', 'rq3m1_x', 'ux', 'err_x',
                    'r_y', 'mu_y', 'rcg_y', 'rq1_y', 'rmd_y', 'rq3_y', 'rq3m1_y', 'uy', 'err_y',
                    'lathg', 'lonhg', 'loncm']
        for olds, news in zip(oldnames, newnames):
            xy_table.rename_column('col'+str(olds), news)
        hdulist.append(fits.BinTableHDU(xy_table, name=str(cm)))
    hdulist.writeto(RAW_FOLDER_fd15+f'/{crr}.fits', overwrite=True)
    print(RAW_FOLDER_fd15+f'/{crr}.fits')


# %%
# read stored data and arrange into raw stonyhurst flowmaps
# store raw flowmaps and create dictionary to store grid information

import pickle
import numpy as np
from astropy.table import Table
from astropy.io import fits
from astropy.time import Time

# grid_data  = fits.open(RAW_FOLDER_fd15+'/grid_queries.fits')
metadata = np.load(MAIN_FOLDER_fd15+ '/metadata_raw.npz')

### Longitude grid finalization
lonhg_full = metadata['lon_carr_full']
loncm_full = metadata['lon_stony_full']
loncm = metadata['lon_stony']
lonhg = metadata['lon_carr']
nlon  = len(loncm_full)

### Latitude grid finalization
lathg = metadata['lat']
nlat  = len(lathg)

### radius grid finalization
r     = metadata['r_target']
nr    = len(r)

t_mid_dec = metadata['t_mid_dec']
t_mid_isot= metadata['t_mid_isot']

### empty data arrays
iter_crms = np.asarray([[x,y] for x in (np.unique(metadata['CarrRot'])) for y in (np.unique(metadata['CMLon'])[::-1])])
# iter_crms = np.column_stack((metadata['CarrRot'], metadata['CMLon']))
# nt = len(iter_crms)
nt = len(np.unique(metadata['CarrRot'])) * len(np.unique(metadata['CMLon']))
ux = np.zeros((nt, nr, nlat, nlon)) * np.nan
uy = np.zeros((nt, nr, nlat, nlon)) * np.nan
t_mid_dec_st = np.zeros(nt)*np.nan
# t_mid_isot_st = np.empty(nt, dtype="S23")

for cr in np.unique(metadata['CarrRot']):
	query_cr = fits.open(RAW_FOLDER_fd15+f'/{cr}.fits')
	for idx_cl in np.arange(1,len(query_cr)):
		cl = int(float(query_cr[idx_cl].name))
		# it = (iter_crms == (cr, cl)).all(axis=1).nonzero()[0][0]
		itt = np.where((metadata['CarrRot']==cr) & (metadata['CMLon']==cl))[0][0]
		it = np.where((iter_crms[:,0]==cr) & (iter_crms[:,1]==cl))[0][0]
		# t_mid_isot_st[it] = t_mid_isot[itt]
		t_mid_dec_st[it] = t_mid_dec[itt]
		query_crcl = Table(query_cr[idx_cl].data)
		# print(cr, cl, end='\r')
		for r_temp in r:
			r_idx = np.where(r==r_temp)[0][0]
			query_r= query_crcl[(query_crcl['r_x']==r_temp)]
			loncm_argsort = np.argsort(loncm_full)
			lathg_argsort = np.argsort(lathg)
			# cast string to float
			loncm_data = query_r['loncm'].astype(float)
			lathg_data = query_r['lathg'].astype(float)
			# look for the indices of the meta-data in the sorted parameter arrays
			loncm_search = np.searchsorted(loncm_full, loncm_data, sorter=loncm_argsort)
			lathg_search = np.searchsorted(lathg, lathg_data, sorter=lathg_argsort)
			# convert the sorted to unsorted indices
			loncm_indices = loncm_argsort[loncm_search]
			lathg_indices = lathg_argsort[lathg_search]
			ux[it,r_idx,lathg_indices,loncm_indices] = query_r['ux']
			uy[it,r_idx,lathg_indices,loncm_indices] = query_r['uy']
	query_cr.close()

val_t = np.where(np.isfinite(t_mid_dec_st))[0]
st, et = val_t[0], val_t[-1]+1

fits.writeto(MAIN_FOLDER_fd15 + '/ux_stony_raw.fits', ux[st:et], overwrite=True)
fits.writeto(MAIN_FOLDER_fd15 + '/uy_stony_raw.fits', uy[st:et], overwrite=True)
print(MAIN_FOLDER_fd15 + '/uy_stony_raw.fits')

t_set = t_mid_dec_st[st:et]
tt = pd.Series(t_set)
t_temp = tt.interpolate()
# for jt in np.arange(len(t_set)):
#     t_temp.append(tt(jt))
# t_temp = np.asarray(t_temp)

rdvgrids = {}
rdvgrids['t'] = iter_crms[st:et]
rdvgrids['t_mid_decyear'] = t_temp
rdvgrids['r'] = r
rdvgrids['lats'] = lathg
rdvgrids['lons_stony_full'] = loncm_full
rdvgrids['lons_carr_full'] = lonhg_full
rdvgrids['lons_stony'] = loncm
rdvgrids['lons_carr'] = lonhg

# save grid information
outfile = open(f'{MAIN_FOLDER_fd15}/metadata.pickle', 'wb')
pickle.dump(rdvgrids, outfile)
outfile.close()

np.savez(MAIN_FOLDER_fd15 + '/metadata.npz', r_target=r_target, t_mid_dec=t_temp, lat=lat, lon_stony_full=lon,
         lon_stony=lon[::3], t = iter_crms[st:et], lon_carr_full=lon_carr, lon_carr=lon_carr[2::3])

# %%
# iter_crms_j = np.column_stack((metadata['CarrRot'], metadata['CMLon']))
# len(iter_crms_j)
# (iter_crms_j == (cr, cl)).all(axis=1).nonzero()[0][0]
# len(iter_crms[st:et])
# t_mid_dec_st

# %%
# subtract 1-year systematics from ux and uy

# import basic packages
import numpy as np
from astropy.io import fits
import pickle
from scipy.optimize import least_squares

# # import custom packages
# from zclpy3.Proxauf.pipeutils_zhichao import relate_lon

tile_size = 15
# first_timestep_rdv = [2096,240]
# last_timestep_rdv = [2234,15]
path_data_in = f'{MAIN_FOLDER_fd15}'
path_data_out = f'{MAIN_FOLDER_fd15}'

nt_cr = int(360 // tile_size)

# read grid meta-data
infile = open('%s/metadata.pickle' % (path_data_in), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr_full'], rdvgrids['lons_stony_full']

dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# read velocities
ux_map_stony = fits.open('%s/ux_stony_raw.fits' % (path_data_in))[0].data
uy_map_stony = fits.open('%s/uy_stony_raw.fits' % (path_data_in))[0].data
k_ref = 29

# number of available timesteps for each disk coordinate
nc_coord = np.count_nonzero(~np.isnan(ux_map_stony[:,k_ref,:,:]),axis=(0))

ind_coord = np.where(nc_coord != 0)
ind_coord = np.array(list(zip(ind_coord[0], ind_coord[1])))

# 1-year frequency
cr_sec = 27.2753 * 86400
dt_sec = cr_sec/nt_cr
year_sec = 365 * 86400
nu_1y = dt_sec/year_sec

# 1-year sinusoid with time-independent offset
def sinusoid(a, t, c=None):

    if c == None:
        c = [None] * len(a)

    if c[0] != None:
        a_cos = c[0]
    else:
        a_cos = a[0]
    if c[1] != None:
        a_sin = c[1]
    else:
        a_sin = a[1]
    if c[2] != None:
        b = c[2]
    else:
        b = a[2]

    output = a_cos * np.cos(2 * np.pi * nu_1y * t) + a_sin * np.sin(2 * np.pi * nu_1y * t) + b

    return output

def sinusoid_resid(a, t, input, c=None):

    model = sinusoid(a, t, c)

    resid = input - model

    return resid

# perform sinusoidal fit to ux and uy
ux_fit_stony = np.zeros_like(ux_map_stony) * np.nan
uy_fit_stony = np.zeros_like(uy_map_stony) * np.nan
amp_cos = 10
amp_sin = 10
bx = np.nanmean(ux_map_stony,axis=(0,3))
by = np.nanmean(uy_map_stony,axis=(0,3))
ind_t = np.arange(len(t))
k_list = np.arange(len(r))
ax_fit_stony = np.zeros((ux_map_stony[0].shape + (3,))) * np.nan
ay_fit_stony = np.zeros((ux_map_stony[0].shape + (3,))) * np.nan
for k in k_list:
    print(k)
    for (i, j) in ind_coord:
        ux_temp = ux_map_stony[:,k,i,j]
        uy_temp = uy_map_stony[:,k,i,j]
        mx_temp = ~np.isnan(ux_temp)
        my_temp = ~np.isnan(uy_temp)
        ax_init = [amp_cos, amp_sin, bx[k,i]]
        ay_init = [amp_cos, amp_sin, by[k,i]]
        try:
            resx = least_squares(sinusoid_resid, ax_init, args=(ind_t[mx_temp], ux_temp[mx_temp], None))
            resy = least_squares(sinusoid_resid, ay_init, args=(ind_t[my_temp], uy_temp[my_temp], None))
            if not resx.success:
                raise RuntimeError(resx.message)
            else:
                ax_fit_stony[k,i,j] = resx.x
            if not resy.success:
                raise RuntimeError(resy.message)
            else:
                ay_fit_stony[k,i,j] = resy.x
        except RuntimeError as error_message:
            print('error: k = %d, i = %d, j = %d: fitting failed: %s' % (k, i, j, error_message))

# get sinusoid fits from fit parameters
for k in k_list:
    # print(k, end='\r')
    for (i, j) in ind_coord:
        ux_fit_stony[:,k,i,j] = sinusoid(ax_fit_stony[k,i,j,:], ind_t, None)
        uy_fit_stony[:,k,i,j] = sinusoid(ay_fit_stony[k,i,j,:], ind_t, None)

# -----------------------------------------------

# subtract sinusoid fit from ux and uy
ux_sub_stony = ux_map_stony - ux_fit_stony
uy_sub_stony = uy_map_stony - uy_fit_stony

lon_ind = relate_lon(t,lons_carr,lons_stony)

# save systematics-subtracted velocities
hdu = fits.PrimaryHDU(ux_sub_stony)
hdu.writeto('%s/ux_stony_sub.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(uy_sub_stony)
hdu.writeto('%s/uy_stony_sub.fits' % (path_data_out),overwrite=True)

# save fit parameters for systematics
hdu = fits.PrimaryHDU(ax_fit_stony)
hdu.writeto('%s/ax_stony_sub.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(ay_fit_stony)
hdu.writeto('%s/ay_stony_sub.fits' % (path_data_out),overwrite=True)

# -----------------------------------------------

print('script subtract_systematics.py successfully finished')

# %%
# interpolate ux and uy in longitude

# -----------------------------------------------

# import basic packages
import numpy as np
from astropy.io import fits
import pickle
from scipy.interpolate import interp1d

tile_size = 15
# first_timestep_rdv = [2096,240]
# last_timestep_rdv = [2234,15]
path_data_in = f'{MAIN_FOLDER_fd15}'
path_data_out = f'{MAIN_FOLDER_fd15}'

# -----------------------------------------------

nt_cr = int(360 // tile_size)

# -----------------------------------------------

# read grid meta-data
infile = open('%s/metadata.pickle' % (path_data_in), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr_full'], rdvgrids['lons_stony_full']

dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# -----------------------------------------------

# read velocities
ux_sub_stony = fits.open('%s/ux_stony_sub.fits' % (path_data_in))[0].data
uy_sub_stony = fits.open('%s/uy_stony_sub.fits' % (path_data_in))[0].data
nt,nr,nlat = ux_sub_stony.shape[:-1]
print(nt)
# the longitude grid to which the data should be interpolated
dlon_intpol = 7.5

nlon_intpol = int(360/dlon_intpol)
lons_intpol_stony = np.linspace(-180,180-dlon_intpol,nlon_intpol)
lons_intpol_carr = np.linspace(dlon_intpol,360,nlon_intpol)

# -----------------------------------------------

ux_intpollon_stony = np.zeros((nt,nr,nlat,nlon_intpol)) * np.nan
uy_intpollon_stony = np.zeros((nt,nr,nlat,nlon_intpol)) * np.nan

k_ref = 29

# interpolate the velocity data in longitude
for it in range(nt):
    print('\r%d/%d' % (it+1,nt), end='', flush=True)
    for j in range(nlat):
        ux_temp = ux_sub_stony[it,:,j,:]
        uy_temp = uy_sub_stony[it,:,j,:]
        mx_temp = ~np.isnan(ux_temp[k_ref,:])
        nx = np.count_nonzero(mx_temp)
        if nx >= 1:
            lons_stony_temp = lons_stony[mx_temp]
            lons_stony_intpol_first = int((lons_stony_temp[0]/dlon_intpol)) * dlon_intpol
            lons_stony_intpol_last = int((lons_stony_temp[-1]/dlon_intpol)) * dlon_intpol
            nlon_stony_intpol_temp = int((lons_stony_intpol_last - lons_stony_intpol_first)/dlon_intpol)
            lons_stony_intpol_temp = np.linspace(lons_stony_intpol_first, lons_stony_intpol_last, nlon_stony_intpol_temp+1)
            ind_lons_stony_intpol_temp = np.array([list(lons_intpol_stony).index(elem) for elem in lons_stony_intpol_temp])
            ind_lons_stony_temp = np.array([list(lons_stony).index(elem) for elem in lons_stony_temp])
            if np.array([elem not in lons_stony_temp for elem in lons_stony_intpol_temp]).any():
                if nx >= 4:
                    kind_intpol = 'cubic'
                elif nx == 3:
                    kind_intpol = 'quadratic'
                elif nx == 2:
                    kind_intpol = 'slinear'
                for k in range(nr):
                    intpol_x = interp1d(lons_stony_temp, ux_temp[k,mx_temp], kind=kind_intpol)
                    intpol_y = interp1d(lons_stony_temp, uy_temp[k,mx_temp], kind=kind_intpol)
                    ux_intpollon_stony[it,k,j,ind_lons_stony_intpol_temp] = intpol_x(lons_stony_intpol_temp)
                    uy_intpollon_stony[it,k,j,ind_lons_stony_intpol_temp] = intpol_y(lons_stony_intpol_temp)
            else:
                ux_intpollon_stony[it,:,j,ind_lons_stony_intpol_temp] = np.copy(ux_sub_stony[it,:,j,ind_lons_stony_temp])
                uy_intpollon_stony[it,:,j,ind_lons_stony_intpol_temp] = np.copy(uy_sub_stony[it,:,j,ind_lons_stony_temp])
print()

lon_ind_intpol = relate_lon(t,lons_intpol_carr,lons_intpol_stony)

# loop over all timesteps
ux_intpollon_carr = np.zeros_like(ux_intpollon_stony) * np.nan
uy_intpollon_carr = np.zeros_like(uy_intpollon_stony) * np.nan
for it, (cr, cmlon) in enumerate(t):
    # reindex to Carrington
    lonst_indices_intpol = lon_ind_intpol[it,:,1]
    lonst_indices_intpol_carr = lon_ind_intpol[it,:,3]
    ux_intpollon_carr[it,:,:,lonst_indices_intpol_carr] = ux_intpollon_stony[it,:,:,lonst_indices_intpol]
    uy_intpollon_carr[it,:,:,lonst_indices_intpol_carr] = uy_intpollon_stony[it,:,:,lonst_indices_intpol]

# -----------------------------------------------

# save interpolated velocities
hdu = fits.PrimaryHDU(ux_intpollon_stony)
hdu.writeto('%s/ux_stony_intp.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(uy_intpollon_stony)
hdu.writeto('%s/uy_stony_intp.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(ux_intpollon_carr)
hdu.writeto('%s/ux_carr_intp.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(uy_intpollon_carr)
hdu.writeto('%s/uy_carr_intp.fits' % (path_data_out),overwrite=True)

# rdvgrids['lons_intpol_stony'] = lons_intpol_stony
# rdvgrids['lons_intpol_carr'] = lons_intpol_carr

# # save grid meta-data for interpolated velocities
# outfile = open('%s/metadata.pickle' % (path_data_out), 'wb')
# pickle.dump(rdvgrids, outfile)
# outfile.close()

# -----------------------------------------------

print('script interpolate_data_longitude.py successfully finished')
