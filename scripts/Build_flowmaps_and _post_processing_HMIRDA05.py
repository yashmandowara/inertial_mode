# %%
# read and store raw data
import drms
import pandas as pd
import itertools, time, glob, pickle, sys
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.table import Table
from scipy.interpolate import interp1d
from scipy.optimize import least_squares

save_folder= '/scratch/seismo/mandowara/HMIRDA05/raw'

### Time grid
query_time = drms.Client(server='JSOC').query('hmi.rdubinserD_fd05[][][][0][0][0]', key='CarrRot, CMLon, MidTime')
query_time = Table.from_pandas(query_time)

### Depth grid
query_depth= drms.Client(server='JSOC').query('hmi.rdubinserD_fd05[2100][300][][0][0][]',
	key='RadialOrder, RtMin_0, RtMin_1, RtMin_2, RtMin_3, RtMax_0, RtMax_1, RtMax_2, RtMax_3')
query_depth= Table.from_pandas(query_depth)

### horizontal grid extremes
query_hgrid= drms.Client(server='JSOC').query('hmi.rdubinserD_fd05[2100][300][][0][0][0]',
	key='LatMin, LatMax, LonMin, LonMax, LonCM_step, LatHG_step')
query_hgrid= Table.from_pandas(query_hgrid)

hdulist = fits.HDUList()
hdulist.append(fits.BinTableHDU(query_time, name='time_grid_query'))
hdulist.append(fits.BinTableHDU(query_depth, name='depth_grid_query'))
hdulist.append(fits.BinTableHDU(query_hgrid, name='horizontal_grid_query'))
hdulist.writeto(save_folder+'/grid_queries.fits', overwrite=True)
#### read: ff=fits.open(); Table(ff[1].data).to_pandas()

cr_list = np.unique(query_time['CarrRot'])
cr_done = glob.glob(save_folder+'/*')
# cr_tobedone = []
# for x in cr_list:
# 	x_loc = save_folder+f'/{x}.fits'
# 	if x_loc in cr_done:
# 		cr_tobedone.append(False)
# 	else:
# 		cr_tobedone.append(True)

for cr in cr_list:#[cr_tobedone]:
	cl_arr = query_time[(query_time['CarrRot']==cr)]['CMLon']
	hdulist= fits.HDUList()
	for cl in cl_arr:
		print(cr, cl, end="\r")
		query = drms.Client(server='JSOC').query(f'hmi.rdubinserD_fd05[{cr}][{cl}]', key='LonCM, Ux, Uy, LatHG, RadialOrder')
		query = Table.from_pandas(query)
		hdulist.append(fits.BinTableHDU(query, name=str(cl)))
		time.sleep(1)
	hdulist.writeto(save_folder+f'/{cr}.fits')


# %%
# read stored data and arrange into raw stonyhurst flowmaps

import pickle
import itertools
import numpy as np
from astropy.table import Table
from astropy.io import fits
from astropy.time import Time
from scipy.interpolate import interp1d

raw_folder = '/scratch/seismo/mandowara/HMIRDA05/raw'
main_folder= '/scratch/seismo/mandowara/HMIRDA05'
grid_data  = fits.open(raw_folder+'/grid_queries.fits')

### Time grid, ### Depth grid, ### horizontal grid extremes
query_time = Table(grid_data[1].data)
query_depth= Table(grid_data[2].data)
query_hgrid= Table(grid_data[3].data)

### time grid finalization
crms = (query_time['CarrRot'], query_time['CMLon'])
t_mid = query_time['MidTime']
# nt    = len(t_mid)
t_mid_fits = [x.replace('_TAI','').replace('_','T').replace('.','-') for x in t_mid]
for ii, x in enumerate(t_mid_fits):
	t_mid_fits[ii] = x[:-2] + '.' + x[-1]

t_mid_dec = Time(t_mid_fits, scale='tai').decimalyear
t_mid_isot = Time(t_mid_fits, scale='tai').isot

### Longitude grid finalization
dlon  = query_hgrid['LonCM_step'][0]
lonhg = np.arange(0., 360., dlon)
loncm = np.arange(-180., 180., dlon)
nlon  = len(lonhg)

### Latitude grid finalization
dlat  = query_hgrid['LatHG_step'][0]
lathg = np.arange(query_hgrid['LatMin'][0], query_hgrid['LatMax'][0]+dlat, dlat)
nlat  = len(lathg)

### radius grid finalization
rador = np.unique(query_depth['RadialOrder'])
nr    = len(rador)
r     = [np.unique(query_depth['RtMin_0']+query_depth['RtMax_0'])[0]/2.,
		 np.unique(query_depth['RtMin_1']+query_depth['RtMax_1'])[0]/2.,
		 np.unique(query_depth['RtMin_2']+query_depth['RtMax_2'])[0]/2.,
		 np.unique(query_depth['RtMin_3']+query_depth['RtMax_3'])[0]/2.]
r     = np.round(np.asarray(r), 6)

### empty data arrays
iter_crms = np.asarray([[x,y] for x in (np.unique(query_time['CarrRot'])) for y in (np.unique(query_time['CMLon'])[::-1])])
nt = len(np.unique(query_time['CarrRot'])) * len(np.unique(query_time['CMLon']))
ux = np.zeros((nt, nr, nlat, nlon)) * np.nan
uy = np.zeros((nt, nr, nlat, nlon)) * np.nan
t_mid_dec_st = np.zeros(nt)*np.nan
t_mid_isot_st = np.empty(nt, dtype="S23")

for cr in np.unique(query_time['CarrRot']):
	query_cr = fits.open(raw_folder+f'/{cr}.fits')
	for idx_cl in np.arange(1,len(query_cr)):
		cl = int(query_cr[idx_cl].name)
		itt = np.where((query_time['CarrRot']==cr) & (query_time['CMLon']==cl))[0][0]
		it = np.where((iter_crms[:,0]==cr) & (iter_crms[:,1]==cl))[0][0]
		t_mid_isot_st[it] = t_mid_isot[itt]
		t_mid_dec_st[it] = t_mid_dec[itt]
		query_crcl = Table(query_cr[idx_cl].data)
		# print(cr, cl, end='\r')
		for r_temp in rador:
			query_r= query_crcl[(query_crcl['RadialOrder']==r_temp)]
			loncm_argsort = np.argsort(loncm)
			lathg_argsort = np.argsort(lathg)
			# cast string to float
			loncm_data = query_r['LonCM'].astype(float)
			lathg_data = query_r['LatHG'].astype(float)
			# look for the indices of the meta-data in the sorted parameter arrays
			loncm_search = np.searchsorted(loncm, loncm_data, sorter=loncm_argsort)
			lathg_search = np.searchsorted(lathg, lathg_data, sorter=lathg_argsort)
			# convert the sorted to unsorted indices
			loncm_indices = loncm_argsort[loncm_search]
			lathg_indices = lathg_argsort[lathg_search]
			ux[it,r_temp,lathg_indices,loncm_indices] = query_r['Ux']
			uy[it,r_temp,lathg_indices,loncm_indices] = query_r['Uy']
	query_cr.close()


# loncm_argsort = np.argsort(loncm)
# lathg_argsort = np.argsort(lathg)
# # cast string to float
# loncm_data = rdvcubes[:,4].astype(float)
# lathg_data = rdvcubes[:,3].astype(float)
# # look for the indices of the meta-data in the sorted parameter arrays
# loncm_search = np.searchsorted(loncm, loncm_data, sorter=loncm_argsort)
# lathg_search = np.searchsorted(lathg, lathg_data, sorter=lathg_argsort)
# # convert the sorted to unsorted indices
# loncm_indices = loncm_argsort[loncm_search]
# lathg_indices = lathg_argsort[lathg_search]
# ux_stony[time_indices,0,lathg_indices,loncm_indices] = rdvcubes[:,5]
# uy_stony[time_indices,0,lathg_indices,loncm_indices] = rdvcubes[:,7]

# store raw flowmaps and create dictionary to store grid information



val_t = np.where(np.isfinite(t_mid_dec_st))[0]
st, et = val_t[0], val_t[-1]+1

fits.writeto(main_folder + '/ux_stony_raw.fits', ux[st:et,::-1], overwrite=True)
fits.writeto(main_folder + '/uy_stony_raw.fits', uy[st:et,::-1], overwrite=True)
print(main_folder + '/uy_stony_raw.fits')

t_set = t_mid_dec_st[st:et]
tt = interp1d(np.arange(len(t_set))[np.isfinite(t_set)], t_set[np.isfinite(t_set)])
t_temp = []
for jt in np.arange(len(t_set)):
	# try:
    t_temp.append(tt(jt))
	# except:
	# 	break
t_temp = np.asarray(t_temp)

# np.savez(main_folder + '/metadata.npz', r=r[::-1], t_mid_isot=t_mid_isot_st, t_mid_dec=t_mid_dec_st,
# 	lat=lathg, lon=lonhg, loncm=loncm, CarrRot=iter_crms[22:,0], CMLon=iter_crms[22:,1])
np.savez(main_folder + '/metadata.npz',
	r=r[::-1],
	t_mid_isot=t_mid_isot_st[st:et],
	t_mid_dec=t_temp,
	lat=lathg,
	lon=lonhg + 2.5,
	loncm=loncm,
	CarrRot=iter_crms[22:,0],
	CMLon=iter_crms[22:,1])
print(main_folder + '/metadata.npz')

rdvgrids = {}
rdvgrids['t'] = iter_crms[st:et]
rdvgrids['t_mid_decyear'] = t_temp
rdvgrids['r'] = r[::-1]
rdvgrids['lats'] = lathg
rdvgrids['lons_stony'] = loncm
rdvgrids['lons_carr'] = lonhg + 2.5

# save grid information
outfile = open('/scratch/seismo/mandowara/HMIRDA05/metadata.pickle', 'wb')
pickle.dump(rdvgrids, outfile)
outfile.close()

# %%
# relate_lon function

import numpy as np

def relate_lon(timesteps, lonhg_all, lonst_all):

    lonhg_argsort = np.argsort(lonhg_all)
    lonst_argsort = np.argsort(lonst_all)

    # create empty index array for converting Carrington to Stonyhurst indices and vice versa
    # we cannot fill them with nan values since this would broadcast the array to float
    lon_indices_timesteps = np.zeros((len(timesteps), len(lonhg_all), 4), dtype=int)

    # loop over all timesteps
    for tstep, (cr, cmlon) in enumerate(timesteps):
        # define the grid indices for the longitudes as they are stored in the longitude arrays
        lonhg_indices = np.arange(len(lonhg_all))
        lonst_indices = np.arange(len(lonst_all))

        # reindexing between Carrington and Stonyhurst and vice versa
        # (a): Carrington to Stonyhurst
        # shift the Carrington longitudes to Stonyhurst
        lonhg_all_shift = lonhg_all - cmlon
        lonhg_all_shift[lonhg_all_shift < -180.0] = lonhg_all_shift[lonhg_all_shift < -180.0] + 360.0
        lonhg_all_shift[lonhg_all_shift >= 180.0] = lonhg_all_shift[lonhg_all_shift >= 180.0] - 360.0
        # look for the indices of the shifted longitudes in the Stonyhurst array
        lonhg_search_stony = np.searchsorted(lonst_all, lonhg_all_shift, sorter=lonst_argsort)
        lonhg_indices_stony = lonst_argsort[lonhg_search_stony]

        # Stonyhurst to Carrington
        # shift the Stonyhurst longitudes to Carrington
        lonst_all_shift = lonst_all + cmlon
        lonst_all_shift[lonst_all_shift <= 0.0] = lonst_all_shift[lonst_all_shift <= 0.0] + 360.0
        lonst_all_shift[lonst_all_shift > 360.0] = lonst_all_shift[lonst_all_shift > 360.0] - 360.0
        # look for the indices of the shifted longitudes in the Carrington array
        lonst_search_carr = np.searchsorted(lonhg_all, lonst_all_shift, sorter=lonhg_argsort)
        lonst_indices_carr = lonhg_argsort[lonst_search_carr]

        # pack all the indices into an array
        # now we can relate Carrington to Stonyhurst indices and vice versa
        lon_indices_timesteps[tstep, :, 0] = lonhg_indices
        lon_indices_timesteps[tstep, :, 1] = lonst_indices
        lon_indices_timesteps[tstep, :, 2] = lonhg_indices_stony
        lon_indices_timesteps[tstep, :, 3] = lonst_indices_carr

    return lon_indices_timesteps

# %%
# remove velocity outliers in the 5 degree ring-diagram data

# -----------------------------------------------

# import basic packages
import itertools
import numpy as np
import pickle
from astropy.io import fits

# -----------------------------------------------

path_data_in = '/scratch/seismo/mandowara/HMIRDA05'
#'/scratch/seismo/zhichao/Proxauf/run1-5deg'
path_data_out = '/scratch/seismo/mandowara/HMIRDA05'

save_data = True

# -----------------------------------------------

# read grid meta-data
infile = open('%s/metadata.pickle' % (path_data_in), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr'], rdvgrids['lons_stony']

dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# -----------------------------------------------

# read velocities
ux_map_stony = fits.open('%s/ux_stony_raw.fits' % (path_data_in))[0].data
uy_map_stony = fits.open('%s/uy_stony_raw.fits' % (path_data_in))[0].data

# -----------------------------------------------

threshold = 300

ux_outcut_stony = np.copy(ux_map_stony)
uy_outcut_stony = np.copy(uy_map_stony)

all_val = np.isfinite(ux_outcut_stony) & np.isfinite(uy_outcut_stony)

ux_outcut_stony[~all_val] = np.nan
uy_outcut_stony[~all_val] = np.nan

m_stony = ((np.abs(ux_outcut_stony) > threshold) | (np.abs(uy_outcut_stony) > threshold))

ux_outcut_stony[m_stony] = np.nan
uy_outcut_stony[m_stony] = np.nan

n_rem = np.sum(m_stony)
n_total1 = np.sum(~np.isnan(ux_outcut_stony))
n_total2 = np.sum(~np.isnan(uy_outcut_stony))
print('removed %d data points (%g %% of all %d/%d data points)' % (n_rem, n_rem/n_total1 * 100, n_total1, n_total2))

# save radius-corrected velocities
hdu = fits.PrimaryHDU(ux_outcut_stony)
hdu.writeto('%s/BBux_os.fits'%path_data_out, overwrite=True)
hdu = fits.PrimaryHDU(uy_outcut_stony)
hdu.writeto('%s/BBuy_os.fits'%path_data_out, overwrite=True)

print('script clean_outliers_5deg.py successfully finished')

# %%
# subtract 1-year systematics from ux and uy

# -----------------------------------------------

# import basic packages
import sys
import itertools
import numpy as np
from astropy.io import fits
import pickle
from scipy.optimize import least_squares

# import custom packages
#sys.path.insert(0, '/home/proxauf/trunk/project/ring_diagrams/pipeline_local_data')


# -----------------------------------------------

# CAUTION: activate the correct parameters for the 5- and 15-deg ring-diagram data, respectively

path_data_in = '/scratch/seismo/mandowara/HMIRDA05'
#'/scratch/seismo/zhichao/Proxauf/run1-5deg'
path_data_out = '/scratch/seismo/mandowara/HMIRDA05'

save_data = True

# -----------------------------------------------

# read grid meta-data
infile = open('%s/metadata.pickle' % (path_data_in), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr'], rdvgrids['lons_stony']
dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# -----------------------------------------------

# read velocities
ux_map_stony = fits.open('%s/BBux_os.fits' % (path_data_in))[0].data
uy_map_stony = fits.open('%s/BBuy_os.fits' % (path_data_in))[0].data

tile_size = 5
nt_cr = int(360 // tile_size)
k_ref = 0

# number of available timesteps for each disk coordinate
nc_coord = np.count_nonzero(~np.isnan(ux_map_stony[:,k_ref,:,:]),axis=(0))
ind_coord = np.where(nc_coord != 0)
ind_coord = np.array(list(zip(ind_coord[0], ind_coord[1])))

# 1-year frequency
cr_sec = 27.2753 * 86400
dt_sec = cr_sec/nt_cr
year_sec = 365 * 86400
nu_1y = dt_sec/year_sec

# -----------------------------------------------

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
    print(k)
    for (i, j) in ind_coord:
        ux_fit_stony[:,k,i,j] = sinusoid(ax_fit_stony[k,i,j,:], ind_t, None)
        uy_fit_stony[:,k,i,j] = sinusoid(ay_fit_stony[k,i,j,:], ind_t, None)

# -----------------------------------------------

# subtract sinusoid fit from ux and uy
ux_sub_stony = ux_map_stony - ux_fit_stony
uy_sub_stony = uy_map_stony - uy_fit_stony

# lon_ind = relate_lon(t,lons_carr,lons_stony)

# # loop over all timesteps
# ux_sub_carr = np.zeros_like(ux_sub_stony) * np.nan
# uy_sub_carr = np.zeros_like(uy_sub_stony) * np.nan
# for it, (cr, cmlon) in enumerate(t):
#     # reindex to Carrington
#     loncm_indices = lon_ind[it,:,1]
#     loncm_indices_carr = lon_ind[it,:,3]
#     ux_sub_carr[it,:,:,loncm_indices_carr] = ux_sub_stony[it,:,:,loncm_indices]
#     uy_sub_carr[it,:,:,loncm_indices_carr] = uy_sub_stony[it,:,:,loncm_indices]

# -----------------------------------------------

# save systematics-subtracted velocities
hdu = fits.PrimaryHDU(ux_sub_stony)
hdu.writeto('%s/BBux_stony_sub.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(uy_sub_stony)
hdu.writeto('%s/BBuy_stony_sub.fits' % (path_data_out),overwrite=True)

# save fit parameters for systematics
hdu = fits.PrimaryHDU(ax_fit_stony)
hdu.writeto('%s/BBax_s.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(ay_fit_stony)
hdu.writeto('%s/BBay_s.fits' % (path_data_out),overwrite=True)

# -----------------------------------------------

print('script subtract_systematics.py successfully finished')

# %%
# interpolate ux and uy in longitude

# -----------------------------------------------

# import basic packages
import sys
import itertools
import numpy as np
from astropy.io import fits
import pickle
from scipy.interpolate import interp1d

# import custom packages
sys.path.insert(0, '/data/seismo/zhichao/codes/pypkg')
from zclpy3.Proxauf.pipeutils_zhichao import relate_lon

# -----------------------------------------------

# CAUTION: activate the correct parameters for the 5- and 15-deg ring-diagram data, respectively

tile_size = 5
path_data_in = '/scratch/seismo/mandowara/HMIRDA05'
#'/scratch/seismo/zhichao/Proxauf/run1-5deg'
path_data_out = '/scratch/seismo/mandowara/HMIRDA05'

save_data = True

# -----------------------------------------------

# read grid meta-data
infile = open('%s/metadata.pickle' % (path_data_in), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr'], rdvgrids['lons_stony']
nt,nr,nlat,nlon = len(t),len(r),len(lats),len(lons_carr)

dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# -----------------------------------------------

# read velocities
ux_sub_stony = fits.open('%s/BBux_stony_sub.fits' % (path_data_out))[0].data
uy_sub_stony = fits.open('%s/BBuy_stony_sub.fits' % (path_data_out))[0].data

# the longitude grid to which the data should be interpolated
if tile_size == 15:
    dlon_intpol = 7.5
elif tile_size == 30:
    dlon_intpol = 15
elif tile_size == 5:
    dlon_intpol = 2.5
nlon_intpol = int(360/dlon_intpol)
lons_intpol_stony = np.linspace(-180,180-dlon_intpol,nlon_intpol)
lons_intpol_carr = np.linspace(dlon_intpol,360,nlon_intpol)

# -----------------------------------------------

ux_intpollon_stony = np.zeros((nt,nr,nlat,nlon_intpol)) * np.nan
uy_intpollon_stony = np.zeros((nt,nr,nlat,nlon_intpol)) * np.nan
k_ref = 3

# interpolate the velocity data in longitude
for it in range(nt):
    print('\r%d/%d' % (it+1,nt), end='', flush=True)
    for k in range(nr):
        for j in range(nlat):
            ux_temp = ux_sub_stony[it,k,j,:]
            uy_temp = uy_sub_stony[it,k,j,:]
            mx_temp = ~np.isnan(ux_temp)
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
                    # for k in range(nr):
                    intpol_x = interp1d(lons_stony_temp, ux_temp[mx_temp], kind=kind_intpol)
                    intpol_y = interp1d(lons_stony_temp, uy_temp[mx_temp], kind=kind_intpol)
                    ux_intpollon_stony[it,k,j,ind_lons_stony_intpol_temp] = intpol_x(lons_stony_intpol_temp)
                    uy_intpollon_stony[it,k,j,ind_lons_stony_intpol_temp] = intpol_y(lons_stony_intpol_temp)
                else:
                    ux_intpollon_stony[it,k,j,ind_lons_stony_intpol_temp] = np.copy(ux_sub_stony[it,k,j,ind_lons_stony_temp])
                    uy_intpollon_stony[it,k,j,ind_lons_stony_intpol_temp] = np.copy(uy_sub_stony[it,k,j,ind_lons_stony_temp])

print()

lon_ind_intpol = relate_lon(t,lons_intpol_carr,lons_intpol_stony)

# loop over all timesteps
ux_intpollon_carr = np.zeros_like(ux_intpollon_stony) * np.nan
uy_intpollon_carr = np.zeros_like(uy_intpollon_stony) * np.nan
for it, (cr, cmlon) in enumerate(t):
    # reindex to Carrington
    loncm_indices_intpol = lon_ind_intpol[it,:,1]
    loncm_indices_intpol_carr = lon_ind_intpol[it,:,3]
    ux_intpollon_carr[it,:,:,loncm_indices_intpol_carr] = ux_intpollon_stony[it,:,:,loncm_indices_intpol]
    uy_intpollon_carr[it,:,:,loncm_indices_intpol_carr] = uy_intpollon_stony[it,:,:,loncm_indices_intpol]

# -----------------------------------------------

# save interpolated velocities
hdu = fits.PrimaryHDU(ux_intpollon_stony)
hdu.writeto('%s/BBux_stony_intp.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(uy_intpollon_stony)
hdu.writeto('%s/BBuy_stony_intp.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(ux_intpollon_carr)
hdu.writeto('%s/BBux_carr_intp.fits' % (path_data_out),overwrite=True)
hdu = fits.PrimaryHDU(uy_intpollon_carr)
hdu.writeto('%s/BBuy_carr_intp.fits' % (path_data_out),overwrite=True)

# -----------------------------------------------

print('script interpolate_data_longitude.py successfully finished')

# %%
from base.inertial_mode.pipeline_v2 import *

metadata = np.load('/scratch/seismo/mandowara/HMIRDA05/metadata.npz')
t, r, lat, lon = metadata['t_mid_dec'], metadata['r'], metadata['lat'], metadata['lon']

ux, uy = ux_intpollon_carr[t<2021.2], uy_intpollon_carr[t<2021.2]
t = t[t<2021.2]

# %%
dt = 27.2753 * 86400 / (360//5)
ux = expand_grid_all_lats(ux, lat)[0]
uy = expand_grid_all_lats(uy, lat)[0]
lat = expand_grid_all_lats(ux, lat)[1]
uy = (uy + uy[:,:,::-1])/2
ux = (ux - ux[:,:,::-1])/2
nt, nr, nlat, nlon = ux.shape

fux, fuy = calculate_fft(ux), calculate_fft(uy)

# %%
freq = -np.fft.fftfreq(nt, dt) * 1e9
freq_sh = np.fft.fftshift(freq)
u_factor = 2e-9 * dt/(nt * nlon* nlon)
freq_lims = [-101, -71]
m = 1
freq_filt_idx = freq_filter(freq, freq_lims)

# %%
lat_lims = [-60, 60]

flist_impt = [fux]
f_impt = concatenate_fourier_transforms(flist_impt)
lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=len(flist_impt))
time_dep, singular_values = find_time_dependence(f_impt, freq_filt_idx, lat_impt, m, -1)

ux_ef, efx_arr = project_time_dependence(fux, freq_filt_idx, time_dep, m)
uy_ef, efy_arr = project_time_dependence(fuy, freq_filt_idx, time_dep, m)

# %%
import matplotlib.pyplot as plt

plt.figure()
plt.plot(lat, ux_ef[-1].real)
plt.plot(lat, ux_ef[-1].imag)
plt.plot(lat, abs(ux_ef[-1]))

plt.figure()
plt.plot(t, abs(time_dep))

# %%
plt.pcolormesh(ux_intpollon_carr[1000,-1], vmin=-200, vmax=200, cmap='RdBu_r')
plt.colorbar()

# %%
from base.inertial_mode.pipeline_v2 import calculate_vort_and_div_shtns, expand_grid_all_lats, read_flowmaps

dataset     = 'hmi_rda_15_new'
ux, uy, vort, div, lat, lon, r, t, dt = read_flowmaps(dataset)

ux = expand_grid_all_lats(ux, lat)[0]
uy, lat, colat = expand_grid_all_lats(uy, lat)

# %%
vort, div = calculate_vort_and_div_shtns(ux, uy, colat, lon, 10, 10)

# %%
vort.shape

# %%
import matplotlib.pyplot as plt
plt.figure()
plt.pcolormesh(vort[0,-1,1:-1])
plt.colorbar()

# %%
# save vort and div to fits

from astropy.io import fits
import numpy as np
path_data_out = '/scratch/seismo/mandowara/HMIRDA05'

# hdu = fits.PrimaryHDU(vort)
# hdu.writeto('%s/Bvort_carr_intp.fits' % (path_data_out),overwrite=True)
# hdu = fits.PrimaryHDU(div)
# hdu.writeto('%s/Bdiv_carr_intp.fits' % (path_data_out),overwrite=True)

np.savez(path_data_out + '/vortdiv_shtns_lm10.npz', vort=vort, div=div)

# %%
lat

# %%
import numpy as np

LAT = np.outer(lat, np.ones_like(lon))
plt.pcolormesh(lon, lat, LAT)
plt.colorbar()

# %%
LON = np.outer (np.ones_like(lat), lon)
plt.pcolormesh(lon, lat, LON)
plt.colorbar()

# %%
def find_disc_center(u, LAT, LON):
    assert u.shape == LAT.shape == LON.shape
    mask = np.isfinite(u)
    cx = np.median(LON[mask])
    cy = np.median(LAT[mask])
    return cx, cy

def great_circle():
    return

def raised_cos(rho_arr, beta, T):
    rho_flat = rho_arr.ravel()
    H = []
    for rho in rho_flat:
        if abs(rho) <= (1-beta)/(2*T):
            H.append(1)
        elif (1-beta)/(2*T) < abs(rho) <= (1+beta)/(2*T):
            H.append(0.5 * (1 + np.cos(np.pi*T/beta * (abs(rho) - (1-beta)/(2*T)))))
        else:
            H.append(0)
    H = np.unravel_index(H, rho_arr.shape)
    return H

raised_cos()

def apod(u, cx, cy, beta):

    return
