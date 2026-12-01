# %% [markdown]
# # Build the HMI 5° flow maps (`hmi_rda_05_new_300`)
#
# Downloads the HMI ring-diagram inversions (`hmi.rdubinserD_fd05`) from JSOC and
# turns them into the gridded flow maps that `read_flowmaps('hmi_rda_05_new_300')`
# loads. Six flow-map build stages, one cell each. Every stage reads the previous stage's files
# from disk, so after a crash you can re-run from the failed cell onward.
#
# | Build stage | Does | Writes (in `MAIN_FOLDER_fd05`) |
# |---|---|---|
# | 1 | download, one Carrington rotation (CR) per file | `raw/grid_queries.fits`, `raw/<CR>.fits` |
# | 2 | assemble into Stonyhurst maps `(t, r, lat, lon)` | `ux/uy_stony_raw.fits`, `metadata.npz`, `metadata.pickle` |
# | 3 | drop points with \|u\| > 300 m/s | `BBux/BBuy_os.fits` |
# | 4 | fit and subtract a 1-year sinusoid per pixel | `BBux/BBuy_stony_sub.fits`, `BBax/BBay_s.fits` |
# | 5 | fill interior time gaps of ≤ 3 steps | `BBux/BBuy_stony_sub_tint.fits` |
# | 6 | interpolate onto a 2.5° longitude grid; reindex to Carrington | `BBux/BBuy_stony_intp.fits`, **`BBux/BBuy_carr_intp.fits`** |
#
# `read_flowmaps` reads only the bold files and `metadata.npz`;
# `scripts/others/synthetic_check_direct_reynolds_stress.py` also reads the Stonyhurst
# `BBux/BBuy_stony_intp.fits` and `loncm` from `metadata.npz`. Paths come from
# `inertial_mode.config` (set `INERTIAL_MODE_DATA` first); see docs/data.md.

# %% [markdown]
# ## Flow-map build stage 1 — download from JSOC
#
# Queries the time, depth and horizontal grids once (→ `raw/grid_queries.fits`),
# then the `Ux`, `Uy` inversions for every tile, one CR per file. Takes hours.
# The first run may fail with a JSOC server timeout: ignore it and re-run.
# Creates `raw/` if missing. Restartable: CRs below the highest one already in
# `raw/` are skipped, and that highest one is fetched again in case it was cut
# off; on a first run everything is fetched.

# %%
import drms
import time, glob, os
import numpy as np
from astropy.io import fits
from astropy.table import Table
from inertial_mode.config import RAW_FOLDER_fd05, ensure_dir

ensure_dir(RAW_FOLDER_fd05)   # creates raw/ (and MAIN_FOLDER_fd05) on a fresh machine
print(f'Writing to {os.path.dirname(RAW_FOLDER_fd05)} (set INERTIAL_MODE_DATA to change)')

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
hdulist.writeto(RAW_FOLDER_fd05+'/grid_queries.fits', overwrite=True)
#### read: ff=fits.open(); Table(ff[1].data).to_pandas()

cr_list = np.unique(query_time['CarrRot'])
cr_done = glob.glob(RAW_FOLDER_fd05+'/*.fits')

# CRs already downloaded, from files named <CR>.fits (grid_queries.fits is skipped)
cr__ = []
for x in cr_done:
    try:
        cr__.append(int(os.path.basename(x).split('.')[0]))
    except ValueError:
        pass

# Skip every CR below the highest one on disk; that highest one is fetched
# again, since an interrupted run may have left it incomplete. On a first run
# nothing is on disk, so nothing is skipped.
cr_done_max = max(cr__, default=-np.inf)

cr_todo = [cr for cr in cr_list if cr >= cr_done_max]
n_skip = len(cr_list) - len(cr_todo)
if n_skip:
    print(f'{n_skip} Carrington rotations already done, skipping up to CR {int(cr_done_max) - 1}')
print(f'Downloading {len(cr_todo)} Carrington rotations')

t_start = time.time()
for i, cr in enumerate(cr_todo, start=1):
    t_cr = time.time()
    cl_arr = query_time[(query_time['CarrRot']==cr)]['CMLon']
    hdulist= fits.HDUList()
    for cl in cl_arr:
        print(cr, cl, end="\r")
        query = drms.Client(server='JSOC').query(f'hmi.rdubinserD_fd05[{cr}][{cl}]', key='LonCM, Ux, Uy, LatHG, RadialOrder')
        query = Table.from_pandas(query)
        hdulist.append(fits.BinTableHDU(query, name=str(cl)))
        time.sleep(1)
    hdulist.writeto(RAW_FOLDER_fd05+f'/{cr}.fits', overwrite=True)
    # time for this CR, and an estimate of what is left from the average so far
    elapsed = time.time() - t_start
    left = elapsed / i * (len(cr_todo) - i)
    print(f'CR {cr} done in {(time.time() - t_cr) / 60:.1f} min '
          f'({i}/{len(cr_todo)}); about {left / 3600:.1f} h left')


# %% [markdown]
# ## Flow-map build stage 2 — assemble raw Stonyhurst flow maps
#
# Places each tile's `Ux`, `Uy` on a regular `(t, r, lat, lon)` grid, with
# longitude measured from the central meridian (Stonyhurst) and NaN where there
# is no tile. One timestep = one central-meridian longitude step, 72 per CR
# (≈ 9.1 h). Also writes the grids: `metadata.npz` (read by `read_flowmaps`)
# and `metadata.pickle` (read by build stages 3–6).

# %%
import pickle
from datetime import datetime

import numpy as np
from astropy.table import Table
from astropy.io import fits
from astropy.time import Time
from scipy.interpolate import interp1d

from inertial_mode.config import RAW_FOLDER_fd05, MAIN_FOLDER_fd05

grid_data  = fits.open(RAW_FOLDER_fd05+'/grid_queries.fits')

### Time grid, ### Depth grid, ### horizontal grid extremes
query_time = Table(grid_data[1].data)
query_depth= Table(grid_data[2].data)
query_hgrid= Table(grid_data[3].data)

### time grid finalization
crms = (query_time['CarrRot'], query_time['CMLon'])
t_mid = query_time['MidTime']
# nt    = len(t_mid)


t_mid_date = [datetime.strptime(x, '%Y.%m.%d_%H:%M:%S.%f_TAI') for x in t_mid]
t_mid_dec = Time(t_mid_date, scale='tai', format='datetime').decimalyear
t_mid_isot = Time(t_mid_date, scale='tai', format='datetime').isot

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
	query_cr = fits.open(RAW_FOLDER_fd05+f'/{cr}.fits')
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

# store raw flowmaps and create dictionary to store grid information

val_t = np.where(np.isfinite(t_mid_dec_st))[0]
st, et = val_t[0], val_t[-1]+1

fits.writeto(MAIN_FOLDER_fd05 + '/ux_stony_raw.fits', ux[st:et,::-1], overwrite=True)
fits.writeto(MAIN_FOLDER_fd05 + '/uy_stony_raw.fits', uy[st:et,::-1], overwrite=True)
print(MAIN_FOLDER_fd05 + '/uy_stony_raw.fits')

t_set = t_mid_dec_st[st:et]
tt = interp1d(np.arange(len(t_set))[np.isfinite(t_set)], t_set[np.isfinite(t_set)])
t_temp = []
for jt in np.arange(len(t_set)):
	# try:
    t_temp.append(tt(jt))
	# except:
	# 	break
t_temp = np.asarray(t_temp)

np.savez(MAIN_FOLDER_fd05 + '/metadata.npz',
	r=r[::-1],
	t_mid_isot=t_mid_isot_st[st:et],
	t_mid_dec=t_temp,
	lat=lathg,
	lon=lonhg + 2.5,
	loncm=loncm,
	CarrRot=iter_crms[22:,0],
	CMLon=iter_crms[22:,1])
print(MAIN_FOLDER_fd05 + '/metadata.npz')

rdvgrids = {}
rdvgrids['t'] = iter_crms[st:et]
rdvgrids['t_mid_decyear'] = t_temp
rdvgrids['r'] = r[::-1]
rdvgrids['lats'] = lathg
rdvgrids['lons_stony'] = loncm
rdvgrids['lons_carr'] = lonhg + 2.5

# save grid information
outfile = open(MAIN_FOLDER_fd05 + '/metadata.pickle', 'wb')
pickle.dump(rdvgrids, outfile)
outfile.close()

# %%

# %% [markdown]
# ## Flow-map build stage 3 — remove velocity outliers
#
# Sets both components to NaN wherever either is NaN or \|u\| exceeds
# `threshold` (300 m/s; the `_300` in the dataset ID).

# %%
# -----------------------------------------------

# import basic packages
import numpy as np
import pickle
from astropy.io import fits
from inertial_mode.config import RAW_FOLDER_fd05, MAIN_FOLDER_fd05

# -----------------------------------------------

save_data = True

# -----------------------------------------------

# read grid meta-data
infile = open('%s/metadata.pickle' % (MAIN_FOLDER_fd05), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr'], rdvgrids['lons_stony']

dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# -----------------------------------------------

# read velocities
ux_map_stony = fits.open('%s/ux_stony_raw.fits' % (MAIN_FOLDER_fd05))[0].data
uy_map_stony = fits.open('%s/uy_stony_raw.fits' % (MAIN_FOLDER_fd05))[0].data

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

# save outlier-cleaned velocities
hdu = fits.PrimaryHDU(ux_outcut_stony)
hdu.writeto('%s/BBux_os.fits'%MAIN_FOLDER_fd05, overwrite=True)
hdu = fits.PrimaryHDU(uy_outcut_stony)
hdu.writeto('%s/BBuy_os.fits'%MAIN_FOLDER_fd05, overwrite=True)

print('script clean_outliers_5deg.py successfully finished')

# %% [markdown]
# ## Flow-map build stage 4 — subtract the 1-year systematic
#
# The Earth's orbit (mainly the yearly B0-angle variation) imprints a yearly
# signal on the measured flows.
# For every depth and disk position, fits `a cos(2πνt) + b sin(2πνt) + c` with
# ν = 1/year by least squares and subtracts it. The fit parameters are kept in
# `BBax_s.fits` / `BBay_s.fits`.

# %%
# -----------------------------------------------

# import basic packages
import numpy as np
from astropy.io import fits
import pickle
from scipy.optimize import least_squares
from inertial_mode.config import RAW_FOLDER_fd05, MAIN_FOLDER_fd05

# -----------------------------------------------

# CAUTION: activate the correct parameters for the 5- and 15-deg ring-diagram data, respectively

save_data = True

# -----------------------------------------------

# read grid meta-data
infile = open('%s/metadata.pickle' % (MAIN_FOLDER_fd05), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr'], rdvgrids['lons_stony']
dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# -----------------------------------------------

# read velocities
ux_map_stony = fits.open('%s/BBux_os.fits' % (MAIN_FOLDER_fd05))[0].data
uy_map_stony = fits.open('%s/BBuy_os.fits' % (MAIN_FOLDER_fd05))[0].data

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

# -----------------------------------------------

# save systematics-subtracted velocities
hdu = fits.PrimaryHDU(ux_sub_stony)
hdu.writeto('%s/BBux_stony_sub.fits' % (MAIN_FOLDER_fd05),overwrite=True)
hdu = fits.PrimaryHDU(uy_sub_stony)
hdu.writeto('%s/BBuy_stony_sub.fits' % (MAIN_FOLDER_fd05),overwrite=True)

# save fit parameters for systematics
hdu = fits.PrimaryHDU(ax_fit_stony)
hdu.writeto('%s/BBax_s.fits' % (MAIN_FOLDER_fd05),overwrite=True)
hdu = fits.PrimaryHDU(ay_fit_stony)
hdu.writeto('%s/BBay_s.fits' % (MAIN_FOLDER_fd05),overwrite=True)

# -----------------------------------------------

print('script subtract_systematics.py successfully finished')


# %% [markdown]
# ## Flow-map build stage 5 — fill short gaps in time
#
# For each pixel, linearly interpolates runs of at most `max_gap` (3) missing
# timesteps (≈ 27 h) that have data on both sides. Longer gaps, and gaps at
# the start or end of the record, stay NaN.

# %%
import numpy as np
from astropy.io import fits
from inertial_mode.config import MAIN_FOLDER_fd05

max_gap = 3   # longest run of missing timesteps to fill (1 step = 1/72 CR ≈ 9.1 h)

def fill_short_gaps(y, max_gap):
    y = y.copy()
    bad = ~np.isfinite(y)
    if bad.all() or not bad.any():
        return y
    edges = np.diff(np.concatenate(([0], bad.astype(int), [0])))
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]   # NaN run = [s, e)
    for s, e in zip(starts, ends):
        if s == 0 or e == len(y) or (e - s) > max_gap:
            continue   # leading/trailing gap or too long: leave NaN
        y[s:e] = np.interp(np.arange(s, e), [s-1, e], [y[s-1], y[e]])
    return y

ux_sub_stony = fits.open('%s/BBux_stony_sub.fits' % (MAIN_FOLDER_fd05))[0].data
uy_sub_stony = fits.open('%s/BBuy_stony_sub.fits' % (MAIN_FOLDER_fd05))[0].data

ux_intpolt_stony = np.copy(ux_sub_stony)
uy_intpolt_stony = np.copy(uy_sub_stony)
nt, nr, nlat, nlon = ux_sub_stony.shape
for k in range(nr):
    for i in range(nlat):
        for j in range(nlon):
            ux_intpolt_stony[:,k,i,j] = fill_short_gaps(ux_sub_stony[:,k,i,j], max_gap)
            uy_intpolt_stony[:,k,i,j] = fill_short_gaps(uy_sub_stony[:,k,i,j], max_gap)

n_before, n_after = np.isnan(ux_sub_stony).sum(), np.isnan(ux_intpolt_stony).sum()
print('filled %d of %d NaN points' % (n_before - n_after, n_before))

fits.PrimaryHDU(ux_intpolt_stony).writeto('%s/BBux_stony_sub_tint.fits' % (MAIN_FOLDER_fd05), overwrite=True)
fits.PrimaryHDU(uy_intpolt_stony).writeto('%s/BBuy_stony_sub_tint.fits' % (MAIN_FOLDER_fd05), overwrite=True)


# %% [markdown]
# ## Flow-map build stage 6 — interpolate in longitude, reindex to Carrington
#
# Interpolates each `(t, r, lat)` row onto a regular 2.5° Stonyhurst longitude
# grid (cubic for ≥ 4 points, fewer points → lower order), then maps every
# timestep onto the Carrington grid with `relate_lon`. The Carrington files
# are what `read_flowmaps` loads.

# %%
# -----------------------------------------------

# import basic packages
import numpy as np
from astropy.io import fits
import pickle
from scipy.interpolate import interp1d
from inertial_mode.config import RAW_FOLDER_fd05, MAIN_FOLDER_fd05
from inertial_mode.post_processing import relate_lon

# # import custom packages
# from zclpy3.Proxauf.pipeutils_zhichao import relate_lon

# -----------------------------------------------

# CAUTION: activate the correct parameters for the 5- and 15-deg ring-diagram data, respectively

tile_size = 5
save_data = True

# -----------------------------------------------

# read grid meta-data
infile = open('%s/metadata.pickle' % (MAIN_FOLDER_fd05), 'rb')
rdvgrids = pickle.load(infile)
infile.close()
t, r, lats, lons_carr, lons_stony = rdvgrids['t'], rdvgrids['r'], rdvgrids['lats'], rdvgrids['lons_carr'], rdvgrids['lons_stony']
nt,nr,nlat,nlon = len(t),len(r),len(lats),len(lons_carr)

dlat = np.abs(lats[1] - lats[0])
dlon = np.abs(lons_stony[1] - lons_stony[0])

# -----------------------------------------------

# read velocities
# ux_sub_stony = fits.open('%s/BBux_stony_sub.fits' % (MAIN_FOLDER_fd05))[0].data
# uy_sub_stony = fits.open('%s/BBuy_stony_sub.fits' % (MAIN_FOLDER_fd05))[0].data
ux_sub_stony = fits.open('%s/BBux_stony_sub_tint.fits' % (MAIN_FOLDER_fd05))[0].data
uy_sub_stony = fits.open('%s/BBuy_stony_sub_tint.fits' % (MAIN_FOLDER_fd05))[0].data


# the longitude grid to which the data should be interpolated
tile_size = 5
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
hdu.writeto('%s/BBux_stony_intp.fits' % (MAIN_FOLDER_fd05),overwrite=True)
hdu = fits.PrimaryHDU(uy_intpollon_stony)
hdu.writeto('%s/BBuy_stony_intp.fits' % (MAIN_FOLDER_fd05),overwrite=True)
hdu = fits.PrimaryHDU(ux_intpollon_carr)
hdu.writeto('%s/BBux_carr_intp.fits' % (MAIN_FOLDER_fd05),overwrite=True)
hdu = fits.PrimaryHDU(uy_intpollon_carr)
hdu.writeto('%s/BBuy_carr_intp.fits' % (MAIN_FOLDER_fd05),overwrite=True)

# -----------------------------------------------

print('script interpolate_data_longitude.py successfully finished')

# %%
