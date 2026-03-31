# %%
#!/usr/bin/env python3
import os, sys
from datetime import datetime
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
import numpy as np
sys.path.insert(0, '/home/gosip')
os.system('module load GCC/12.2.0 GSL/2.7 intel/2023.03 NetDRMS/2024.02.1-1')
from gosip_swan.base.show_info import get_key_table, get_path_to_seg

outdir = '/scratch/seismo/mandowara/dwn/data'
if not os.path.join(outdir):
    os.makedirs(outdir)

T = [datetime.now()]
keytypes = [
        ('car_rot', int), ('t_start', bytes), ('t_stop', bytes),
        ('ctype1', bytes), ('ctype2', bytes),
        #('cunit1', bytes), ('cunit2', bytes), # cunit2: Sine Latitude
        ('crpix1', 'f8'), ('crpix2', 'f8'),
        ('crval1', 'f8'), ('crval2', 'f8'),
        ('cdelt1', 'f8'), ('cdelt2', 'f8'),
        ]
keys = get_key_table('hmi.b_synoptic[]', keytypes)
segs = get_path_to_seg('hmi.b_synoptic[]', 'Br')
T.append(datetime.now())
print(T[-1]-T[-2], 'retrieve keys and paths')

assert len(keys) == len(segs)
nseg = len(segs)
nlat, nlng = 1440, 3600
data = np.full((nseg, nlat, nlng), np.nan)
for i,seg in enumerate(segs):
    data[i] = fits.getdata(seg)
T.append(datetime.now())
print(T[-1]-T[-2], 'read segs')

ctype1, = set(keys['ctype1'])
ctype2, = set(keys['ctype2'])
crpix1, = set(keys['crpix1'])
crpix2, = set(keys['crpix2'])
crval1, = set(keys['crval1'] % 360)
crval2, = set(keys['crval2'])
cdelt1, = set(keys['cdelt1'])
cdelt2, = set(keys['cdelt2'])
assert ctype1 == 'CRLN-CEA' and ctype2 == 'CRLT-CEA'
ctype1, ctype2 = 'Longitude', 'SinLat'
cunit1, cunit2 = 'deg', ''
cea = WCS(naxis=2)
cea.wcs.ctype = ctype1, ctype2
cea.wcs.cunit = cunit1, cunit2
cea.wcs.crpix = crpix1, crpix2
cea.wcs.crval = crval1, crval2
cea.wcs.cdelt = cdelt1, cdelt2
#lng, = cea.sub([1]).wcs_pix2world(range(nlng), 0)
#sinlat, = cea.sub([2]).wcs_pix2world(range(nlat), 0)
#lat = np.rad2deg(np.arcsin(sinlat))
h = cea.to_header()
h.remove('latpole', ignore_missing=True)
h.remove('mjdref', ignore_missing=True)
T.append(datetime.now())
print(T[-1]-T[-2], 'prepare header')

outfile = os.path.join(outdir, 'Br.fits')
hdulist = fits.HDUList()
hdulist.append(fits.ImageHDU(data, h))
hdulist.append(fits.BinTableHDU(keys['car_rot', 't_start', 't_stop'], name='keys'))
hdulist.writeto(outfile, overwrite=True)
T.append(datetime.now())
print(T[-1]-T[-2], 'output', outfile)

# logs
"""
"""


# %%
#!/usr/bin/env python3
import os, sys
from datetime import datetime, timedelta
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from astropy.time import Time
import numpy as np
#from scipy.interpolate import CubicSpline
#sys.path.insert(0, '/home/gosip')
#from gosip_swan.base.show_info import get_key_table
from gosip_swan.base.interp1d_gsl2 import interp1d_omp
sys.path.insert(0, '/data/seismo/zhichao/codes/pypkg')
from zclpy3.nanmanip import nansmooth_gaussian
#from zclpy3.proj_drot1 import rebin

# outdir = '/scratch/seismo/zhichao/proj_inertial_longterm/ulrich/hmi.rdvflows_fd05'

#keytypes = [
#        ('car_rot', int),
#        ('t_start', bytes), ('t_stop', bytes),
#        ('t_obs', bytes), ('t_rot', bytes),
#        ('ctype1', bytes), ('ctype2', bytes),
#        #('cunit1', bytes), ('cunit2', bytes), # cunit2: Sine Latitude
#        ('crpix1', 'f8'), ('crpix2', 'f8'),
#        ('crval1', 'f8'), ('crval2', 'f8'),
#        ('cdelt1', 'f8'), ('cdelt2', 'f8'),
#        ]
#keys = get_key_table('hmi.b_synoptic[]', keytypes)
#assert np.all(keys['t_obs'] == keys['t_rot'])

T = [datetime.now()]
infile = '/scratch/seismo/zhichao/proj_inertial_longterm/ulrich/hmi.rdvflows_fd05/Br.fits'
hdus = fits.open(infile)
br = hdus[0].data
cea = WCS(hdus[0].header)
keys = Table.read(hdus[1])
fmt = '%Y.%m.%d_%H:%M:%S_TAI'
#t_start = np.array([datetime.strptime(s, fmt) for s in keys['t_start']])
#t_stop  = np.array([datetime.strptime(s, fmt) for s in keys['t_stop']])
#t_mid   = np.array([datetime.strptime(s, fmt) for s in keys['t_obs']])
dat0 = datetime.strptime(keys['t_start'][0], fmt)
dat1 = datetime.strptime(keys['t_stop'][-1], fmt)

nrot, nsinlat, nlng = br.shape
lng = cea.sub([1]).wcs_pix2world(range(nlng), 0)
sinlat = cea.sub([2]).wcs_pix2world(range(nsinlat), 0)
lat = np.rad2deg(np.arcsin(sinlat))

T.append(datetime.now())
print(T[-1]-T[-2], 'read', infile)

nt0 = nrot*nlng
img0 = np.hstack(br)
assert img0.shape == (nsinlat, nt0)
T.append(datetime.now())
print(T[-1]-T[-2], 'hstack')

nbox = 100
nt1 = nt0/nbox
assert nt1.is_integer()
nt1 = int(nt1)
img1 = np.nanmean(img0.reshape(nsinlat, nt1, nbox), axis=-1)
T.append(datetime.now())
print(T[-1]-T[-2], 'rebin')

#cdelt1 = 27.2753/nlng # day/pix
#fwhm1 = 1/cdelt1 # ~131 pix
fwhm1 = 36
img2 = nansmooth_gaussian(img1, fwhm1, axis=1)
T.append(datetime.now())
print(T[-1]-T[-2], '27.2753d-smoothing')

dt = (dat1 - dat0).total_seconds()/(nt1-1) # [s]
ta = Time([dat0 + timedelta(seconds=i*dt) for i in range(nt1)],
          format='datetime', scale='tai')
#ti = Time([datetime(2018,1,1,12) + timedelta(days=i) for i in range(1096)],
#          format='datetime')
ndays = (datetime(2024,10,16) - datetime(2010,5,20)).days + 1
ti = Time([datetime(2010,5,20,12) + timedelta(days=i) for i in range(ndays)],
          format='datetime', scale='tai')
#img3 = CubicSpline(ta.plot_date, img2, bc_type='natural', axis=1)(ti.plot_date)
img3 = interp1d_omp(ti.plot_date, ta.plot_date, img2, axis=1, kind='linear', nthr=10)
T.append(datetime.now())
print(T[-1]-T[-2], 'interp lng to daily')

img4 = nansmooth_gaussian(img3, fwhm=365, axis=1)
T.append(datetime.now())
print(T[-1]-T[-2], '365d-smoothing')

wcs1 = WCS(naxis=2)
wcs1.wcs.crpix = 1,                 cea.sub([2]).wcs.crpix[0]
wcs1.wcs.crval = ta[0].decimalyear, cea.sub([2]).wcs.crval[0]
wcs1.wcs.cdelt = dt/86400/365.2425,   cea.sub([2]).wcs.cdelt[0]
wcs2 = WCS(naxis=2)
wcs2.wcs.crpix = 1,                 cea.sub([2]).wcs.crpix[0]
wcs2.wcs.crval = ti[0].decimalyear, cea.sub([2]).wcs.crval[0]
wcs2.wcs.cdelt = 1/365.2425,    cea.sub([2]).wcs.cdelt[0]
h1 = wcs1.to_header()
h2 = wcs2.to_header()
h1.remove('latpole', ignore_missing=True)
h1.remove('mjdref', ignore_missing=True)
h2.remove('latpole', ignore_missing=True)
h2.remove('mjdref', ignore_missing=True)
h1['t_first'] = dat0.isoformat()
h2['t_first'] = datetime(2010,5,20,12).isoformat()
h1['t_last'] = dat1.isoformat()
h2['t_last'] = datetime(2024,10,16,12).isoformat()

hdulist = fits.HDUList()
hdulist.append(fits.ImageHDU(img1, h1, name='rebin'))
hdulist.append(fits.ImageHDU(img2, h1, name='carrot-smoothing'))
hdulist.append(fits.ImageHDU(img3, h2, name='daily-sampling'))
hdulist.append(fits.ImageHDU(img4, h2, name='yearly-smoothing'))
outfile = os.path.join(outdir, 'Br_reduced.fits')
hdulist.writeto(outfile, overwrite=True)
T.append(datetime.now())
print(T[-1]-T[-2], 'write', outfile)

"""
(py311) zhichao@swanl2:/data/seismo/zhichao/codes/proj_inertial_in_blos/ulrich/hmi.rdvflows_fd05> python -W ignore reduce-Br_synoptic.py
0:00:00.117820 read /scratch/seismo/zhichao/proj_inertial_longterm/ulrich/hmi.rdvflows_fd05/Br.fits
0:00:02.973743 hstack
0:00:02.355025 rebin
0:00:00.973060 27.2753d-smoothing
0:00:00.224491 interp lng to daily
0:00:08.471288 365d-smoothing
0:00:00.103772 write /scratch/seismo/zhichao/proj_inertial_longterm/ulrich/hmi.rdvflows_fd05/Br_reduced.fits
"""


# %%
#!/usr/bin/env python3
import os, sys
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import matplotlib as mpl
mpl.use('agg')
mpl.rcParams['xtick.top'] = True
mpl.rcParams['ytick.right'] = True
mpl.rcParams['xtick.direction'] = 'out'
mpl.rcParams['ytick.direction'] = 'out'
mpl.rcParams['xtick.minor.visible'] = True
mpl.rcParams['ytick.minor.visible'] = True
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

def imshow1(fig, pos, img, h, title):
    ax = fig.add_subplot(*pos)
    ny, nx = img.shape
    [xl,xh], [yl,yh] = WCS(h).wcs_pix2world([0.5, nx+0.5], [0.5, ny+0.5], 1)
    im = ax.imshow(img, origin='lower', interpolation='nearest', aspect='auto',
              clim=clim, cmap='gray', extent=[xl, xh, yl, yh])
    ax.tick_params(axis='y', which='minor', left=False, right=False)
    yticks = [-90,-60,-45,-30,-15,0,15,30,45,60,90]
    ax.set_yticks(np.sin(np.deg2rad(yticks)))
    ax.set_yticklabels(['$%g\\degree$' % (v) for v in yticks])
    ax.set_ylim(-1,1)
    ax.set_ylabel('Latitude')
    ax.set_title(title)
    l, b, w, h = ax.get_position().bounds
    cax = fig.add_axes([l+1.03*w, b, 0.02*w, h])
    fig.colorbar(im, cax=cax, ticks=MaxNLocator(nbins=2, symmetric=True))
    cax.set_title('$B_r$ [G]', fontsize='medium')

# outdir = '/scratch/seismo/mandowara/dwn/data'
# if not os.path.exists(outdir):
#     os.makedirs(outdir)

clim = (-10,10)

infile = os.path.join(outdir, 'Br_reduced.fits')
hdus = fits.open(infile)

fig = plt.figure(figsize=(6,8))
fig.subplots_adjust(hspace=0.4)

cdelt1_orig = 27.2753/3600
cdelt1_bin = 27.2753/36

imshow1(fig, (3,1,1), hdus['rebin'].data, hdus['rebin'].header,
        f"Rebin $B_r$ (hmi.b_synoptic) from {cdelt1_orig:.4f} to {cdelt1_bin:.4f} day/pix\n($0.1\\degree\\rightarrow10\\degree$/pix in Carrington longitude)")

imshow1(fig, (3,1,2), hdus['daily-sampling'].data, hdus['daily-sampling'].header, '27.2753d-smoothing')

imshow1(fig, (3,1,3), hdus['yearly-smoothing'].data, hdus['yearly-smoothing'].header, '365d-smoothing')

outfile = os.path.join(outdir, 'Br_map.pdf')
fig.savefig(outfile, bbox_inches='tight')
print('output', outfile)
