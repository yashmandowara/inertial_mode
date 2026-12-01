# %%
import numpy as np
from inertial_mode.pipeline_v2 import (calculate_vort_and_div_shtns,
                                       get_eigenfunction_2d)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
from scipy.interpolate import griddata
import matplotlib
import cv2
matplotlib.rcParams.update({'font.size': 12})
proj = ccrs.Orthographic(central_longitude=180,central_latitude=15)
image_folder = '/scratch/seismo/mandowara/2026_02/movie_stream/'

def plot_sphere_v_stream(vort, up, ut, lat, lon, lat_filt, save, t_mean, m, _vm=1e-7, proj=proj):
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(6,5), subplot_kw={'projection':proj})
    im = ax.pcolormesh(lon, lat, vort, cmap='seismic', transform=ccrs.PlateCarree(), rasterized=True, vmin=-_vm, vmax=_vm)
    ax.streamplot(lon, lat[lat_filt], up[lat_filt], -ut[lat_filt], transform=ccrs.PlateCarree(), density=1.5, color='k', zorder=2, arrowstyle='->', arrowsize=1.5)
    gl  = ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=1,color='k',linestyle='-',alpha=0.4, zorder=-3)
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))
    # ax.set_title(f't = {np.round(t_mean,2)}')
    ax.set_title(f'$t={np.round(t_mean)}$ days', pad=20)
    plt.colorbar(im, ax=ax, orientation='vertical', label=r'$\zeta_r$ [s$^{-1}$]')
    plt.savefig(image_folder+f'm_{save}.png', dpi=200)
    plt.close()

# %%
data = np.load('/scratch/seismo/mandowara/2025_07/sff_old/ef_pp/k_11.npz')
m = data['m']
nu0 = data['nu0'] * 1e-9
up_sm = data['up_sm']
ut_sm = data['ut_sm']
lat = data['lat']
lon = data['lon']
colat = 90 - lat

T = np.arange(0, 1000, 30)
# T = np.arange(10)

for j in range(len(T)):
    up_ef, ut_ef = up_sm * np.exp(-1j*nu0*T[j] * (24*3600)), ut_sm * np.exp(-1j*nu0*T[j] * (24*3600))

    up_2d = np.nan_to_num(get_eigenfunction_2d(up_ef, m, lon)[-1])
    ut_2d = np.nan_to_num(get_eigenfunction_2d(ut_ef, m, lon)[-1])
    vort, div = calculate_vort_and_div_shtns(up_2d[None,None], ut_2d[None,None], colat, lon, 30, 30)
    vort[0,0,0] = 0.

    lon_finer = np.linspace(0, 360, 400)  # 400 points in longitude
    lat_finer = np.linspace(lat.min(), lat.max(), 200)  # 200 points in latitude
    lon_grid, lat_grid = np.meshgrid(lon, lat)   ### lon_finer
    original_points = np.column_stack((lon_grid.ravel(), lat_grid.ravel()))
    lon_finer_grid, lat_finer_grid = np.meshgrid(lon_finer, lat_finer)
    finer_points = np.column_stack((lon_finer_grid.ravel(), lat_finer_grid.ravel()))
    vortf = griddata(original_points, vort.ravel(), finer_points, method='cubic').reshape(lon_finer_grid.shape)
    upf = griddata(original_points, up_2d.ravel(), finer_points, method='cubic').reshape(lon_finer_grid.shape)
    utf = griddata(original_points, ut_2d.ravel(), finer_points, method='cubic').reshape(lon_finer_grid.shape)
    lat_filt = (abs(lat_finer)<=30)
    # t_ext_mean = Time(data['t_ext_mean'], format='iso').decimalyear

    plot_sphere_v_stream(vortf, upf, utf, lat_finer, lon_finer, lat_filt, j, T[j], m, _vm=8e-8, proj=proj)
    # plot_sphere_v_stream(vort[0,0], up_2d, ut_2d, lat, lon, abs(lat)<=30, j, T[j], m, _vm=1e-7, proj=proj)

# %%
frame = cv2.imread(image_folder+'m_0.png')
height, width, layers = frame.shape

# fourcc = cv2.VideoWriter_fourcc('MP4V')
video = cv2.VideoWriter('/scratch/seismo/mandowara/2026_02/m8_pt_stream.avi', 0, 3, (width,height))
for j in range(len(T)):
    video.write(cv2.imread(image_folder+f'm_{j}.png'))
cv2.destroyAllWindows()
video.release()

## to convert to desireable format: use convert.to.it website.
