import cartopy.crs as ccrs
import matplotlib.ticker as mticker
from scipy.interpolate import griddata
import glob
import numpy as np
import matplotlib.pyplot as plt
from inertial_mode import get_eigenfunction_2d

# m = 5
# #data3 = np.load('/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_3_lt+_-265.0.npz')
# # data3 = np.load('/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_8_lt+_-113.0.npz')
# data3 = np.load('/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_5_lt+_-172.0.npz')

proj_strp = ccrs.Orthographic(central_longitude=180,central_latitude=45)
files = glob.glob('/scratch/seismo/mandowara/2025_05/hmi_rda_05_new_300_*hp-*.npz')


for j,f in enumerate(files):
    data3 = np.load(f)
    m = int(f.split('_')[-3])

    up_ef = data3['up_ef']
    ut_ef = data3['ut_ef']
    uv_ef = data3['uv_ef']
    lat = data3['lat']
    nu0 = data3['nu0']
    # lat60 = abs(lat)>=(abs(data3['crit_lat'])-10)#np.max([abs(data3['crit_lat']), 30])
    lat60 = lat>=(abs(data3['crit_lat'])-10)

    lon_finer = np.linspace(0, 360, 400)  # 400 points in longitude
    lat_finer = np.linspace(lat.min(), lat.max(), 200)  # 200 points in latitude
    lon_grid, lat_grid = np.meshgrid(lon_finer, lat)
    original_points = np.column_stack((lon_grid.ravel(), lat_grid.ravel()))
    lon_finer_grid, lat_finer_grid = np.meshgrid(lon_finer, lat_finer)
    finer_points = np.column_stack((lon_finer_grid.ravel(), lat_finer_grid.ravel()))
    up_ef2d = get_eigenfunction_2d(up_ef,m,lon_finer)[-1]
    ut_ef2d = get_eigenfunction_2d(ut_ef,m,lon_finer)[-1]
    uv_ef2d = get_eigenfunction_2d(uv_ef,m,lon_finer)[-1]
    values = uv_ef2d.ravel()  # Flatten the uv_ef2d array
    interpolated_values = griddata(original_points, values, finer_points, method='cubic')
    interpolated_uv_ef2d = interpolated_values.reshape(lon_finer_grid.shape)

    fig = plt.figure(figsize=(5,5))
    axn = fig.add_subplot(111, projection=proj_strp)
    u_tot = np.sqrt(abs(up_ef2d)**2 + abs(ut_ef2d)**2)
    imn = axn.pcolormesh(lon_finer, lat_finer, interpolated_uv_ef2d, transform=ccrs.PlateCarree(), cmap='bwr')#, vmin=-5e-8, vmax=5e8)#, alpha=0.5)
    # plt.colorbar(imn, label='$\\zeta_r$ [1/s]')
    axn.streamplot(lon_finer, lat[lat60], up_ef2d[lat60], -ut_ef2d[lat60], transform=ccrs.PlateCarree(), density=1.5, color='k', zorder=2, arrowstyle='->', arrowsize=1.5)

    gl  = axn.gridlines(crs=ccrs.PlateCarree(),draw_labels=False,linewidth=0.4,color='k',linestyle='-')
    gl.xlocator = mticker.FixedLocator(np.linspace(-180,180,7))
    gl.ylocator = mticker.FixedLocator(np.linspace( -90, 90,7))

    # plt.title(f'$m={m},\\nu={np.round(nu0,1)}$ nHz', pad=8)
    plt.tight_layout()
    plt.savefig(f'/scratch/seismo/mandowara/2025_06/Yash_m{m}_hl.png', dpi=300)
    plt.close()
