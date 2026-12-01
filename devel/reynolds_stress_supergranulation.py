# %%
### Reynolds stress from Supergranulation LCT

import numpy as np
import matplotlib.pyplot as plt

from inertial_mode.pipeline_v2 import read_flowmaps

plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['figure.dpi'] = 200
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# %%
data = -np.load('/scratch/seismo/mandowara/dwn/Langfellner-Maxim/T_xy.npy').real
lat_lm = np.arange(-60, 61, 20)
T_lm = np.linspace(2016, 2022, data.shape[1])

# %%
plt.pcolormesh(T_lm, lat_lm, data, shading='auto', cmap='RdBu_r', vmax=10000, vmin=-10000)
plt.colorbar(label='Supergranulation RS (m$^2$/s$^2$)')
plt.xlabel('Time (year)')
plt.ylabel('Latitude (degree)')
plt.title('Supergranulation RS')

# %%
solar_min = (2018 <= T_lm) & (T_lm <= 2021)

# %%
plt.figure(figsize=(6,4))
plt.plot(lat_lm, np.nanmean(data[:, solar_min], axis=1), 'k-', label='2018-20')
plt.plot(lat_lm, np.nanmean(data[:, ~solar_min], axis=1), 'k--', label='2016-17, 2022')
plt.plot(lat_lm, np.nanmean(data, axis=1), 'k:', label='2016-21')
plt.legend()
plt.grid()
plt.xlim(-90, 90)
plt.xlabel('Latitude (degree)')
plt.ylabel('Supergranulation RS (m$^2$/s$^2$)')
plt.title('Supergranulation RS')
plt.tight_layout()
plt.show()

# %%
r_idx = -1
up, ut, lat, lon, r, t, dtt = read_flowmaps('hmi_rda_05_new_300')
up, ut, r = up[:,r_idx], ut[:,r_idx], r[r_idx]
up, ut, r = up[:,None], ut[:, None], r[None]
rs_t = np.nanmean(up * ut, axis=(1,3))
rs = np.nanmean(rs_t, axis=0)

t_mask = (t>=2012) & (t<=2015)
# upa, uta, ta = up[t_mask], ut[t_mask], t[t_mask]
rsa = np.nanmean(rs_t[t_mask], axis=0)
t_mask = (t>=2018) & (t<=2021)
# upq, utq, tq = up[t_mask], ut[t_mask], t[t_mask]
rsq = np.nanmean(rs_t[t_mask], axis=0)
t_mask = ((t>=2016) & (t<=2018)) | ((t>=2021) & (t<=2022))
# upb, utb, tb = up[t_mask], ut[t_mask], t[t_mask]
rsb = np.nanmean(rs_t[t_mask], axis=0)
t_mask = (t>=2016) & (t<=2022)
rsr = np.nanmean(rs_t[t_mask], axis=0)

# %%
plt.figure(figsize=(6,4))
plt.plot(lat, rsq, 'k-', label='2018-20')
plt.plot(lat, rsb, 'k--', label='2016-17 & 2022')
plt.plot(lat, rsr, 'k:', label='2016-21')
# plt.plot(lat, rsa, 'r-', label='2012-15')
# plt.plot(lat, rs, 'b-', label='overall mean')
plt.xlabel('Latitude (degree)')
plt.xlim(-90, 90)
plt.grid()
plt.ylabel('Reynolds stress (m$^2$/s$^2$)')
plt.title('Reynolds stress from HMI ring-diagram analysis')
plt.legend()
plt.tight_layout()
plt.show()
