# %%

import numpy as np
from inertial_mode import *
import matplotlib.pyplot as plt
plt.rcParams['font.size'] = 12
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['xtick.minor.visible'] = True
plt.rcParams['ytick.minor.visible'] = True
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

infile = '/data/seismo/zhichao/codes/proj_drot/dwnld-globalhs/output/hmi.v_sht_2drls-72day-NACOEFF36_2010.04.30-2025.09.14.fits'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - 1))

# %%

# Radial cutoff
r_min = 0.6
r_mask = r_dr >= r_min
r_plot = r_dr[r_mask]

R, THETA = np.meshgrid(r_plot, theta, indexing='ij')

fig = plt.figure(figsize=(8, 4))
ax = fig.add_subplot(121, projection='polar')
mesh = ax.pcolormesh(np.pi/2-THETA, R, om[r_mask], shading='auto', cmap='rainbow', rasterized=True)
plt.colorbar(mesh, ax=ax, pad=0.08, label='Rotation rate [nHz]')

ax.set_xlabel('$r/R_\\odot$', labelpad=20, loc='right')
ax.set_xlim(0,0.5*np.pi)
ax.set_ylim(0.6,1)
ax.set_rorigin(0)
ax.set_thetagrids([30, 60, 90], labels=['30°', '60°', '90°'])
ax.set_rticks([0.6, 0.8, 1], labels=['0.6', '0.8', '1'])

# add a label following the outer edge of the polar plot
theta_mid = 0.25 * np.pi  # middle of 0..pi/2
rmax = ax.get_ylim()[1]
ax.text(theta_mid, rmax + 0.03, 'Latitude', ha='center', va='bottom', fontsize=12, rotation=-40)

ax2 = fig.add_subplot(122)

for lat_interest in [0, 15, 30, 45, 60, 75]:
    lat_idx = np.argmin(np.abs(latMesh - lat_interest))
    ax2.plot(r_dr, om[:,lat_idx], label=f'{latMesh[lat_idx]:.1f}°')
ax2.legend(title='Latitude')
ax2.set_xlabel('$r/R_\\odot$')
ax2.set_ylabel('Rotation rate [nHz]')
plt.tight_layout()

plt.savefig('/scratch/seismo/mandowara/2025_07/DR_hmi.v_sht_2drls.pdf', bbox_inches='tight')

# %%

plt.figure(figsize=(4, 4))
plt.axvline(0.2, color='k', linestyle='--', alpha=0.6)
plt.axvline(0.7, color='k', linestyle='--', alpha=0.6)
plt.axvline(0.95, color='r', linestyle='--', alpha=0.6)
for lat_interest in [0, 15, 30, 45, 60, 75]:
    lat_idx = np.argmin(np.abs(latMesh - lat_interest))
    plt.plot(r_dr, om[:,lat_idx], label=f'{latMesh[lat_idx]:.1f}°')

plt.xlim(0,1)
plt.legend(title='Latitude', framealpha=1)
plt.xlabel('$r/R_\\odot$')
plt.ylabel('Rotation rate [nHz]')
plt.title('Solar Rotation')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/Thesis_DR.png', bbox_inches='tight', dpi=300)

# %%

plt.figure(figsize=(4, 4))
ax = plt.subplot(projection='polar')
mesh = ax.pcolormesh(np.pi/2-THETA, R, om[r_mask], shading='auto', cmap='jet', rasterized=True)
plt.colorbar(mesh, ax=ax, pad=0.08, label='Rotation rate [nHz]')

ax.set_xlabel('$r/R_\\odot$', labelpad=20, loc='right')
ax.set_xlim(0,0.5*np.pi)
ax.set_ylim(0.6,1)
ax.set_rorigin(0)
ax.set_thetagrids([30, 60, 90], labels=['30°', '60°', '90°'])
ax.set_rticks([0.6, 0.8, 1], labels=['0.6', '0.8', '1'])

# add a label following the outer edge of the polar plot
theta_mid = 0.25 * np.pi  # middle of 0..pi/2
rmax = ax.get_ylim()[1]
ax.text(theta_mid, rmax + 0.03, 'Latitude', ha='center', va='bottom', fontsize=12, rotation=-40)

plt.title('Solar Rotation')
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/Thesis_DR_polar.png', bbox_inches='tight', dpi=300)

# %%

plt.figure(figsize=(5, 3))
ax = plt.subplot(projection='polar')
XR = [0.2, 0.7, 1.0]
hatches = ['//', '.', '|']
theta = np.linspace(0, np.pi / 2, 100)
for j in range(len(XR)):
    x_r = XR[j]
    ax.plot(theta, np.full_like(theta, x_r), color='k')
    r_inner = 0 if j == 0 else XR[j - 1]
    ax.fill_between(theta, r_inner, x_r, facecolor='none', hatch=hatches[j], edgecolor='0.3', linewidth=0.0)

ax.plot(theta, np.full_like(theta, 0.95), color='r')
ax.set_thetamin(0)
ax.set_thetamax(90)
ax.set_rlim(0, 1)
ax.set_rticks(XR)
ax.set_xlabel('r/$R_\\odot$', labelpad=10)

zone_labels = ['Core', 'Radiative Zone', 'Convection Zone']

ax.annotate(zone_labels[0], xy=(45, 0.1), xytext=(145, 0), textcoords='offset points',arrowprops=dict(arrowstyle='->', color='0.2', shrinkA=0, shrinkB=2), va='center', ha='left', fontsize=14, clip_on=False, annotation_clip=False)
ax.annotate(zone_labels[1], xy=(45, 0.5), xytext=(115, 0), textcoords='offset points',arrowprops=dict(arrowstyle='->', color='0.2', shrinkA=0, shrinkB=2), va='center', ha='left', fontsize=14, clip_on=False, annotation_clip=False)
ax.annotate(zone_labels[2], xy=(45, 0.8), xytext=(95, 0), textcoords='offset points',arrowprops=dict(arrowstyle='->', color='0.2', shrinkA=0, shrinkB=2), va='center', ha='left', fontsize=14, clip_on=False, annotation_clip=False)

ax.annotate('NSSL', xy=(45, 0.97), xytext=(85, 0), textcoords='offset points',arrowprops=dict(arrowstyle='->', color='0.2', shrinkA=0, shrinkB=2), va='center', ha='left', fontsize=14, clip_on=False, annotation_clip=False)

plt.title('Solar Interior Regions', fontsize=12)
plt.tight_layout()
plt.savefig('/scratch/seismo/mandowara/2025_07/Thesis_SI_regions.png', bbox_inches='tight', dpi=300)

# %%
