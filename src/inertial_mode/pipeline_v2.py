### read stored files

import pickle, shtns, itertools
from astropy.io import fits
from datetime import datetime
from astropy.time import Time
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import simpson
from scipy.ndimage import convolve1d

from .config import (
    MAIN_FOLDER_fd05,
    MAIN_FOLDER_fd15,
    PROXAUF_RDA_5DEG_FOLDER,
    PROXAUF_RDA_15DEG_FOLDER,
    LEKSHMI_RDA_FOLDER,
    GONG_MAPS_FOLDER,
    LCT_DATA_FOLDER,
    LEKSHMI_GONG_NPZ,
)

# Public API of this module. Keeping this explicit stops `from inertial_mode
# import *` from also re-exporting numpy, shtns, scipy helpers, etc.
__all__ = [
    'read_flowmaps', 'read_stored_vortdiv', 'pad_zero_flowmaps', 'gen_lat_mask',
    'calculate_vort_div_diff', 'expand_grid_all_lats', 'calculate_vort_and_div_shtns',
    'remove_temporal_median', 'check_before_fft', 'apply_symmetry',
    'find_amplitude_correction', 'find_amplitude_correction_old', 'calculate_fft',
    'calculate_fft_custom_window', 'calculate_fft_omega', 'fft_omega',
    'calculate_frequency', 'concatenate_fourier_transforms', 'freq_filter',
    'find_time_dependence', 'find_time_dependence_ztm', 'project_time_dependence',
    'find_time_dependence_multi', 'project_time_dependence_multi', 'find_rotation_factor',
    'apply_rotation_factor', 'get_eigenfunction_2d', 'noise_covariance',
    'compute_lorentz_ln', 'compute_MLE_ln', 'fit_MLE_params',
    'trim_empty_lats', 'fit_legendre', 'smooth_legendre',
    'calculate_spht_shtns', 'noise_mc', 'noise_mc_v2',
    'mc_legendre', 'noise_chunks', 'legendre_coefficients',
    'smooth_legendre_percentile', 'nansmooth_gaussian', 'generate_mc_realization',
    'estimate_errors_mc', 'estimate_vmax_error_propagation',
    'boxcar_fit_grid', 'boxcar_mean', 'compute_lorentz_boxcar_ln', 'compute_MLE_boxcar_ln',
    'fit_MLE_boxcar', 'estimate_errors_mc_boxcar',
]

def read_flowmaps(map_ID, vortdiv=False):
    '''
    Reads and returns import components of the stored data
    skip this process and input your own data.

    Parameters
    ----------
    map_ID : string
        predefined dataset, see docs/data.md. Ring-diagram maps:
        'hmi_rda_05_old', 'hmi_rda_05_old_300', 'hmi_rda_15_old',
        'gong_rda_15_old', 'hmi_rda_05_new_300', 'hmi_rda_15_new',
        'gong_rda_15_new', 'gong_rda_15' (Lekshmi et al. 2026, 2001-2024).
        Local correlation tracking (LCT): 'hmi_lct_mag' (hmi.m_720s),
        'hmi_lct_granule' (hmi.ic_45s granulation). The LCT Carrington
        maps already carry the data-gap amplitude correction, see
        docs/data.md.
    Returns
    -------
    up : 4D numpy.array
        prograde velocity as a function of (time, depth,
        latitude, longitude)
    ut : 4D numpy.array
        southwards velocity as a function of (time, depth,
        latitude, longitude)
    lat : 1D numpy.array
        latitude grid in degrees
    lon : 1D numpy.array
        longitude grid in degrees
    r : 1D numpy.array
        radial position of measurement as fraction of solar radii
    t : 1D numpy.array, float
        time in units of decimal year
    dt : float
        time step size in seconds
    '''
    if   map_ID=='hmi_rda_05_old':
        inp= PROXAUF_RDA_5DEG_FOLDER
        with open(inp+'/rdvgrids_5deg_2096_250_2240_005.pickle','rb') as fp:
            rdv = pickle.load(fp)
        up = fits.getdata(inp+'/ux_intpollon_carr_5deg_2096_250_2240_005.fits')
        ut = fits.getdata(inp+'/uy_intpollon_carr_5deg_2096_250_2240_005.fits')
        # vd = np.load(inp+'/vortdiv_shtns_lm25.npz')
        # vort, div = vd["vort"], vd["div"]
        lon= rdv['lons_intpol_carr']
        lat= rdv['lats']
        t  = rdv['t_mid_decyear']
        r  = rdv['r']
        dt = (27.2753 * 86400) / (360 // 5)
    elif map_ID=='hmi_rda_05_old_300':
        inp= PROXAUF_RDA_5DEG_FOLDER
        with open(inp+'/rdvgrids_5deg_2096_250_2240_005.pickle','rb') as fp:
            rdv = pickle.load(fp)
        up = fits.getdata(inp+'/Bux_intpollon_carr_5deg_2096_250_2240_005.fits')
        ut = fits.getdata(inp+'/Buy_intpollon_carr_5deg_2096_250_2240_005.fits')
        # vd = np.load(inp+'/vortdiv_shtns_lm25.npz')
        # vort, div = vd["vort"], vd["div"]
        lon= rdv['lons_intpol_carr']
        lat= rdv['lats']
        t  = rdv['t_mid_decyear']
        r  = rdv['r']
        dt = (27.2753 * 86400) / (360 // 5)
    elif map_ID=='hmi_rda_15_old':
        inp= PROXAUF_RDA_15DEG_FOLDER
        with open(inp+'/rdvgrids_15deg_2096_240_2234_015.pickle','rb') as fp:
            rdv = pickle.load(fp)
        up = fits.getdata(inp+'/ux_intpollon_carr_15deg_2096_240_2234_015.fits')
        ut = fits.getdata(inp+'/uy_intpollon_carr_15deg_2096_240_2234_015.fits')
        # vd = np.load(inp+'/vortdiv_shtns_lm11.npz')
        # vort, div = vd["vort"], vd["div"]
        lon= rdv['lons_intpol_carr']
        lat= rdv['lats']
        t  = rdv['t_mid_decyear']
        r  = rdv['r']
        dt = (27.2753 * 86400) / (360 // 15)
    elif map_ID=='gong_rda_15_old':
        inp= LEKSHMI_RDA_FOLDER
        lat= fits.open(inp+'/Latitude.fits')[0].data[0]
        lon= fits.open(inp+'/Longitude.fits')[0].data[0]
        t_o= fits.open(inp+'/Time.fits')[0].data
        up = fits.open(inp+'/Vx_allcorrn_Carrington.fits')[0].data[:,None]
        ut = fits.open(inp+'/Vy_allcorrn_Carrington.fits')[0].data[:,None]
        # vd = np.load(inp+'/vortdiv_shtns_lm11.npz')
        # vort, div = vd["vort"], vd["div"]
        dat= fits.open(inp+'/Time.fits')[0].data
        dat[:,[2,0]] = dat[:,[0,2]]
        tt = [datetime(*x) for x in dat.astype(int)]
        t  = Time(tt, format='datetime', scale='tai').decimalyear
        r  = np.asarray([1.])
        dt = 27.2753 * 3600.
    elif map_ID=='hmi_rda_05_new_300':
        inp= MAIN_FOLDER_fd05
        rdv= np.load(inp+'/metadata.npz')
        up = fits.getdata(inp+'/BBux_carr_intp.fits')
        ut = fits.getdata(inp+'/BBuy_carr_intp.fits')
        # vd = np.load(inp+'/vortdiv_shtns_lm20.npz')
        # vort, div = vd["vort"], vd["div"]
        lon= rdv['lon']
        lat= rdv['lat']
        t  = rdv['t_mid_dec']
        r  = rdv['r']
        dt = (27.2753 * 86400) / (360 // 5)
    elif map_ID=='hmi_rda_15_new':
        inp= MAIN_FOLDER_fd15
        rdv= np.load(inp+'/metadata.npz')
        up = fits.getdata(inp+'/ux_carr_intp.fits')
        ut = fits.getdata(inp+'/uy_carr_intp.fits')
        # vd = np.load(inp+'/vortdiv_shtns_lm11.npz')
        # vort, div = vd["vort"], vd["div"]
        lon= rdv['lon_carr']
        lat= rdv['lat']
        t  = rdv['t_mid_dec']
        r  = rdv['r_target']
        dt = (27.2753 * 86400) / (360 // 15)
    elif map_ID=='gong_rda_15_new':
        inp= GONG_MAPS_FOLDER
        rdv= np.load(inp+'/metadata.npz')
        up = fits.getdata(inp+'/ux_carr_rintp.fits') #final
        ut = fits.getdata(inp+'/uy_carr_rintp.fits')
        # vd = np.load(inp+'/vortdiv_shtns_lm11.npz')
        # vort, div = vd["vort"], vd["div"]
        lon= rdv['lon_carr']
        lat= rdv['lat']
        t  = rdv['t_mid_dec']
        r  = rdv['r_target']
        dt = 27.2753 * 3600
    elif map_ID=='gong_rda_15':
        # Lekshmi et al. (2026): near-surface GONG RDA flows, already in the
        # Carrington frame. Stored axes are (time, lon, lat); vy is southward.
        d  = np.load(LEKSHMI_GONG_NPZ)
        up = d['vx'].transpose(0,2,1)[:,None]
        ut = -d['vy'].transpose(0,2,1)[:,None]   # stored southward -> returned southward
        lat= np.arange(67.5, -67.5-1, -7.5)      # same grid as gong_rda_15_old
        lon= np.arange(1, 49) * 7.5
        t  = d['time']
        r  = np.asarray([1.])
        dt = 27.2753 * 3600.
    elif map_ID in ('hmi_lct_mag', 'hmi_lct_granule'):
        # LCT maps (N. Joshi), Carrington frame, latitude -90..90 (south to north).
        # Gap correction (nlon/nlon_p, sqrt(nt/nt_p)) is already applied, as in
        # calculate_fft(ac='new'); longitude index k is taken as 2.5*k degrees.
        tag = LCT_TAGS[map_ID]
        inp= LCT_DATA_FOLDER
        up = np.load(inp+f'/uphi_r_2010_2024_{tag}.npy')[:,None]
        ut = -np.load(inp+f'/uthe_r_2010_2024_{tag}.npy')[:,None]  # stored southward -> returned southward
        lat= np.linspace(-90, 90, up.shape[2])
        lon= np.arange(up.shape[3]) * 360. / up.shape[3]
        pole = np.abs(lat)==90                    # pole rows are exactly zero on disk
        up[:,:,pole] = np.nan
        ut[:,:,pole] = np.nan
        t_rec = np.load(inp+'/t_rec.npy')
        iso= [s.decode()[:-4].replace('.','-',2).replace('_','T') for s in t_rec]
        t  = Time(iso, format='isot', scale='tai').decimalyear
        r  = np.asarray([1.])
        dt = 6 * 3600.
    # if vortdiv:
    #     return up, -ut, vort, div, lat, lon, r, t, dt
    # else:
    return up, -ut, lat, lon, r, t, dt

LCT_TAGS = {'hmi_lct_mag': 'hmi_m_720s_dt_1h', 'hmi_lct_granule': 'hmi_ic_45s_granule'}

def read_stored_vortdiv(map_ID, t_sel=None):
    """
    Stored radial vorticity and horizontal divergence of the LCT maps.

    The LCT Carrington maps carry a gap correction, so vorticity and divergence
    computed from them differ from the stored ones, which are advised.

    Parameters
    ----------
    map_ID : str
        'hmi_lct_mag' or 'hmi_lct_granule'
    t_sel : index or boolean mask, optional
        time steps to read (as on the t of read_flowmaps); default all

    Returns
    -------
    vort, div : 4D numpy.array
        (nt, 1, nlat, nlon), 1/s, on the lat, lon grid of read_flowmaps(map_ID);
        NaN at the poles
    lmmax : int
        l, m limit of the SHT the stored maps were made with (35)
    """
    if map_ID not in LCT_TAGS:
        raise ValueError(f'no stored vorticity and divergence for {map_ID!r}; '
                         f'available for {sorted(LCT_TAGS)}')
    sel = slice(None) if t_sel is None else t_sel
    out = []
    for name in ('rvort', 'hdiv'):
        x = np.load(f'{LCT_DATA_FOLDER}/{name}_r_2010_2024_{LCT_TAGS[map_ID]}.npy', mmap_mode='r')
        x = np.array(x[sel].real)[:, None]
        x[~np.isfinite(x)] = np.nan
        out.append(x)
    return out[0], out[1], 35

def pad_zero_flowmaps(u, pad_start, pad_end):
    """
    Pads the time series with zeros and corresponding modifications to time array.
    This reduces the convolution in time-dependence due to frequency filter.

    Parameters
    ----------
    u : 1D, 3D or 4D numpy.array
    pad_start : int
        size of the padding at the start of the time series
    pad_end : int
        size of the padding at the end of the time series
    Returns
    -------
    padded_u : 1D, 3D or 4D numpy.array
    """
    if len(u.shape)==1:
        padded_u = np.pad(u,((pad_start,pad_end)),'constant',constant_values=np.nan)
    elif len(u.shape)==3:
        padded_u = np.pad(u,((pad_start,pad_end),(0,0),(0,0)),'constant',constant_values=np.nan)
    elif len(u.shape)==4:
        padded_u = np.pad(u,((pad_start,pad_end),(0,0),(0,0),(0,0)),'constant',constant_values=np.nan)
    return padded_u

def gen_lat_mask(lat, mode, lat_lims=None, skip=1, init=0, number_concatenated=1):
    """
    Generates latitude mask, help with more customized choice
    of latitudes for SVD to focus on.

    Parameters
    ----------
    lat : 1D numpy.array
        latitude grid in degrees
    mode : {'range','alt'}
        define the type of latitude mask generated
    lat_lims : 1d array_like
        used in mode='range'
        a list of even length, where the even element is
        start of the lat mask upto the next odd element
    skip : int
        used in mode='alt'
        defines skips in latitude mask array
    init : int
        used in mode='alt'
        defines start in latitude mask array
    number_concatenated : int
        number of fourier spectra combined in
        concatenate_fourier_transforms() routine
    Returns
    -------
    lat_impt : boolean 1D numpy.array
        mask to make SVD focus on the desired set of latitudes
    """
    lat_impt = np.zeros(len(lat), dtype=bool)
    if mode=='range':
        assert(len(lat_lims)%2==0), 'Check provided lat_lims'
        for j in range(len(lat_lims)//2):
            lat_impt = lat_impt | ((lat >= lat_lims[2*j]) & (lat <= lat_lims[2*j+1]))
    elif mode=='alt':
        lat_impt[init::skip] = True
    lat_impt = np.hstack([lat_impt]*number_concatenated)
    return lat_impt

def calculate_vort_div_diff(up, ut, lat, lon, r, Rsun=6.9634e8):
    """
    Calculate vorticity and divergence using numerical difference method.

    Parameters
    ----------
    up : 4D numpy.array
        east-west velocity as a function of (time, depth,
        latitude, longitude)
    ut : 4D numpy.array
        north-south velocity as a function of (time, depth,
        latitude, longitude)
    lat : 1D numpy.array
        latitude grid in degrees
    lon : 1D numpy.array
        longitude grid in degrees
    r : 1D numpy.array
        radial position of measurement as fraction of solar radii
    Returns
    -------
    data_vort : 4D numpy.array
        vorticity in units of 1/second
    data_div : 4D numpy.array
        divergence in units of 1/second
    """
    data_uphi, data_utheta = up, ut
    dtheta_rad   = np.deg2rad(-abs(lat[1] - lat[0]))
    dphi_rad     = np.deg2rad( abs(lon[1] - lon[0]))
    theta_rad    = np.deg2rad(90.0 - lat)
    sintheta_rad = np.sin(theta_rad)
    costheta_rad = np.cos(theta_rad)

    dvphi_dtheta,   dvphi_dphi   = np.gradient(data_uphi,   dtheta_rad, dphi_rad, axis=(2,3))
    dvtheta_dtheta, dvtheta_dphi = np.gradient(data_utheta, dtheta_rad, dphi_rad, axis=(2,3))
    dpphi_dtheta,   dpphi_dphi   = np.gradient(sintheta_rad[None,None,:,None] * data_uphi,   dtheta_rad, dphi_rad, axis=(2,3))
    dptheta_dtheta, dptheta_dphi = np.gradient(sintheta_rad[None,None,:,None] * data_utheta, dtheta_rad, dphi_rad, axis=(2,3))
    # horizontal divergence and radial vorticity
    data_vort = (1/(Rsun * r[None,:,None,None] * sintheta_rad[None,None,:,None]) * (dpphi_dtheta - dvtheta_dphi))
    data_div  = (1/(Rsun * r[None,:,None,None] * sintheta_rad[None,None,:,None]) * (dvphi_dphi + dptheta_dtheta))
    return data_vort, data_div

def expand_grid_all_lats(u, lat):
    """
    Parameters
    ----------
    u : 3D or 4D numpy.array
    lat : 1D numpy.array
        latitude grid in degrees
    Returns
    -------
    full_u : 3D or 4D numpy.array
    lat : 1D numpy.array
        latitude grid from 90 to -90 degrees
    colat : 1D numpy.array
        colatitude grid from 0 to 180 degrees
    """
    colat = 90-lat
    colat_sort = np.argsort(colat)
    u = u[...,colat_sort,:]
    lat = lat[colat_sort]
    dlat = abs(np.median(np.diff(colat)))
    missing_north = int((min(colat)-0  )/dlat)
    missing_south = int((180-max(colat))/dlat)
    colat = np.arange(0,180+dlat,dlat)
    lat = 90-colat
    if len(u.shape)==3:
        full_u = np.pad(u, ((0,0),(missing_north,missing_south),(0,0)),mode='constant',constant_values=np.nan)
    if len(u.shape)==4:
        full_u = np.pad(u, ((0,0),(0,0),(missing_north,missing_south),(0,0)),mode='constant',constant_values=np.nan)
    return full_u, lat, colat

def calculate_vort_and_div_shtns(up, ut, colat, lon, lmax, mmax, Rsun=6.9634e8):
    """
    Calculate radial vorticity and horizontal divergence using
    spherical harmonic tranforms.

    Parameters
    ----------
    up : 4D numpy.array
        east-west velocity as a function of (time, depth,
        latitude, longitude)
    ut : 4D numpy.array
        north-south velocity as a function of (time, depth,
        latitude, longitude)
    colat : 1D numpy.array
        colatitude grid in degrees
    lon : 1D numpy.array
        longitude grid in degrees
    lmax : int
        maximum spherical harmonic degree for the transform
    mmax : int
        maximum spherical harmonic order for the transform
    Rsun : float
        solar radius in meters
    Returns
    -------
    data_vort : 4D numpy.array
        radial vorticity in units of 1/second
    data_div : 4D numpy.array
        horizontal divergence in units of 1/second
    """
    # valid_points = np.isfinite(up)
    assert (np.isfinite(up)==np.isfinite(ut)).all()
    uphi_carr, uthe_carr = np.nan_to_num(up), np.nan_to_num(ut)
    mask_ = np.isfinite(up)
    #lat_grid = np.linspace(180, 0, nlat)
    nt, nr, nlat, nlon = uphi_carr.shape
    sin_lat = np.sin(np.deg2rad(colat))
    sin2d = np.outer(sin_lat, np.ones(nlon))
    data_vort = np.zeros_like(uphi_carr) * np.nan
    data_div = np.zeros_like(uphi_carr) * np.nan
    for t, r in itertools.product(range(nt), range(nr)):
        sh = shtns.sht(lmax, mmax)
        # flag is set to 2 to indicate that the grid is equally spaced in theta
        nlat, nphi = sh.set_grid(nlat, nlon, flags = 5)
        # calculate the spectral coefficients
        # analys gives the spectral coefficients of the input field
        zlm_phi_sin = sh.analys(np.clip(uphi_carr[t,r], a_min=-5000, a_max=5000)*sin2d)
        zlm_the_sin = sh.analys(np.clip(uthe_carr[t,r], a_min=-5000, a_max=5000)*sin2d)
        zlm_the = sh.analys(np.clip(uthe_carr[t,r], a_max=5000, a_min=-5000))
        zlm_phi = sh.analys(np.clip(uphi_carr[t,r], a_max=5000, a_min=-5000))
        # calculate the gradient of the field
        # synth gives the gradient of the field given the spectral coefficients
        # for zlm_x_sin, the dy_dp_x output already has the 1/sin(theta) factor included after differentiation
        dy_dt_the, dy_dp_the = sh.synth_grad(zlm_the)
        dy_dt_phi, dy_dp_phi = sh.synth_grad(zlm_phi)
        dy_dt_phi_sin, dy_dp_phi_sin = sh.synth_grad(zlm_phi_sin)
        dy_dt_the_sin, dy_dp_the_sin = sh.synth_grad(zlm_the_sin)
        r_vort = (dy_dt_phi_sin/sin2d - dy_dp_the)/Rsun
        h_divg = (dy_dt_the_sin/sin2d + dy_dp_phi)/Rsun
        data_vort[t,r] = r_vort
        data_div[t,r] = h_divg
    data_vort[mask_==0] = np.nan
    data_div[mask_==0] = np.nan
    return data_vort, data_div

def remove_temporal_median(flowmap):
    '''
    Removes median along the first axis.

    Parameters
    ----------
    flowmap : nD numpy.array, n>1
        flowmap from which the median is to be removed
        the median along the first axis is removed
    Returns
    -------
    median_removed : nD numpy.array, same as input flowmap
        median removed along the first axis
    '''
    median_removed = flowmap - np.nanmedian(flowmap, axis=0)[None]
    return median_removed

def check_before_fft(u, lat, lon):
    '''
    Check whether the input meets certain conditions are met before fft.

    Parameters
    ----------
    u : 3D or 4D numpy.array
        Input array to be Fourier transformed. Can be velocity(m/s) or vorticity(1/s) or divergence(1/s).
        Dimension in order (time, (optional: depth,) latitude, longitude)
    lat : 1D numpy.array
        Latitude grid in degrees
    lon : 1D nmumpy.array
        Longitude grid in degrees
    '''
    assert len(u.shape) in [3,4], 'Input velocity should be 3 or 4 dimensional'
    assert len(lon)==360.//np.median(np.diff(lon)), r'Longitude grid should cover 360$^\circ$, with EITHER 0 or 360'
    assert abs(min(lat))==abs(max(lat)), 'The latitude extent of the data is different in both hemispheres'
    return

def apply_symmetry(u, symmetry):
    '''
    Symmetrization of data in latitude.

    Parameters
    ----------
    u : 4D or 3D numpy.array
        Input array to be symmetrized
    symmetry : string {'+', '-'}
        defines the type of symmetrization.
        '+' means symmetric component across the equator
        '-' means anti-symmetric component across the equator
    Returns
    -------
    u_out : 4D or 3D numpy.array
        symmetrized array
    '''
    if symmetry=='+':
        u_out = (u + u[...,::-1,:])/2.
    elif symmetry=='-':
        u_out = (u - u[...,::-1,:])/2.
    return u_out

def find_amplitude_correction(u):
    '''
    Find the amplitude correction factors for the Fourier transform.

    Parameters
    ----------
    u : 3D or 4D numpy.array
        Input array to be Fourier transformed. Can be velocity(m/s) or vorticity(1/s) or divergence(1/s).
        Dimension in order (time, (optional: depth,) latitude, longitude)
    Returns
    -------
    nlon_by_nlonp : 3D or 4D numpy.array
        Amplitude correction factor for longitude
    nt_by_ntp : 3D or 4D numpy.array
        Amplitude correction factor for time
    '''
    nt, nr, nlat, nlon = u.shape
    win   = np.isfinite(u)
    nlon_p= np.sum(win, axis=-1)[:,:,:,None]
    nt_p  = np.sum(nlon_p>0, axis=0)[None,:,:,:]
    nlon_by_nlonp = np.nan_to_num(nlon/nlon_p, posinf=0, neginf=0)
    nt_by_ntp = np.nan_to_num(nt/nt_p, posinf=0, neginf=0)
    return nlon_by_nlonp, nt_by_ntp

def find_amplitude_correction_old(u):
    '''
    Find the amplitude correction factors for the Fourier transform.

    Parameters
    ----------
    u : 4D numpy.array
        Input array to be Fourier transformed. Can be velocity(m/s) or vorticity(1/s) or divergence(1/s).
        Dimension in order (time, (optional: depth,) latitude, longitude)
    Returns
    -------
    ac : 4D numpy.array
        Amplitude correction factor for longitude and time
    '''
    nt, nr, nlat, nlon = u.shape
    ac = nt * nlon / np.count_nonzero(~np.isnan(u), axis=(0,1,3))
    return ac[None,None,:,None]  # shape (1, 1, nlat, 1) for broadcasting in fft calculation

def calculate_fft(u, ac='old'):
    """
    Calculate the Fourier transform of input quantities.

    Parameters
    ----------
    u : 3D or 4D numpy.array
        Input array to be Fourier transformed. Can be velocity(m/s) or vorticity(1/s) or divergence(1/s).
        Dimension in order (time, (optional: depth,) latitude, longitude)
    ac : string {'new', 'old', 'old2', 'none'}
        defines the amplitude correction method to be used
    Returns
    -------
    fu : 3D or 4D numpy.array
        The Fourier transform of input (u)
    """
    if ac=='new':
        nlon_by_nlonp, nt_by_ntp = find_amplitude_correction(u)
        fu_m = np.fft.fft(np.nan_to_num(u), axis=-1) * nlon_by_nlonp
        fu   = np.fft.fft(fu_m, axis=0) * np.sqrt(nt_by_ntp)
    elif ac=='old':
        ac = find_amplitude_correction_old(u)
        fu = np.fft.fft2(np.nan_to_num(u), axes=(0,-1)) * ac
    elif ac=='old2':
        nlon_by_nlonp, nt_by_ntp = find_amplitude_correction(u)
        fu_m = np.fft.fft(np.nan_to_num(u), axis=-1) * nlon_by_nlonp
        fu   = np.fft.fft(fu_m, axis=0) * nt_by_ntp
    elif ac=='none':
        fu = np.fft.fft2(np.nan_to_num(u), axes=(0,-1))
    return fu

def calculate_fft_custom_window(u, sym, ac='old'):
    """
    Calculate the Fourier transform of input quantities with a custom window.

    Parameters
    ----------
    u : 3D or 4D numpy.array
        Input array to be Fourier transformed. Can be velocity(m/s) or vorticity(1/s) or divergence(1/s).
        Dimension in order (time, (optional: depth,) latitude, longitude)
    sym : string {'+', '-'}
        Custom window used to compute the amplitude correction
    ac : string {'new', 'old', 'old2', 'none'}
        defines the amplitude correction method to be used
    Returns
    -------
    fu : 3D or 4D numpy.array
        The Fourier transform of input (u) after applying the custom window
    """
    if sym=='+':
        # us = (np.nan_to_num(u)+np.nan_to_num(u[:,:,::-1]))/2.
        us = np.nanmean([u, u[:,:,::-1]], axis=0)
    elif sym=='-':
        # us = (np.nan_to_num(u)-np.nan_to_num(u[:,:,::-1]))/2.
        us = np.nanmean([u, -u[:,:,::-1]], axis=0)
    else:
        us = u#np.nan_to_num(u)
    if ac=='new':
        nlon_by_nlonp, nt_by_ntp = find_amplitude_correction(u)
        fu_m = np.fft.fft(np.nan_to_num(u), axis=-1) * nlon_by_nlonp
        fu   = np.fft.fft(fu_m, axis=0) * np.sqrt(nt_by_ntp)
        if sym=='+':
            fu = (fu + fu[:,:,::-1])/2.
        elif sym=='-':
            fu = (fu - fu[:,:,::-1])/2.
    elif ac=='old':
        ac = find_amplitude_correction_old(us)
        # ac = find_amplitude_correction_old(u)
        # if (sym=='+') or (sym=='-'):
        #     ac = 2/(1/ac+1/ac[:,:,::-1]) ##(ac+ac[:,:,::-1])/2.
        fu = np.fft.fft2(np.nan_to_num(us), axes=(0,-1)) * ac
    elif ac=='old2':
        nlon_by_nlonp, nt_by_ntp = find_amplitude_correction(u)
        fu_m = np.fft.fft(np.nan_to_num(u), axis=-1) * nlon_by_nlonp
        fu   = np.fft.fft(fu_m, axis=0) * nt_by_ntp
        if sym=='+':
            fu = (fu + fu[:,:,::-1])/2.
        elif sym=='-':
            fu = (fu - fu[:,:,::-1])/2.
    elif ac=='none':
        fu = np.fft.fft2(np.nan_to_num(us), axes=(0,-1))
    return fu

def calculate_fft_omega(u, omega, t):
    """
    Calculate the Fourier transform of input quantities.

    Parameters
    ----------
    u : 3D or 4D numpy.array
        Input array to be Fourier transformed. Can be velocity(m/s) or vorticity(1/s) or divergence(1/s).
        Dimension in order (time, depth, latitude, longitude). In Carrington frame.
    omega : float
    t : 1D numpy.array
        time in sec
    Returns
    -------
    fu : 3D or 4D numpy.array
        The Fourier transform of input (u)
    """
    nlon_by_nlonp, nt_by_ntp = find_amplitude_correction(u)
    M = np.fft.fftfreq(u.shape[-1], 1/u.shape[-1])
    frame_shift = np.exp(1j*M[None,:]*(2*np.pi*(omega)*1e-9*(t*365.25*24*3600))[:,None])[:,None,None,:]
    fu_m = np.fft.fft(np.nan_to_num(u), axis=-1) * nlon_by_nlonp * frame_shift
    fu   = np.fft.fft(fu_m, axis=0) * np.sqrt(nt_by_ntp) * np.exp(-1j*M[None,None,None,:]*((omega)*t))
    return fu

def fft_omega(u, sym):
    """
    Calculate the Fourier transform of input quantities with a custom window.

    Parameters
    ----------
    u : ndarray
        Input data array, typically a 4D array (time, depth, latitude, longitude)
    sym : str
        Symmetry type for the Fourier transform. Options are:
        - '+' for symmetric across equator
        - '-' for antisymmetric across equator
        - 'none' for no symmetry
    Returns
    -------
    fu : ndarray
        Fourier transformed data array, with the same shape as the input array."""
    if sym=='+':
        us = (np.nan_to_num(u)+np.nan_to_num(u[:,:,::-1]))/2.
    elif sym=='-':
        us = (np.nan_to_num(u)-np.nan_to_num(u[:,:,::-1]))/2.
    else:
        us = np.nan_to_num(u)
    nt = us.shape[0]
    ac = nt / np.isfinite(u).sum(axis=(0))
    ac = np.where(np.isinf(ac), np.nan, ac)
    ac = np.sqrt(ac)
    fu = np.fft.fft(us, axis=0) * ac
    return fu

def calculate_frequency(nt, dt):
    '''
    Generate frequency grid in nanohertz.

    Paramters
    ---------
    nt : int
        number of grid points in time
    dt : float
        length of time step in seconds
    Returns
    -------
    freq_grid : 1D numpy.array
        frequency grid in nano-hertz
    '''
    freq_grid = -np.fft.fftfreq(nt, dt) * 1e9
    return freq_grid

def concatenate_fourier_transforms(flist_impt):
    """
    Concatenate more than one Fourier transforms together for
    use in find_time_dependence() routine

    Parameters
    ----------
    flist_impt : list of 3D or 4D numpy.arrays
        list of important fourier spectrums to be concatenated for SVD
    Returns
    -------
    f_out : 3D or 4D numpy.array
        fourier spectra concatenated along latitude axis
    """
    len_flist_impt = len(flist_impt)
    f_out = flist_impt[0]
    for j in range(1, len_flist_impt):
        f_out = np.concatenate((f_out, flist_impt[j]), axis=-2)
    return f_out

def freq_filter(freq, freq_lims):
    """
    Generating the frequency filtering boolean mask.

    Parameters
    ----------
    freq : 1D numpy.array
        frequency grid
    freq_lims : array_like of size 2
        defines the lower and upper bound of frequency filter
    Returns
    -------
    freq_filt_idx : 1D numpy.array
        boolean array for frequency filter
    """
    freq_filt_idx = (freq>=freq_lims[0]) & (freq<=freq_lims[1])
    return freq_filt_idx

def find_time_dependence(f_impt, freq_filt_idx, lat_impt, m, r_idx=-1, bool_spatial_dep=False):
    """
    Perform SVD on the input quantity and return the
    time dependence, the singular value and spatial
    dependence (optional).

    Parameters
    ----------
    f_impt : 3D or 4D numpy.array
        the Fourier spectrum to be used for SVD
    freq_filt_idx :
    lat_impt : 1D boolean numpy.array
        dimensions must satisfy len(lat_impt)==f_impt.shape[-2]
        a filter to only the specified latitudes for the SVD
    m : int
        azimuthal order of the mode to be extracted
    r_idx : int
        index of the depth to focus for the SVD
        redundant if len(f_impt.shape)==3
    bool_spatial_dep : bool
        if the spatial dependence is needed; default=False
    Results
    -------
    time_dep : 1D numpy.array
        complex time dependence to be projected
    singular_values : 1D numpy.array
        singular values from SVD
    spatial_dep : 1D numpy.array
        optional spatial dependence for the provided latitudes
    """
    if len(f_impt.shape)==4:
        f_filt = np.zeros_like(f_impt[:,r_idx,:,m]) * 1j
        f_filt[freq_filt_idx] = f_impt[freq_filt_idx,r_idx,:,m]
    elif len(f_impt.shape)==3:
        f_filt = np.zeros_like(f_impt[:,:,m]) * 1j
        f_filt[freq_filt_idx] = f_impt[freq_filt_idx,:,m]
    u_filt = np.fft.ifft(f_filt, axis=0)
    u,s,v = np.linalg.svd(u_filt[:,lat_impt], full_matrices=False)
    time_dep = u[:, 0]
    singular_values = s
    if not bool_spatial_dep:
        return time_dep, singular_values
    else:
        spatial_dep = v[0] * s[0] * 2 / f_impt.shape[-1] / np.sqrt(f_impt.shape[0])
        return time_dep, singular_values, spatial_dep

def find_time_dependence_ztm(f_impt, freq_filt_idx, lat_impt, m, r_idx=-1, bool_spatial_dep=False):
    if len(f_impt.shape)==4:
        f_filt = np.zeros_like(f_impt[:,r_idx,:,m]) * 1j
        f_filt[freq_filt_idx] = f_impt[freq_filt_idx,r_idx,:,m]
    elif len(f_impt.shape)==3:
        f_filt = np.zeros_like(f_impt[:,:,m]) * 1j
        f_filt[freq_filt_idx] = f_impt[freq_filt_idx,:,m]
    u_filt = np.fft.ifft(f_filt, axis=0)
    u_filt_ztm = u_filt - np.mean(u_filt, axis=0)[None]
    u,s,v = np.linalg.svd(u_filt_ztm[:,lat_impt], full_matrices=False)
    time_dep = u[:, 0]
    singular_values = s
    if not bool_spatial_dep:
        return time_dep, singular_values
    else:
        spatial_dep = v[0] * s[0] * 2 / f_impt.shape[-1] / np.sqrt(f_impt.shape[0])
        return time_dep, singular_values, spatial_dep


def project_time_dependence(f, freq_filt_idx, time_dep, m):
    '''
    Project the time dependence obtained from
    find_time_dependence routine to any given quantity.

    Parameters
    ----------
    f : 3D or 4D numpy.array
        quantity on which time dependence is projected
    freq_filt_idx : 1D numpy.array
        boolean array for frequency filter
    time_dep : 1D numpy.array
        complex time dependence to be projected
    m : int
        azimuthal order of the mode
    Returns
    -------
    eigenfunction_1d : 1D or 2D numpy.array
        complex eigenfunction as function of latitude (and depth, if provided)
    eigenfunction_all : 2D or 3D numpy.array
        set of complex eigenfunctions for all time steps
    '''
    nlon = f.shape[-1]
    m_factor = 2./nlon if m!=0 else 1./nlon
    m_factor/= np.sqrt(np.mean(abs(time_dep)**2))
    f_filt  = np.zeros_like(f[...,m])
    f_filt[freq_filt_idx] = f[freq_filt_idx,...,m]
    ut_filt = np.fft.ifft(f_filt, axis=0)
    if len(f.shape)==4:
        eigenfunction_all = ut_filt * np.conj(time_dep[:,None,None]) * m_factor
    elif len(f.shape)==3:
        eigenfunction_all = ut_filt * np.conj(time_dep[:,None]) * m_factor
    eigenfunction_1d  = np.mean(eigenfunction_all, axis=0)
    return eigenfunction_1d, eigenfunction_all

def find_time_dependence_multi(f_impt, freq_filt_idx, lat_impt, m, r_idx=-1):
    """
    Perform SVD on the input quantity and return the
    time dependence, the singular value and spatial
    dependence (optional).

    Parameters
    ----------
    f_impt : 3D or 4D numpy.array
        the Fourier spectrum to be used for SVD
    freq_filt_idx :
    lat_impt : 1D boolean numpy.array
        dimensions must satisfy len(lat_impt)==f_impt.shape[-2]
        a filter to only the specified latitudes for the SVD
    m : int
        azimuthal order of the mode to be extracted
    r_idx : int
        index of the depth to focus for the SVD
        redundant if len(f_impt.shape)==3
    bool_spatial_dep : bool
        if the spatial dependence is needed; default=False
    Results
    -------
    time_dep : 1D numpy.array
        complex time dependence to be projected
    singular_values : 1D numpy.array
        singular values from SVD
    spatial_dep : 1D numpy.array
        optional spatial dependence for the provided latitudes
    """
    if len(f_impt.shape)==4:
        f_filt = np.zeros_like(f_impt[:,r_idx,:,m]) * 1j
        f_filt[freq_filt_idx] = f_impt[freq_filt_idx,r_idx,:,m]
    elif len(f_impt.shape)==3:
        f_filt = np.zeros_like(f_impt[:,:,m]) * 1j
        f_filt[freq_filt_idx] = f_impt[freq_filt_idx,:,m]
    u_filt = np.fft.ifft(f_filt, axis=0)
    u,s,v = np.linalg.svd(u_filt[:,lat_impt], full_matrices=False)
    time_dep = u
    singular_values = s
    return time_dep, singular_values

def project_time_dependence_multi(f, freq_filt_idx, time_dep, m, kmax=1):
    '''
    Project the time dependence obtained from
    find_time_dependence routine to any given quantity.

    Parameters
    ----------
    f : 3D or 4D numpy.array
        quantity on which time dependence is projected
    freq_filt_idx : 1D numpy.array
        boolean array for frequency filter
    time_dep : 1D numpy.array
        complex time dependence to be projected
    m : int
        azimuthal order of the mode
    Returns
    -------
    eigenfunction_1d : 1D or 2D numpy.array
        complex eigenfunction as function of latitude (and depth, if provided)
    eigenfunction_all : 2D or 3D numpy.array
        set of complex eigenfunctions for all time steps
    '''

    nlon = f.shape[-1]
    m_factor = 2./nlon if m!=0 else 1./nlon
    m_factor/= np.sqrt(np.mean(abs(time_dep)**2))
    f_filt  = np.zeros_like(f[...,m])
    f_filt[freq_filt_idx] = f[freq_filt_idx,...,m]
    ut_filt = np.fft.ifft(f_filt, axis=0)
    eigenfunction_all = 0
    for k in range(kmax):
        eigenfunction_all += ut_filt * np.conj(time_dep[:,None,k]) * m_factor
    eigenfunction_1d  = np.mean(eigenfunction_all, axis=0)
    return eigenfunction_1d, eigenfunction_all

def find_rotation_factor(eigenfunction_1d_impt, lat, lat_anchor, r_idx=-1):
    '''
    Report the negative of the phase of the eigenfunction at the
    desired latitude, for use in apply_rotation_factor() routine.

    Parmeters
    ---------
    eigenfunction_1d_impt : 1D or 2D numpy.array
        main eigenfunction profile, to be rotated for nicer plots
    lat : 1D numpy.array
        latitude, in degrees
    lat_anchor : float
        latitude point to be the focus of this rotation, such that
        imaginary part of eigenfunction_1d_impt at this point is zero
    r_idx : int
        point in depth
    Returns
    -------
    rotation_factor : complex
        complex number to be mutiplied with all quantities to rotate
        them all by the same amount
    '''
    anchor = np.argmin(abs(lat-lat_anchor))
    if len(eigenfunction_1d_impt.shape)==2:
        rotation_factor = np.exp(-1j * np.angle(eigenfunction_1d_impt[r_idx, anchor]))
    elif len(eigenfunction_1d_impt.shape)==1:
        rotation_factor = np.exp(-1j * np.angle(eigenfunction_1d_impt[anchor]))
    return rotation_factor

def apply_rotation_factor(eigenfunction_1d, rotation_factor):
    '''
    Apply the factor reported by find_rotation_factor() routine
    to the input quantites.

    Parameters
    ----------
    eigenfunction_1d : 1D or 2D numpy.array
        eigenfunction profile, to be rotated for nicer plots
    rotation_factor : complex
        a multiplicative factor obtained from find_rotation_factor()
    Returns
    -------
    rotated_eigenfunction_1d : 1D or 2D numpy.array
        rotated eigenfunction profile
    '''
    rotated_eigenfunction_1d = eigenfunction_1d * rotation_factor
    return rotated_eigenfunction_1d

def get_eigenfunction_2d(eigenfunction_1d, m, lon):
    '''
    Generate (latitude,longitude) surface eigenfunction from
    the purely latitudinal input.

    Parameters
    ----------
    eigenfunction_1d : 1D or 2D numpy.array
        eigenfunction to be expanded in longitude
    m : int
        azimuthal order of the mode
    lon : 1D numpy.array
        longitude grid
    Returns
    -------
    eigenfunction_2d : 2D of 3D numpy.array
        eigenfunction covering the spherical surface
    '''
    if len(eigenfunction_1d.shape)==2:
        eigenfunction_2d = (eigenfunction_1d[...,None] * np.exp(1j * m * np.deg2rad(lon))[None,None,:]).real
    elif len(eigenfunction_1d.shape)==1:
        eigenfunction_2d = (eigenfunction_1d[...,None] * np.exp(1j * m * np.deg2rad(lon))[None,:]).real
    return eigenfunction_2d

def noise_covariance(efx, efy):
    """
    Calculating the noise co-variance matrix using eigenfunction realizations.

    Parameters
    ----------
    efx : 1D or 2D numpy.array
        east-west velocity
    efy : 1D or 2D numpy.array
        norht-south velocity
    Returns
    -------
    ncov : 2D of 3D numpy.array
        noise covariance matrix
    """
    if len(efx.shape)==3:
        n, nr, nlat = efx.shape
    elif len(efx.shape)==2:
        n, nlat = efx.shape
        nr = 1
    ncov = np.zeros((nr, 2*nlat, 2*nlat), dtype=np.complex_)
    for ir in range(nr):
        ncov[ir] = np.cov(efx[:,ir].T, efy[:,ir].T)
    if len(efx.shape)==3:
        return ncov
    elif len(efx.shape)==2:
        return ncov[-1]

def compute_lorentz_ln(nu, v, w, a, b):
    '''
    Generate lorentzian profile.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid
    v : float
        peak frequency
    w : float
        log of the line-width
    a : float
        log of the lorentzian peak
    b : float
        log of the lorentzian background
    Returns
    -------
    lorentzian : 1D numpy.array
        lorentzian profile for the input parameters and frequency grid
    '''
    lorentzian = np.exp(a) / (1 + ((nu - v)/(0.5*np.exp(w)))**2) + np.exp(b)
    return lorentzian

def compute_MLE_ln(c, x, y):
    '''
    Generate log likelihood.

    Parameters
    ----------
    c : 1D tuple
        set of parameters
    x : nD numpy.array
        independent variable
    y : nD numpy.array
        depedent variable from data
    Returns
    -------
    log_likelihood : float
        total log likelihood to be minimized in fit_MLE_params()
    '''
    yfit = compute_lorentz_ln(x, *c)
    log_likelihood = np.sum(np.log(yfit) + y/yfit)
    return log_likelihood

def fit_MLE_params(nu, p, estimate_errors=False, init=None):
    '''
    Maximum likelihood estimator routine.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid
    p : 1D numpy.array
        1D power spectrum to be fitted
    estimate_errors : bool, optional
        whether to estimate errors on the fitted parameters (default: False)
    init : sequence of 4 floats, optional
        starting [nu0, log gamma, log A, log B]; default: maximum of p,
        gamma = 20, A = max - median, B = median
    Returns
    -------
    Vfit : float
        fitted peak frequency
    Wfit : float
        fitted line-width
    Afit : float
        fitted loretzian amplitude
    Bfit : float
        fitted loretzian constant background
    '''
    if init is None:
        nu0 = nu[np.argmax(p)]
        B = np.median(p)
        A = p.max() - B
        init = [nu0, np.log(20), np.log(A), np.log(B)]
    res  = minimize(compute_MLE_ln, init, args=(nu, p), method='BFGS', tol=1e-12)
    Vfit = res.x[0]
    Wfit, Afit, Bfit = np.exp(res.x[1:])

    if estimate_errors:
        hess_inv = res.hess_inv  # dense numpy array for BFGS
        param_errors = np.sqrt(np.diag(hess_inv))
        sigma_log_gamma, sigma_log_A, sigma_log_B = param_errors[1], param_errors[2], param_errors[3]

        # Asymmetric errors in linear space
        gamma_up = Wfit * (np.exp( sigma_log_gamma) - 1)
        gamma_dn = Wfit * (1 - np.exp(-sigma_log_gamma))
        A_up = Afit * (np.exp( sigma_log_A) - 1)
        A_dn = Afit * (1 - np.exp(-sigma_log_A))
        B_up = Bfit * (np.exp( sigma_log_B) - 1)
        B_dn = Bfit * (1 - np.exp(-sigma_log_B))
        # nu0 is fit in linear space directly — symmetric
        sigma_nu0 = param_errors[0]
        return Vfit, Wfit, Afit, Bfit, sigma_nu0, (gamma_dn, gamma_up), (A_dn, A_up), (B_dn, B_up)
    else:
        return Vfit, Wfit, Afit, Bfit

def trim_empty_lats(u, r_idx=-1):
    '''
    Crop out the latitudes with no data.

    Parameters
    ----------
    u : 1D or 4D numpy.array
        the quantity to be cropped
    r_idx : int
        depth index

    Returns
    -------
    _smooth : 1D numpy.array
        smoothed eigenfunction
    '''
    if len(u.shape)==4:
        lat_val = np.nonzero(np.count_nonzero(~np.isnan(u[:,r_idx]), axis=(0,-1)))[0]
    elif len(u.shape)==2:
        lat_val = np.isfinite(u[r_idx])

    return lat_val

def fit_legendre(costhe, ef, lmax, weights=None):
    """
    Returns legendre polynomial coeffiecients from a least squares fit.
    Please give only valid datapoints. Crop null datapoints.

    Parameters
    ----------
    costhe : 1D numpy.array
        colatitude in radians
    ef : 1D numpy.array
        complex 1D eigenfuntion
    lmax : positive int
        shows the maximum l possible based on the resolution of the input

    Returns
    -------
    coeffs : 1D numpy.array
        array of complex legendre polynomial coefficients
    """
    coeffs = np.polynomial.legendre.legfit(costhe, ef, lmax, w=weights)
    return coeffs

def smooth_legendre(costhe, coeffs, cutoff):
    """
    Smooth the eigenfunctions using legendre polynomial.
    Please give only valid datapoints. Crop null datapoints.

    Parameters
    ----------
    costhe : 1D numpy.array
        colatitude in radians
    coeffs : 1D numpy.array
        array of complex legendre polynomial coefficients
    cutoff : int
        maximum l cutoff for reconstruction

    Returns
    -------
    _smooth : 1D numpy.array
        smoothed eigenfunction
    """
    _smooth  = np.polynomial.legendre.legval(costhe, coeffs[:cutoff])
    return _smooth

def calculate_spht_shtns(up, ut, colat, lon, lmmax):
    """
    Calculate spherical harmonic tranforms.

    Parameters
    ----------
    Returns
    -------
    """
    # valid_points = np.isfinite(up)
    assert (np.isfinite(up)==np.isfinite(ut)).all()
    uphi_carr, uthe_carr = np.nan_to_num(up), np.nan_to_num(-ut)
    mask_ = np.isfinite(up)
    #lat_grid = np.linspace(180, 0, nlat)
    nt, nr, nlat, nlon = uphi_carr.shape
    sh = shtns.sht(lmmax, lmmax)
    data_ux = np.zeros((nt, nr, sh.nlm)) * np.nan * 1j
    data_uy = np.zeros((nt, nr, sh.nlm)) * np.nan * 1j
    nlat, nphi = sh.set_grid(nlat, nlon, flags = 5)
    for t, r in itertools.product(range(nt), range(nr)):
        data_uy[t,r] = sh.analys(np.clip(uthe_carr[t,r], a_max=5000, a_min=-5000))
        data_ux[t,r] = sh.analys(np.clip(uphi_carr[t,r], a_max=5000, a_min=-5000))
    return data_ux, data_uy

def noise_mc(freq_filt_idx, freq, fup, fut, sym, m, lat_lims, r_idx, nlat, lat, lat_anchor, nu0, gamma, A, B, filtr, up_ef_og, ut_ef_og):
    """
    Generate noise realizations for the mode at the specified frequency.
    Parameters
    ----------
    freq_filt_idx : 1D numpy.array
        boolean array for frequency filter
    freq : 1D numpy.array
        frequency grid in nHz
    fup : 3D or 4D numpy.array
        Fourier spectrum of the east-west velocity
    fut : 3D or 4D numpy.array
        Fourier spectrum of the north-south velocity
    sym : string {'+', '-'}
        symmetry of the mode, '+' for symmetric, '-' for anti-symmetric
    m : int
        azimuthal order of the mode
    lat_lims : tuple of floats
        latitude limits for the latitudinal mask
    r_idx : int
        index of the depth to focus for the SVD
    nlat : int
        number of latitudes in the input data
    lat : 1D numpy.array
        latitude grid in degrees
    lat_anchor : float
        latitude point to be the focus of this rotation, such that
        imaginary part of eigenfunction_1d_impt at this point is zero
    nu0 : float
        peak frequency of the mode in nHz
    gamma : float
        log of the line-width of the mode
    A : float
        log of the lorentzian amplitude of the mode
    B : float
        log of the lorentzian background of the mode
    filtr : float
        frequency filtering width in nHz
    up_ef_og : 1D or 2D numpy.array
        original eigenfunction of the east-west velocity
    ut_ef_og : 1D or 2D numpy.array
        original eigenfunction of the north-south velocity
    Returns
    -------
    err_pr : 1D or 2D numpy.array
        error in the real part of east-west velocity eigenfunction
    err_pi : 1D or 2D numpy.array
        error in the imaginary part of east-west velocity eigenfunction
    err_tr : 1D or 2D numpy.array
        error in the real part of north-south velocity eigenfunction
    err_ti : 1D or 2D numpy.array
        error in the imaginary part of north-south velocity eigenfunction
    """

    freq_bkg = freq_filter(freq, [nu0-filtr-200,nu0-filtr]) | freq_filter(freq, [nu0+filtr,nu0+filtr+200])
    By = np.sqrt(np.median(abs(fut[freq_bkg,r_idx,:,m])**2, axis=0))[None,None]
    Bx = np.sqrt(np.median(abs(fup[freq_bkg,r_idx,:,m])**2, axis=0))[None,None]
    no   = np.sum(freq_filt_idx)
    ux_ef_arr, uy_ef_arr = [], []
    for j in range(50):
        rand_x = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*Bx/ np.sqrt(2)
        rand_y = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*By/ np.sqrt(2)
        if (sym=='+'):
            bkgx = (rand_x - rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y + rand_y[...,::-1])/2.0 * np.sqrt(2)
        elif (sym=='-'):
            bkgx = (rand_x + rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y - rand_y[...,::-1])/2.0 * np.sqrt(2)

        mod  = (np.random.normal(0,1,size=(no)) + 1j*np.random.normal(0,1,size=(no)))/np.sqrt(2)    ## mode phase
        mod *= np.sqrt(compute_lorentz_ln(freq[freq_filt_idx], nu0, np.log(gamma), np.log(A), -100))## sqrt(lorentzian) in f domain
        mode_x = (np.outer(mod, up_ef_og[r_idx])[:,None,:] + bkgx)  ## Mode as function of latitude and freq, scaled by eigenf in lat
        mode_y = (np.outer(mod, ut_ef_og[r_idx])[:,None,:] + bkgy)  ## Mode as function of latitude and freq, scaled by eigenf in lat
        fuy_sim, fux_sim = fut[:,r_idx][:,None].copy(), fup[:,r_idx][:,None].copy()
        fuy_sim[freq_filt_idx,...,m], fux_sim[freq_filt_idx,...,m] = mode_y, mode_x
        flist_impt = [fux_sim, fuy_sim]
        f_impt = concatenate_fourier_transforms(flist_impt)
        lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=len(flist_impt))
        time_dep, singular_values = find_time_dependence(f_impt, freq_filt_idx, lat_impt, m, r_idx)
        ux_ef, efx_arr = project_time_dependence(fux_sim, freq_filt_idx, time_dep, m)
        uy_ef, efy_arr = project_time_dependence(fuy_sim, freq_filt_idx, time_dep, m)
        ux_ef_arr.append(ux_ef); uy_ef_arr.append(uy_ef)

    y_norm = np.nanmedian(abs(ut_ef_og)/np.mean(abs(np.asarray(uy_ef_arr)), axis=0))
    x_norm = np.nanmedian(abs(up_ef_og)/np.mean(abs(np.asarray(ux_ef_arr)), axis=0))

    ux_ef_arr, uy_ef_arr, qxy_arr = [], [], []
    for j in range(100):
        rand_x = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*Bx/ np.sqrt(2)
        rand_y = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*By/ np.sqrt(2)
        if (sym=='+'):
            bkgx = (rand_x - rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y + rand_y[...,::-1])/2.0 * np.sqrt(2)
        elif (sym=='-'):
            bkgx = (rand_x + rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y - rand_y[...,::-1])/2.0 * np.sqrt(2)
        mod  = (np.random.normal(0,1,size=(no)) + 1j*np.random.normal(0,1,size=(no)))/np.sqrt(2)
        mod *= np.sqrt(compute_lorentz_ln(freq[freq_filt_idx], nu0, np.log(gamma), np.log(A), -100))
        mode_x = (np.outer(mod, up_ef_og[r_idx])[:,None,:]*x_norm + bkgx)  ## Mode as function of latitude and freq
        mode_y = (np.outer(mod, ut_ef_og[r_idx])[:,None,:]*y_norm + bkgy)  ## Mode as function of latitude and freq

        fuy_sim, fux_sim = fut[:,r_idx][:,None].copy(), fup[:,r_idx][:,None].copy()
        fuy_sim[freq_filt_idx,...,m], fux_sim[freq_filt_idx,...,m] = mode_y, mode_x
        flist_impt = [fux_sim, fuy_sim]
        f_impt = concatenate_fourier_transforms(flist_impt)
        lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=len(flist_impt))
        time_dep, singular_values = find_time_dependence(f_impt, freq_filt_idx, lat_impt, m, r_idx)
        ux_ef, efx_arr = project_time_dependence(fux_sim, freq_filt_idx, time_dep, m)
        uy_ef, efy_arr = project_time_dependence(fuy_sim, freq_filt_idx, time_dep, m)
        qxy = 0.5 * (ux_ef.real * uy_ef.real + ux_ef.imag * uy_ef.imag)

        ux_ef_arr.append(ux_ef); uy_ef_arr.append(uy_ef); qxy_arr.append(qxy)

    err_x = np.std(abs(np.asarray(ux_ef_arr)), axis=0)
    err_y = np.std(abs(np.asarray(uy_ef_arr)), axis=0)
    err_qxy = np.std(np.asarray(qxy_arr), axis=0)
    return err_x, err_y, err_qxy

def noise_mc_v2(freq_filt_idx, freq, fup, fut, sym, m, lat_lims, r_idx, nlat, lat, lat_anchor, nu0, gamma, A, B, filtr, up_ef_og, ut_ef_og):
    """
    Generate noise realizations for the mode at the specified frequency.
    Parameters
    ----------
    freq_filt_idx : 1D numpy.array
        boolean array for frequency filter
    freq : 1D numpy.array
        frequency grid in nHz
    fup : 3D or 4D numpy.array
        Fourier spectrum of the east-west velocity
    fut : 3D or 4D numpy.array
        Fourier spectrum of the north-south velocity
    sym : string {'+', '-'}
        symmetry of the mode, '+' for symmetric, '-' for anti-symmetric
    m : int
        azimuthal order of the mode
    lat_lims : tuple of floats
        latitude limits for the latitudinal mask
    r_idx : int
        index of the depth to focus for the SVD
    nlat : int
        number of latitudes in the input data
    lat : 1D numpy.array
        latitude grid in degrees
    lat_anchor : float
        latitude point to be the focus of this rotation, such that
        imaginary part of eigenfunction_1d_impt at this point is zero
    nu0 : float
        peak frequency of the mode in nHz
    gamma : float
        log of the line-width of the mode
    A : float
        log of the lorentzian amplitude of the mode
    B : float
        log of the lorentzian background of the mode
    filtr : float
        frequency filtering width in nHz
    up_ef_og : 1D or 2D numpy.array
        original eigenfunction of the east-west velocity
    ut_ef_og : 1D or 2D numpy.array
        original eigenfunction of the north-south velocity
    Returns
    -------
    err_pr : 1D or 2D numpy.array
        error in the real part of east-west velocity eigenfunction
    err_pi : 1D or 2D numpy.array
        error in the imaginary part of east-west velocity eigenfunction
    err_tr : 1D or 2D numpy.array
        error in the real part of north-south velocity eigenfunction
    err_ti : 1D or 2D numpy.array
        error in the imaginary part of north-south velocity eigenfunction
    """
    costhe = np.cos(np.deg2rad(90-lat))
    up_ef_sm = smooth_legendre_percentile(lat, up_ef_og, 0.95, sym, (nlat+1)//2)
    ut_ef_sm = smooth_legendre_percentile(lat, ut_ef_og, 0.95, sym, (nlat+1)//2)
    coeffs_p = legendre_coefficients(costhe, up_ef_og, (nlat+1)//2)
    coeffs_t = legendre_coefficients(costhe, ut_ef_og, (nlat+1)//2)
    lcut_p = np.cumsum(abs(coeffs_p)**2)>0.95 * np.sum(abs(coeffs_p)**2)
    lcut_t = np.cumsum(abs(coeffs_t)**2)>0.95 * np.sum(abs(coeffs_t)**2)

    freq_bkg = freq_filter(freq, [nu0-filtr-200,nu0-filtr]) | freq_filter(freq, [nu0+filtr,nu0+filtr+200])
    By = np.sqrt(np.median(abs(fut[freq_bkg,r_idx,:,m])**2, axis=0))[None,None]
    Bx = np.sqrt(np.median(abs(fup[freq_bkg,r_idx,:,m])**2, axis=0))[None,None]
    no = np.sum(freq_filt_idx)
    ux_ef_arr, uy_ef_arr = [], []
    for j in range(50):
        rand_x = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*Bx/ np.sqrt(2)
        rand_y = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*By/ np.sqrt(2)
        if (sym=='+'):
            bkgx = (rand_x - rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y + rand_y[...,::-1])/2.0 * np.sqrt(2)
        elif (sym=='-'):
            bkgx = (rand_x + rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y - rand_y[...,::-1])/2.0 * np.sqrt(2)
        else:
            bkgx = rand_x
            bkgy = rand_y

        mod  = (np.random.normal(0,1,size=(no)) + 1j*np.random.normal(0,1,size=(no)))/np.sqrt(2)    ## mode phase
        mod *= np.sqrt(compute_lorentz_ln(freq[freq_filt_idx], nu0, np.log(gamma), np.log(A), -100))## sqrt(lorentzian) in f domain
        mode_x = (np.outer(mod, up_ef_og)[:,None,:] + bkgx)  ## Mode as function of latitude and freq, scaled by eigenf in lat
        mode_y = (np.outer(mod, up_ef_og)[:,None,:] + bkgy)  ## Mode as function of latitude and freq, scaled by eigenf in lat
        fuy_sim, fux_sim = fut[:,r_idx][:,None].copy(), fup[:,r_idx][:,None].copy()
        fuy_sim[freq_filt_idx,...,m], fux_sim[freq_filt_idx,...,m] = mode_y, mode_x
        flist_impt = [fux_sim, fuy_sim]
        f_impt = concatenate_fourier_transforms(flist_impt)
        lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=len(flist_impt))
        time_dep, singular_values = find_time_dependence(f_impt, freq_filt_idx, lat_impt, m, r_idx)
        ux_ef, efx_arr = project_time_dependence(fux_sim, freq_filt_idx, time_dep, m)
        uy_ef, efy_arr = project_time_dependence(fuy_sim, freq_filt_idx, time_dep, m)
        ux_ef_arr.append(ux_ef); uy_ef_arr.append(uy_ef)

    y_norm = np.nanmedian(abs(ut_ef_og)/np.mean(abs(np.asarray(uy_ef_arr)), axis=0))
    x_norm = np.nanmedian(abs(up_ef_og)/np.mean(abs(np.asarray(ux_ef_arr)), axis=0))

    ux_ef_arr, uy_ef_arr, qxy_arr = [], [], []
    for j in range(100):
        rand_x = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*Bx/ np.sqrt(2)
        rand_y = (np.random.normal(0,1,size=(no, 1, nlat)) + 1j*np.random.normal(0,1,size=(no, 1, nlat)))*By/ np.sqrt(2)
        if (sym=='+'):
            bkgx = (rand_x - rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y + rand_y[...,::-1])/2.0 * np.sqrt(2)
        elif (sym=='-'):
            bkgx = (rand_x + rand_x[...,::-1])/2.0 * np.sqrt(2)
            bkgy = (rand_y - rand_y[...,::-1])/2.0 * np.sqrt(2)
        mod  = (np.random.normal(0,1,size=(no)) + 1j*np.random.normal(0,1,size=(no)))/np.sqrt(2)
        mod *= np.sqrt(compute_lorentz_ln(freq[freq_filt_idx], nu0, np.log(gamma), np.log(A), -100))
        coeffs_p_realz = mc_legendre(coeffs_p, lcut_p)
        coeffs_t_realz = mc_legendre(coeffs_t, lcut_t)
        up_ef_realz = smooth_legendre(costhe, coeffs_p_realz, (nlat+1)//2)
        ut_ef_realz = smooth_legendre(costhe, coeffs_t_realz, (nlat+1)//2)
        mode_x = (np.outer(mod, up_ef_realz)[:,None,:]*x_norm + bkgx)  ## Mode as function of latitude and freq, scaled by eigenf in lat
        mode_y = (np.outer(mod, up_ef_realz)[:,None,:]*y_norm + bkgy)  ## Mode as function of latitude and freq, scaled by eigenf in lat

        fuy_sim, fux_sim = fut[:,r_idx][:,None].copy(), fup[:,r_idx][:,None].copy()
        fuy_sim[freq_filt_idx,...,m], fux_sim[freq_filt_idx,...,m] = mode_y, mode_x
        flist_impt = [fux_sim, fuy_sim]
        f_impt = concatenate_fourier_transforms(flist_impt)
        lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=len(flist_impt))
        time_dep, singular_values = find_time_dependence(f_impt, freq_filt_idx, lat_impt, m, r_idx)
        ux_ef, efx_arr = project_time_dependence(fux_sim, freq_filt_idx, time_dep, m)
        uy_ef, efy_arr = project_time_dependence(fuy_sim, freq_filt_idx, time_dep, m)
        qxy = 0.5 * (ux_ef.real * uy_ef.real + ux_ef.imag * uy_ef.imag)

        ux_ef_arr.append(ux_ef); uy_ef_arr.append(uy_ef); qxy_arr.append(qxy)

    err_x = np.std(abs(np.asarray(ux_ef_arr)), axis=0)
    err_y = np.std(abs(np.asarray(uy_ef_arr)), axis=0)
    err_qxy = np.std(np.asarray(qxy_arr), axis=0)
    return err_x, err_y, err_qxy

def mc_legendre(coeffs, noise_l):
    """
    Generate Monte Carlo realizations of Legendre coefficients for a given mode.

    Parameters:
    coeffs (np.ndarray): Array of Legendre coefficients.
    noise_l (np.ndarray): Boolean array indicating which coefficients to modify.

    Returns:
    None
    """
    coeffs_mc = np.exp(1j*np.pi*np.random.rand(len(coeffs))) * abs(coeffs)
    # print(noise_l, coeffs_mc)
    coeffs[noise_l] = coeffs_mc[noise_l]
    return coeffs

def noise_chunks(up, ut, vort, div, t, lat, dtt, freq_lims, lat_lims, m, num_chunks=10, r_idx=-1):
    """
    Process the data chunks to find time dependence and project onto inertial modes.

    Parameters:
    up (np.ndarray): Zonal wind component.
    ut (np.ndarray): Meridional wind component.
    vort (np.ndarray): Vorticity.
    div (np.ndarray): Divergence.
    t (np.ndarray): Time array.
    lat (np.ndarray): Latitude array.
    dtt (float): Time step size.
    freq_lims (tuple): Frequency limits for filtering.
    lat_lims (tuple): Latitude limits for filtering.
    m (int): Mode number for projection.
    num_chunks (int): Number of chunks to split the data into.
    r_idx (int): Index for radial coordinate if applicable.

    Returns:
    tuple: Processed data chunks for zonal wind, meridional wind, vorticity, and divergence.
    """
    # Split the data chunk into equally sized pieces along the first axis
    up_chunks = np.array_split(up, num_chunks, axis=0)
    ut_chunks = np.array_split(ut, num_chunks, axis=0)
    vort_chunks = np.array_split(vort, num_chunks, axis=0)
    div_chunks = np.array_split(div, num_chunks, axis=0)
    t_chunks = np.array_split(t, num_chunks, axis=0)

    up_ef_chunks = []
    ut_ef_chunks = []
    vort_ef_chunks = []
    div_ef_chunks = []
    # Print the shape of each split data chunk
    for i, chunk in enumerate(up_chunks):
        fup_c = calculate_fft(up_chunks[i])
        fut_c = calculate_fft(ut_chunks[i])
        fvort_c = calculate_fft(vort_chunks[i])
        fdiv_c = calculate_fft(div_chunks[i])
        freq = calculate_frequency(up_chunks[i].shape[0], dtt)
        freq_filt_idx = freq_filter(freq, freq_lims)
        flist_impt = [fup_c, fut_c, fvort_c, fdiv_c]
        f_impt = concatenate_fourier_transforms(flist_impt)
        lat_impt = gen_lat_mask(lat, 'range', lat_lims=lat_lims, number_concatenated=len(flist_impt))
        time_dep, singular_values = find_time_dependence(f_impt, freq_filt_idx, lat_impt, m, r_idx)
        up_ef, efp_arr = project_time_dependence(fup_c, freq_filt_idx, time_dep, m)
        ut_ef, eft_arr = project_time_dependence(fut_c, freq_filt_idx, time_dep, m)
        vort_ef, efv_arr = project_time_dependence(fvort_c, freq_filt_idx, time_dep, m)
        div_ef, efd_arr = project_time_dependence(fdiv_c, freq_filt_idx, time_dep, m)
        up_ef_chunks.append(up_ef)
        ut_ef_chunks.append(ut_ef)
        vort_ef_chunks.append(vort_ef)
        div_ef_chunks.append(div_ef)
    up_ef_chunks = np.asarray(up_ef_chunks)
    ut_ef_chunks = np.asarray(ut_ef_chunks)
    vort_ef_chunks = np.asarray(vort_ef_chunks)
    div_ef_chunks = np.asarray(div_ef_chunks)

    #err_p = np.linalg.norm(up_ef_chunks - up_chunks, axis=1)
    err_p = np.std(abs(up_ef_chunks), axis=0) * np.sqrt(num_chunks/(num_chunks - 1))
    err_t = np.std(abs(ut_ef_chunks), axis=0) * np.sqrt(num_chunks/(num_chunks - 1))
    err_v = np.std(abs(vort_ef_chunks), axis=0) * np.sqrt(num_chunks/(num_chunks - 1))
    err_d = np.std(abs(div_ef_chunks), axis=0) * np.sqrt(num_chunks/(num_chunks - 1))

    return (up_ef_chunks, ut_ef_chunks, vort_ef_chunks, div_ef_chunks, err_p, err_t, err_v, err_d)

def legendre_coefficients(costhe, y, degree):
    """
    Calculate the coefficients of the Legendre polynomial representation for discrete data.

    Parameters:
    costhe : array-like
        The discrete input data points within the interval [-1, 1].
    y : array-like
        The discrete output (function values) data points corresponding to costhe.
    degree : int
        The degree of the polynomial to approximate the function.

    Returns:
    coefficients : list
        List of Legendre coefficients.
    """
    coefficients = []

    # Ensure costhe and y are numpy arrays
    costhe = np.array(costhe)
    y = np.array(np.nan_to_num(y))

    # Validate the interval of costhe
    if np.any((costhe < -1) | (costhe > 1)):
        raise ValueError("All costhe values must be within the interval [-1, 1]")

    # Number of data points
    num_points = len(costhe)

    # Calculate Legendre polynomial coefficients
    for n in range(degree + 1):
        # Get the n-th Legendre polynomial
        Pn = np.polynomial.legendre.Legendre.basis(n)

        # Compute the integrand values
        integrand_values = y * Pn(costhe)

        # Use Simpson's rule to approximate the integral
        integral_approx = simpson(integrand_values, x=costhe)

        # Calculate the normalization factor
        normalization_factor = (2 * n + 1) / 2

        # Append the normalized coefficient
        coefficients.append(integral_approx * normalization_factor)

    return np.asarray(coefficients).flatten()


def smooth_legendre_percentile(lat, u, percentile, sym, lmax):
    """
    Smooth the Legendre coefficients and return the specified percentile.
    """
    coeffs = legendre_coefficients(np.cos(np.deg2rad(90 - lat)), np.nan_to_num(u).flatten(), lmax)
    if sym=='+':
        coeffs[1::2] = 0
    elif sym=='-':
        coeffs[::2] = 0
    l_filt = np.cumsum(abs(coeffs)**2) <= percentile * np.sum(abs(coeffs)**2)
    smoothed = np.polynomial.legendre.legval(np.cos(np.deg2rad(90 - lat)), coeffs[l_filt])
    return smoothed[None]


def nansmooth_gaussian(data, fwhm, return_se=False, return_sem=False, **kwargs):
    """
    --- Parameters ---
    data: numpy.ndarray
    sigma: float
    --- Returns ---
    out: numpy.ndarray
        gaussian-weighted-smoothing results
    se: numpy.ndarray
        gaussian-weighted-smoothing (unbiased) standard deviation (standard error)
    sem: numpy.ndarray
        standard error of the weighted mean
    --- Usage ---
    arr_o, sem_o = nansmooth_gaussian(arr_i, fwhm, return_sem=True, axis=?, mode='constant', cval=0)
    --- Reference ---
    gsl_stats_wvariance
    http://en.wikipedia.org/wiki/Mean_square_weighted_deviation
    """
    sigma = fwhm/np.sqrt(8*np.log(2))
    lw = int(4.0 * sigma + 0.5)
    w = np.exp(-0.5*((np.arange(2*lw+1, dtype='f8') - lw)/sigma)**2)
    #w /= w.sum()

    valid = ~np.isnan(data)
    b = valid.astype('f8')
    a = data.copy()
    a[~valid] = 0

    sw = convolve1d(b, w, **kwargs)
    swa = convolve1d(a, w, **kwargs)

    if return_se or return_sem:
        ret = [swa/sw]
        sww = convolve1d(b, w**2, **kwargs)
        swaa = convolve1d(a**2, w, **kwargs)
        se = np.sqrt((swaa*sw-swa*swa)/(sw*sw-sww))
        sem = np.sqrt(sww)/sw * se
        if return_se: ret.append(se)
        if return_sem: ret.append(sem)
        return ret
    else:
        return swa/sw


def generate_mc_realization(nu, Vfit, Wfit, Afit, Bfit, dof=8, rng=None):
    '''
    Draw one synthetic power spectrum realization from the best-fit model.

    Each power bin is drawn as chi^2 (dof degrees of freedom) distributed
    about the model, normalized so its mean equals the model value (i.e.
    model * chisquare(dof)/dof). dof=2 recovers the single-segment
    exponential noise statistics; dof=8 corresponds to power averaged over
    4 independent segments (2 dof each). Drawing realizations this way
    (rather than resampling the observed spectrum) reproduces the actual
    noise process of the data.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid used in the fit
    Vfit, Wfit, Afit, Bfit : float
        best-fit lorentzian parameters (linear, not log)
    dof : int, optional
        degrees of freedom of the chi^2 noise distribution (default: 8)
    rng : numpy.random.Generator, optional
        random generator to draw from; pass a seeded generator (e.g.
        np.random.default_rng(seed)) for reproducible realizations
        (default: an unseeded generator, i.e. non-reproducible)
    Returns
    -------
    p_sim : 1D numpy.array
        synthetic power spectrum realization on the same frequency grid
    '''
    if rng is None:
        rng = np.random.default_rng(6)
    model = compute_lorentz_ln(nu, Vfit, np.log(Wfit), np.log(Afit), np.log(Bfit))
    p_sim = model * rng.chisquare(dof, size=model.shape) / dof
    return p_sim

def estimate_errors_mc(nu, Vfit, Wfit, Afit, Bfit, n_mc=1000, dof=8, seed=None):
    '''
    Estimate errors on the MLE-fitted lorentzian parameters via Monte Carlo.

    Generates n_mc synthetic realizations of the power spectrum from the
    best-fit model (see generate_mc_realization()), refits each one with
    fit_MLE_params(), and uses the spread of recovered parameters as the
    parameter errors. This captures skew/non-Gaussianity in the parameter
    distributions that the Hessian-based (BFGS covariance) errors miss.

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid used in the fit
    Vfit, Wfit, Afit, Bfit : float
        best-fit parameters from fit_MLE_params(nu, p)
    n_mc : int, optional
        number of Monte Carlo realizations (default: 1000)
    dof : int, optional
        degrees of freedom of the chi^2 noise distribution (default: 8)
    seed : int, optional
        seed for the random generator, for reproducible errors across runs
        (default: None, i.e. non-reproducible)
    Returns
    -------
    samples : 2D numpy.array, shape (n_mc, 4)
        recovered [V, W, A, B] for each realization
    med : 1D numpy.array, shape (4,)
        median of each parameter across realizations
    err_dn, err_up : 1D numpy.array, shape (4,)
        16th-50th and 50th-84th percentile spreads (asymmetric 1-sigma errors)
    '''
    rng = np.random.default_rng(seed)
    samples = np.zeros((n_mc, 4))
    for j in range(n_mc):
        p_sim = generate_mc_realization(nu, Vfit, Wfit, Afit, Bfit, dof=dof, rng=rng)
        samples[j] = fit_MLE_params(nu, p_sim)

    p16, med, p84 = np.percentile(samples, [16, 50, 84], axis=0)
    err_dn, err_up = med - p16, p84 - med
    return samples, med, err_dn, err_up

def boxcar_fit_grid(freq, fit_range, nbins):
    '''
    Frequency bins for a fit to a boxcar-smoothed spectrum.

    The bins of fit_range (edges included, as in freq_filter()) plus
    (nbins-1)//2 bins on each side, so that the running mean over nbins
    bins (boxcar_mean()) is defined on every bin of fit_range without
    edge effects.

    Parameters
    ----------
    freq : 1D numpy.array
        frequency grid in any order (e.g. calculate_frequency())
    fit_range : (float, float)
        [lo, hi] of the fit
    nbins : int
        odd width of the boxcar in frequency bins (1 = no smoothing)
    Returns
    -------
    idx : 1D numpy.array of int
        indices into freq of the padded range, in increasing frequency
    '''
    if int(nbins) != nbins or nbins < 1 or nbins % 2 == 0:
        raise ValueError(f'nbins must be an odd integer >= 1, got {nbins!r}')
    order = np.argsort(freq)
    fs = freq[order]
    core = np.flatnonzero((fs >= fit_range[0]) & (fs <= fit_range[1]))
    if core.size == 0:
        raise ValueError(f'no frequency bin inside {fit_range}')
    h = (int(nbins) - 1) // 2
    i0, i1 = core[0] - h, core[-1] + h
    if i0 < 0 or i1 >= len(fs):
        raise ValueError(f'{fit_range} is less than {h} bins from the end of the frequency grid')
    return order[i0:i1 + 1]

def boxcar_mean(p, nbins):
    '''
    Running mean over nbins bins (odd), only where the window is complete:
    the output has len(p) - nbins + 1 points, centred on p[h:len(p)-h],
    h = (nbins-1)//2. Use it on p[boxcar_fit_grid(...)].
    '''
    return np.convolve(p, np.ones(int(nbins)) / nbins, mode='valid')

def compute_lorentz_boxcar_ln(nu, v, w, a, b, nbins, df):
    '''
    Lorentzian of compute_lorentz_ln() smoothed by the running mean of
    boxcar_mean(): at each nu, the mean of the profile at the nbins points
    nu + k*df, k = -(nbins-1)/2 ... (nbins-1)/2. This is the expectation
    of the smoothed spectrum, so a fit with it does not broaden gamma.
    nbins = 1 gives compute_lorentz_ln().

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid
    v, w, a, b : float
        as in compute_lorentz_ln() (w, a, b are logs)
    nbins : int
        odd width of the boxcar in frequency bins
    df : float
        frequency bin width
    '''
    h = (int(nbins) - 1) // 2
    k = np.arange(-h, h + 1) * df
    return compute_lorentz_ln(np.asarray(nu)[..., None] + k, v, w, a, b).mean(-1)

def compute_MLE_boxcar_ln(c, x, y, nbins, df):
    '''
    Log likelihood of compute_MLE_ln() with the smoothed model
    compute_lorentz_boxcar_ln(). The smoothed bins are correlated, so this is
    not the exact likelihood: the best fit is unbiased, but errors from its
    Hessian are too small by about sqrt(nbins); use
    estimate_errors_mc_boxcar() for the errors.
    '''
    yfit = compute_lorentz_boxcar_ln(x, *c, nbins, df)
    return np.sum(np.log(yfit) + y/yfit)

def fit_MLE_boxcar(nu, p, nbins, df, init=None, gamma_min=None, ftol=1e-14):
    '''
    MLE fit of the smoothed Lorentzian (compute_lorentz_boxcar_ln()) to a
    spectrum smoothed with boxcar_mean().

    Parameters
    ----------
    nu : 1D numpy.array
        frequency grid of the smoothed spectrum (increasing)
    p : 1D numpy.array
        smoothed power spectrum
    nbins : int
        odd width of the boxcar in frequency bins
    df : float
        frequency bin width
    init : sequence of 4 floats, optional
        starting [nu0, log gamma, log A, log B]; default: maximum of p,
        gamma = 20, A = max - median, B = median
    gamma_min : float, optional
        lower bound on gamma (default: none)
    ftol : float, optional
        relative change of the likelihood at which L-BFGS-B stops (default: 1e-14;
        gtol is fixed at 1e-10)
    Returns
    -------
    Vfit, Wfit, Afit, Bfit : float
        peak frequency, linewidth (FWHM), amplitude, background
    '''
    if init is None:
        B = np.median(p)
        init = [nu[np.argmax(p)], np.log(20), np.log(max(p.max() - B, 1e-3 * B)), np.log(B)]
    bounds = [(None, None), (None if gamma_min is None else np.log(gamma_min), None),
              (None, None), (None, None)]
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):   # line-search trial steps
        res = minimize(compute_MLE_boxcar_ln, init, args=(nu, p, nbins, df), method='L-BFGS-B',
                       bounds=bounds, options=dict(ftol=ftol, gtol=1e-10, maxiter=10000))
    Vfit = res.x[0]
    Wfit, Afit, Bfit = np.exp(res.x[1:])
    return Vfit, Wfit, Afit, Bfit

def estimate_errors_mc_boxcar(nu_pad, nbins, Vfit, Wfit, Afit, Bfit, n_mc=1000, dof=8, seed=None,
                              gamma_min=None, ftol=1e-14):
    '''
    Monte Carlo errors of fit_MLE_boxcar(), as estimate_errors_mc() but each
    realisation is smoothed before it is refitted, so that the correlation
    the smoothing introduces is in the errors.

    Each realisation is drawn on the padded raw grid nu_pad (the frequencies
    of boxcar_fit_grid()) with generate_mc_realization(), smoothed with
    boxcar_mean() and fitted with fit_MLE_boxcar(), starting at the best fit.

    Parameters
    ----------
    nu_pad : 1D numpy.array
        padded frequency grid, increasing, uniform
    nbins : int
        odd width of the boxcar in frequency bins
    Vfit, Wfit, Afit, Bfit : float
        best-fit parameters (linear)
    n_mc, dof, seed :
        as in estimate_errors_mc(); dof is that of the raw (unsmoothed) bins
    gamma_min : float, optional
        lower bound on gamma in the refits, as in the fit
    ftol : float, optional
        tolerance of the refits, as in fit_MLE_boxcar()
    Returns
    -------
    samples, med, err_dn, err_up :
        as in estimate_errors_mc()
    '''
    h = (int(nbins) - 1) // 2
    nu = nu_pad[h:len(nu_pad) - h]
    df = nu_pad[1] - nu_pad[0]
    init = [Vfit, np.log(Wfit), np.log(Afit), np.log(Bfit)]
    rng = np.random.default_rng(seed)
    samples = np.zeros((n_mc, 4))
    for j in range(n_mc):
        p_sim = generate_mc_realization(nu_pad, Vfit, Wfit, Afit, Bfit, dof=dof, rng=rng)
        samples[j] = fit_MLE_boxcar(nu, boxcar_mean(p_sim, nbins), nbins, df, init=init,
                                    gamma_min=gamma_min, ftol=ftol)

    p16, med, p84 = np.percentile(samples, [16, 50, 84], axis=0)
    err_dn, err_up = med - p16, p84 - med
    return samples, med, err_dn, err_up

def estimate_vmax_error_propagation(up_sm, ut_sm, up_err_r, up_err_i, ut_err_r, ut_err_i, m, lon):
    '''
    Analytic (linear/Gaussian) error propagation for the peak speed
    max(v_2d), where v_2d = sqrt(up_2d**2 + ut_2d**2) and up_2d, ut_2d are
    the (latitude, longitude) reconstructions of up_sm, ut_sm.

    up_2d = Re[up_sm * exp(i*m*phi)] = up_r*cos(m*phi) - up_i*sin(m*phi),
    and similarly for ut_2d, where up_r, up_i are the real/imaginary parts
    of up_sm. Treating up_r, up_i, ut_r, ut_i as independent, standard
    first-order error propagation through this (fixed) longitude dependence
    and then through sqrt(a**2+b**2) gives the error on v_2d at each point;
    this is evaluated at the (latitude, longitude) location where v_2d peaks.

    Parameters
    ----------
    up_sm, ut_sm : 1D or 2D numpy.array
        smoothed complex eigenfunctions (east-west, north-south) on the
        latitude grid, as returned by project_onto_legendre_rs()
    up_err_r, up_err_i, ut_err_r, ut_err_i : numpy.array
        per-latitude 1-sigma errors on the real/imaginary parts of up_sm,
        ut_sm, as returned by project_onto_legendre_rs()
    m : int
        azimuthal order of the mode
    lon : 1D numpy.array
        longitude grid in degrees
    Returns
    -------
    v_max : float
        peak value of v_2d = sqrt(up_2d**2+ut_2d**2)
    sigma_v_max : float
        propagated 1-sigma error on v_max
    '''
    up_2d = get_eigenfunction_2d(up_sm, m, lon)
    ut_2d = get_eigenfunction_2d(ut_sm, m, lon)
    v_2d = np.sqrt(up_2d**2 + ut_2d**2)

    idx = np.unravel_index(np.nanargmax(v_2d), v_2d.shape)
    lat_idx, lon_idx = idx[-2], idx[-1]

    phi = np.deg2rad(lon[lon_idx])
    cos_mphi, sin_mphi = np.cos(m*phi), np.sin(m*phi)

    sigma_up2d = np.sqrt((cos_mphi*up_err_r[lat_idx])**2 + (sin_mphi*up_err_i[lat_idx])**2)
    sigma_ut2d = np.sqrt((cos_mphi*ut_err_r[lat_idx])**2 + (sin_mphi*ut_err_i[lat_idx])**2)

    v_max = v_2d[idx]
    sigma_v_max = np.sqrt((up_2d[idx]/v_max*sigma_up2d)**2 + (ut_2d[idx]/v_max*sigma_ut2d)**2)
    return v_max, sigma_v_max
