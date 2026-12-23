# %%
import numpy as np
from inertial_mode.config import GLOBAL_HS_FITS, SFF_DIR, ensure_dir
ensure_dir(f'{SFF_DIR}/ef_pp')
from inertial_mode.pipeline_v2 import estimate_errors_mc, get_eigenfunction_2d
from inertial_mode.legendre_projection import project_onto_legendre_rs
from astropy.io import fits
# import matplotlib.pyplot as plt
import glob, os

infile = f'{GLOBAL_HS_FITS}'
hdus = fits.open(infile)
om = np.nanmean(hdus['rot_nHz'].data,axis=0)  # one hemisphere [nHz], dimensions: [t,r,lat]
err = np.nanmean(hdus['err'].data, axis=0)
latMesh = hdus['latitude'].data['lat'] # one hemisphere [deg]
theta = np.deg2rad(90-latMesh)
r_dr = hdus['rmesh'].data['r'] # [Rsun]
r_index = np.argmin(np.abs(r_dr - 1))

# %%
## f'{SFF_UNSYM_DIR}'
## f'{SFF_DIR}'
folder = f'{SFF_DIR}'
ffiles = glob.glob(folder + '/hmi_rda_05_new_300*.npz')
ffiles = sorted(ffiles, key=os.path.getmtime)
# ffiles = ffiles[-5:] + ffiles[:-5] ##temporary fix to move last 5 files to top
print(ffiles[0], '\n', np.load(ffiles[0]).files)

# %%
'unsym' in folder

# %%
## for table: {t:mode params}
## Prints one LaTeX row per mode: these rows are the table of mode parameters
## in the paper (doi:10.1051/0004-6361/202661921). Nothing is saved to a file.
for j in range(len(ffiles)):
    f = ffiles[j]
    data = np.load(f)
    up_ef = data['up_ef']
    ut_ef = data['ut_ef']
    up_efa = data['up_efa']
    ut_efa = data['ut_efa']
    up_efq = data['up_efq']
    ut_efq = data['ut_efq']
    crit_lat = data['crit_lat']
    lat = data['lat']
    lat_val = abs(lat)<=85.
    lon = data['lon']
    filtr = data['filtr']
    colat_rad = np.deg2rad(90 - lat)
    pfit = data['pfit']
    freq = data['freq']
    freq_fit = data['freq_fit']
    A, B, gamma, nu0 = data['A'], data['B'], data['gamma'], data['nu0']
    do_fit = data['do_fit']
    freq_filt = data['freq_filt']
    lat_val = abs(lat) <= 85
    m = int(f.split('_')[-3])
    modetype = f.split('_')[-2]
    crit_lat_surf = latMesh[np.argmin(np.abs(m*(om[r_index]-456)-nu0))]

    sigma_nu0=data['sigma_nu0']
    (gamma_dn, gamma_up) = data['sigma_gamma']
    (A_dn, A_up) = data['sigma_A']
    (B_dn, B_up) = data['sigma_B']

    if 'unsym' in folder:
        sym_p, sym_t = 'none', 'none'
        if modetype == 'hp+':
            modetype = 'HL$-$'
            y_1d = '$P_{\\phi}^+$ $60\\degree\\leq|90\\degree-\\theta|\\leq 75\\degree$'
        elif modetype == 'lt+':
            modetype = 'ER$+$'
            y_1d = '$P_{\\theta}^+$ $|90\\degree-\\theta|\\leq 15\\degree$'
        elif modetype == 'hp-':
            modetype = 'HL$+$'
            y_1d = '$P_{\\phi}^-$ $60\\degree\\leq|90\\degree-\\theta|\\leq 75\\degree$'
    else:
        if modetype == 'hp+':
            modetype = 'HL$-$'
            sym_p, sym_t = '+', '-'
            y_1d = '$P_{\\phi}^+$ $60\\degree\\leq|90\\degree-\\theta|\\leq 75\\degree$'
        elif modetype == 'lt+':
            modetype = 'ER$+$'
            sym_p, sym_t = '-', '+'
            y_1d = '$P_{\\theta}^+$ $|90\\degree-\\theta|\\leq 15\\degree$'
        elif modetype == 'hp-':
            modetype = 'HL$+$'
            sym_p, sym_t = '-', '+'
            y_1d = '$P_{\\phi}^-$ $60\\degree\\leq|90\\degree-\\theta|\\leq 75\\degree$'
    lat_val = abs(lat) <= 85
    l_cutoff = 25
    up_sm, ut_sm, up_err_r, up_err_i, ut_err_r, ut_err_i, rs, rs_err, l_arr, fl_up, fl_ut, fl_rs, mask = project_onto_legendre_rs(up_ef[-1], ut_ef[-1], lat, symmetryuphi=sym_p, num_samples=1000, l_cutoff=l_cutoff)
    up_sm, ut_sm = up_sm[None], ut_sm[None]
    up_sm[:,~lat_val], ut_sm[:,~lat_val], rs[~lat_val] = 0, 0, 0
    up_err_i[~lat_val], ut_err_i[~lat_val], up_err_r[~lat_val], ut_err_r[~lat_val], rs_err[~lat_val] = 0, 0, 0, 0, 0
    up_sm2d = get_eigenfunction_2d(up_sm, m, lon)
    ut_sm2d = get_eigenfunction_2d(ut_sm, m, lon)
    rs_2d = ut_sm2d*up_sm2d
    rs_1d = np.nanmean(rs_2d, axis=(0,-1))

    ### active
    upa_sm, uta_sm, upa_err_r, upa_err_i, uta_err_r, uta_err_i, rsa, rsa_err, la_arr, fla_up, fla_ut, fla_rs, maska = project_onto_legendre_rs(up_efa[-1], ut_efa[-1], lat, symmetryuphi=sym_p, num_samples=1000, l_cutoff=l_cutoff)
    upa_sm, uta_sm = upa_sm[None], uta_sm[None]
    upa_sm[:,~lat_val], uta_sm[:,~lat_val], rsa[~lat_val] = 0, 0, 0
    upa_err_i[~lat_val], uta_err_i[~lat_val], upa_err_r[~lat_val], uta_err_r[~lat_val], rsa_err[~lat_val] = 0, 0, 0, 0, 0
    upa_sm2d = get_eigenfunction_2d(upa_sm, m, lon)
    uta_sm2d = get_eigenfunction_2d(uta_sm, m, lon)
    rsa_2d = uta_sm2d*upa_sm2d

    ### quiet
    upq_sm, utq_sm, upq_err_r, upq_err_i, utq_err_r, utq_err_i, rsq, rsq_err, lq_arr, flq_up, flq_ut, flq_rs, maskq = project_onto_legendre_rs(up_efq[-1], ut_efq[-1], lat, symmetryuphi=sym_p, num_samples=1000, l_cutoff=l_cutoff)
    upq_sm, utq_sm = upq_sm[None], utq_sm[None]
    upq_sm[:,~lat_val], utq_sm[:,~lat_val], rsq[~lat_val] = 0, 0, 0
    upq_err_i[~lat_val], utq_err_i[~lat_val], upq_err_r[~lat_val], utq_err_r[~lat_val], rsq_err[~lat_val] = 0, 0, 0, 0, 0
    upq_sm2d = get_eigenfunction_2d(upq_sm, m, lon)
    utq_sm2d = get_eigenfunction_2d(utq_sm, m, lon)
    rsq_2d = utq_sm2d*upq_sm2d

    up_mavg = []
    ut_mavg = []
    rs_mavg = []
    for i in range(len(data['up_all_mavg'])):
        a,b,_,_,_,_,c = project_onto_legendre_rs(data['up_all_mavg'][i,-1], data['ut_all_mavg'][i,-1], lat, symmetryuphi=sym_p, num_samples=1000, l_cutoff=l_cutoff)[:7]
        up_mavg.append(a)
        ut_mavg.append(b)
        rs_mavg.append(c)
        # up_mavg.append(data['up_all_mavg'][i,-1])
        # ut_mavg.append(data['ut_all_mavg'][i,-1])
        # rs_mavg.append(project_onto_legendre_rs(data['up_all_mavg'][i,-1], data['ut_all_mavg'][i,-1], lat, symmetryuphi=sym_p, num_samples=1000, l_cutoff=l_cutoff)[6])

    rs_mavg = np.array(rs_mavg)

    # rsa = np.array(rs_mavg[1])
    # rsq = np.array(rs_mavg[7])

    v_2d = np.sqrt(up_sm2d**2+ut_sm2d**2)
    _, med, errorlo, errorup = estimate_errors_mc(freq[freq_fit], nu0, gamma, A, B, n_mc=1000, seed=0, dof=7)

    def latex_value(value, lo_err, hi_err, precision=1):
        return (f'${value:.{precision}f}^{{+{hi_err:.{precision}f}}}'
            f'_{{-{lo_err:.{precision}f}}}$')


    # print(j+1, m, modetype, np.round(nu0,1), np.round(gamma,1), np.round(crit_lat_surf,1), np.round(np.nanmax(abs(v_2d)), 1), np.round(abs(lat[np.unravel_index(np.nanargmax(abs(v_2d)), v_2d.shape)[1]]), 1), np.round(np.max(rsa), 1), np.round(np.max(rsq), 1))
    # max Q only where fig6 shows it (|lat| <= 85 deg); for m > 4 the polar Q is noise, so |lat| < 60 deg
    q_sel = (abs(lat) <= 85) & ((abs(lat) < 60) if m > 4 else True)
    latex_row = (
        f"{m} & {modetype} & {latex_value(nu0, errorlo[0], errorup[0]) if do_fit else f'${nu0:.1f}$'} & {latex_value(gamma, errorlo[1], errorup[1]) if do_fit else '$-$'} & "
        f"{crit_lat_surf:.1f}$^\circ$ & {np.nanmax(abs(v_2d)):.1f} & "
        f"{abs(lat[q_sel][np.nanargmax(abs(rs_1d[q_sel]))]):.1f}$^\circ$ & "
        f"{np.max(rs_1d[q_sel]):.1f} & "
        f"{np.max(rs_mavg[11][q_sel]):.1f} & {np.max(rs_mavg[6][q_sel]):.1f} \\\\"
    )
    print(latex_row)
    # print(m, modetype, np.round(nu0,1), np.round(gamma,1), np.round(crit_lat_surf,1), np.round(np.nanmax(abs(v_2d)), 1), np.round(abs(lat[np.unravel_index(np.nanargmax(abs(v_2d)), v_2d.shape)[1]]), 1), np.round(np.max(rs_mavg[11]), 1), np.round(np.max(rs_mavg[6]), 1))

    np.savez(folder+f'/ef_pp/k_{j+1}.npz', up_sm=up_sm, ut_sm=ut_sm, crit_lat=crit_lat, crit_lat_surf=crit_lat_surf, lat=lat, lon=lon, filtr=filtr, colat_rad=colat_rad, pfit=pfit, freq=freq, freq_fit=freq_fit, A=A, B=B, gamma=gamma, nu0=nu0, do_fit=do_fit, freq_filt=freq_filt, up_sm2d=up_sm2d, ut_sm2d=ut_sm2d, rs_2d=rs_2d, modetype=modetype, sym_p=sym_p, sym_t=sym_t, y_1d=y_1d, m=m, rs=rs, up_err_r=up_err_r, up_err_i=up_err_i, ut_err_r=ut_err_r, ut_err_i=ut_err_i, rs_err=rs_err, l_arr=l_arr, fl_up=fl_up, fl_ut=fl_ut, mask=mask,
    up_sm_mavg=up_mavg, ut_sm_mavg=ut_mavg,
    rs_sm_mavg=rs_mavg, t_cm_mavg=data['t_cm_mavg'], upa_sm=upa_sm, uta_sm=uta_sm, upa_sm2d=upa_sm2d, uta_sm2d=uta_sm2d, rsa_2d=rsa_2d, upa_err_r=upa_err_r, upa_err_i=upa_err_i, uta_err_r=uta_err_r, uta_err_i=uta_err_i, rsa_err=rsa_err, rsa=rsa, la_arr=la_arr, fla_up=fla_up, fla_ut=fla_ut, maska=maska, upq_sm=upq_sm, utq_sm=utq_sm, upq_sm2d=upq_sm2d, utq_sm2d=utq_sm2d, rsq_2d=rsq_2d, upq_err_r=upq_err_r, upq_err_i=upq_err_i, utq_err_r=utq_err_r, utq_err_i=utq_err_i, rsq_err=rsq_err, rsq=rsq, lq_arr=lq_arr, flq_up=flq_up, flq_ut=flq_ut, maskq=maskq, flq_rs=flq_rs, fla_rs=fla_rs, fl_rs=fl_rs, nu_err= np.array([errorlo[0], errorup[0]]), gamma_err=np.array([errorlo[1], errorup[1]]))

# %%
rs_2d.shape

# %%
data['t_cm_mavg'][6], data['t_cm_mavg'][11]
