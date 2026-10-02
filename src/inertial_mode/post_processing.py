import numpy as np

__all__ = [
    'relate_lon',
]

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
