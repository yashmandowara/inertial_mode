# import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import Locator
from scipy.ndimage import gaussian_filter

__all__ = [
    'math_ticklabel0', 'math_ticklabel1', 'math_ticklabel2',
    'mathdegree_ticklabel', 'mathdegree_ticklabel0', 'MaxTwoDecimalAutoLocator',
    'gaussian_filter_nan',
]


def math_ticklabel0(val, pos):
    return f"${int(val)}$"

def math_ticklabel1(val, pos):
    return f"${val:.1f}$"

def math_ticklabel2(val, pos):
    return f"${val:.2f}$"

def mathdegree_ticklabel(val, pos):
    return f"${val}\\degree$"

def mathdegree_ticklabel0(val, pos):
    return f"${int(val)}\\degree$"


class MaxTwoDecimalAutoLocator(Locator):
    """
    Matplotlib Locator that chooses automatically a tick interval so all
    ticks will be at most 2 decimal digits, and intervals adapt to the data range.
    """
    def __init__(self, nbins=5):
        self.nbins = nbins
        # Allowed intervals: at most 2 decimals
        self.intervals = np.array([
            0.01, 0.02, 0.05,
            0.1, 0.2, 0.5,
            1, 2, 5, 10, 20, 50, 100, 200, 500
        ])
        super().__init__()

    def __call__(self):
        vmin, vmax = self.axis.get_view_interval()
        data_range = abs(vmax - vmin)
        raw_step = data_range / max(1, self.nbins)
        step = self.intervals[self.intervals >= raw_step].min()
        start = np.ceil(vmin / step) * step
        ticks = np.arange(start, vmax + step, step)
        ticks = np.round(ticks, 2)
        ticks = ticks[(ticks >= vmin) & (ticks <= vmax)]
        return ticks

    def tick_values(self, vmin, vmax):
        data_range = abs(vmax - vmin)
        raw_step = data_range / max(1, self.nbins)
        step = self.intervals[self.intervals >= raw_step].min()
        start = np.ceil(vmin / step) * step
        ticks = np.arange(start, vmax + step, step)
        ticks = np.round(ticks, 2)
        ticks = ticks[(ticks >= vmin) & (ticks <= vmax)]
        return ticks


def gaussian_filter_nan(data, sigma, axes):
    """NaN-aware Gaussian filter: NaNs are excluded from the convolution and
    returned as NaN. The input array is left unmodified."""
    data = np.array(data, dtype=float)  # copy; do not clobber the caller's NaNs
    data_nan = np.isnan(data)
    data[data_nan] = 0
    filtered_data = gaussian_filter(data, sigma=sigma, axes=axes)
    norm = gaussian_filter((~data_nan).astype(float), sigma=sigma, axes=axes)
    filtered_data[norm>0] /= norm[norm>0]
    filtered_data[norm==0] = np.nan
    return filtered_data
