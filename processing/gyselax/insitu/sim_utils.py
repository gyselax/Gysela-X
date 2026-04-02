"""
In-situ debugging utilities for GyselaX.
"""

import xarray as xr
import matplotlib.pyplot as plt


def plot_poloidal_CS(data_tor2D, R_coord, Z_coord, data_name):
    """Plots a 2D poloidal cross-section for PDI pycall debugging."""
    field_name = bytes(data_name).decode("utf-8").strip("\x00")
    da_2d = xr.DataArray(
        data_tor2D,
        dims=["tor1", "tor2"],
        coords={"R": (("tor1", "tor2"), R_coord), "Z": (("tor1", "tor2"), Z_coord)},
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    da_2d.plot.pcolormesh(x="R", y="Z", ax=ax, cmap="viridis")
    ax.set_aspect("equal")
    ax.set_title(f"Poloidal CS : {field_name}")

    figname = f"poloidal_CS_{field_name}.png"
    plt.tight_layout()
    plt.savefig(figname, dpi=150)
    plt.close(fig)
    print(f"--> Figure saved: {figname}")
