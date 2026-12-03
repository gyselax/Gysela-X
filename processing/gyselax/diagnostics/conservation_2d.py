"""
Diagnostics of particle conservation in the 2D poloidal plane (R, Z).

Usage:
    python conservation_2d.py -i <input_dir> -ri <rmin> -rf <rmax> -ti <tstart> -tf <tend>
                              [--formats png pdf] [--dpi 300] [--species-labels ions electrons]

The diagnostic time coordinate is detected automatically. In current Gysela
outputs it is commonly named ``time_diag`` (singular).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.ticker import AutoMinorLocator

from gyselax.diagnostics.Field import Field


# Figure widths for journal layouts (inches): single and double column
SINGLE_COLUMN = 3.5
DOUBLE_COLUMN = 7.2


def set_publication_style():
    """Matplotlib settings for publication-quality figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.formatter.use_mathtext": True,
    })


def _absmax(da):
    """Largest absolute finite value (for symmetric colour scales)."""
    value = float(np.nanmax(np.abs(np.asarray(da))))
    return value if value > 0 else 1.0


def _style_rz_axis(axis, R_coord, Z_coord):
    """Equal aspect, labels, light grid lines and tight limits for an (R, Z) map."""
    axis.set_xlabel(r"$R$")
    axis.set_ylabel(r"$Z$")
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlim(float(R_coord.min()), float(R_coord.max()))
    axis.set_ylim(float(Z_coord.min()), float(Z_coord.max()))
    axis.xaxis.set_minor_locator(AutoMinorLocator())
    axis.yaxis.set_minor_locator(AutoMinorLocator())
    axis.grid(True, which="major", linestyle=":", linewidth=0.5, color="k", alpha=0.25)


def _sci_tex(x):
    """Format a number as a mathtext string, e.g. 1\\times10^{-3}."""
    mantissa, exponent = f"{x:.1e}".split("e")
    exponent = int(exponent)
    mantissa = mantissa.rstrip("0").rstrip(".")
    if exponent == 0:
        return mantissa
    if mantissa == "1":
        return rf"10^{{{exponent}}}"
    return rf"{mantissa}\times10^{{{exponent}}}"


def _save(fig, stem, formats, dpi):
    for fmt in formats:
        name = Path(f"{stem}.{fmt}")
        fig.savefig(name, dpi=dpi)
        print(f"Figure saved: {name}")
    plt.close(fig)


def species_label(i, labels):
    if labels is not None and int(i) < len(labels):
        return labels[int(i)]
    return f"species {int(i)}"



def setup_conservation_2d_parser(parser):
    """Add command-line arguments for the conservation diagnostic."""
    parser.add_argument(
        "-i", "--input_dir", default="./", type=str,
        help="Path to the folder containing the NetCDF4 files (default: ./)",
    )
    parser.add_argument(
        "-ri", "--rmin", default=0.05, type=float,
        help="Minimum radial position for analysis (default: 0.05)",
    )
    parser.add_argument(
        "-rf", "--rmax", default=0.95, type=float,
        help="Maximum radial position for analysis (default: 0.95)",
    )
    parser.add_argument(
        "-ti", "--tstart", default=0.0, type=float,
        help="Starting time for analysis (default: first usable diagnostic time)",
    )
    parser.add_argument(
        "-tf", "--tend", default=-1.0, type=float,
        help="End time for analysis (default: last usable diagnostic time)",
    )

    parser.add_argument(
        "--formats", nargs="+", default=["png", "pdf"],
        help="Output formats (default: png pdf)",
    )
    parser.add_argument(
        "--dpi", type=int, default=300,
        help="Resolution of raster outputs (default: 300)",
    )
    parser.add_argument(
        "--species-labels", nargs="+", default=None,
        help="Names of the species in file order, e.g. 'ions electrons' (default: species index)",
    )


# Particle-flux names, current output first, then earlier ones.
# Radial component: Gamma . grad(tor1); poloidal component: Gamma . grad(tor2).
RADIAL_FLUX_NAMES = ("particle_flux_GC_gradtor1", "particle_flux_gradtor1", "flux_rho")
POLOIDAL_FLUX_NAMES = ("particle_flux_GC_gradtor2", "particle_flux_gradtor2", "flux_theta")


def _get_flux(field_diag, names, component):
    """Return the first flux variable of `names` present in the dataset."""
    for name in names:
        if name in field_diag.ds.variables:
            return field_diag[name]
    fluxes = [v for v in field_diag.ds.variables if "flux" in v]
    hint = ""
    if component == "poloidal":
        hint = (
            "\nThe 2D (R, Z) balance needs the poloidal flux Gamma.grad(tor2), "
            "which this run does not save. Either add it to the Gysela-X output, "
            "or use conservation.py: after the poloidal average the poloidal "
            "divergence drops out, so the radial flux alone closes the balance."
        )
    raise KeyError(
        f"No {component} particle flux found: expected one of {names}. "
        f"Flux variables in the dataset: {fluxes or 'none'}.{hint}"
    )


def _find_time_coordinate(field_diag):
    """Return the time coordinate/dimension used by this diagnostic dataset."""
    for name in ("time_diag", "time_diags"):
        if name in field_diag.ds.variables or name in field_diag.ds.dims:
            return name
    # Fall back on any dimension of the density whose name starts with "time".
    for name in field_diag["density"].dims:
        if name.startswith("time"):
            return name
    available = list(field_diag.ds.coords) + list(field_diag.ds.dims)
    raise KeyError(
        "Could not find the diagnostic time coordinate. Expected 'time_diag' "
        "or 'time_diags'. Available coordinates/dimensions: "
        + ", ".join(dict.fromkeys(available))
    )


def _validate_arguments(args):
    if args.rmin >= args.rmax:
        raise ValueError(
            f"Invalid radial interval: rmin ({args.rmin}) must be smaller "
            f"than rmax ({args.rmax})."
        )


def main(args=None):
    if args is None:
        parser = argparse.ArgumentParser(
            description=(
                "Diagnostics for particle evolution, flux and conservation "
                "in the 2D poloidal plane (R, Z)"
            )
        )
        setup_conservation_2d_parser(parser)
        args = parser.parse_args()

    _validate_arguments(args)
    set_publication_style()

    # Read diagnostic data and detect the actual time dimension.
    field_diag = Field(args.input_dir)
    time_dim = _find_time_coordinate(field_diag)
    time = np.asarray(field_diag[time_dim].values)

    if time.size < 2:
        raise ValueError(
            f"At least two diagnostic time points are required; found {time.size}."
        )
    if np.any(np.diff(time) <= 0):
        raise ValueError(
            f"The coordinate '{time_dim}' must be strictly increasing."
        )

    # Keep only the requested radial interval.
    radial_slice = slice(args.rmin, args.rmax)
    R_coord = field_diag["R_coord"].sel(tor1=radial_slice)
    Z_coord = field_diag["Z_coord"].sel(tor1=radial_slice)
    species = field_diag["species"]

    # The first output has no usable flux. The final output can contain flux
    # associated with advection beyond the saved simulation, so omit it when
    # there are at least three time points.
    if args.tstart <= time[0]:
        args.tstart = float(time[1])
    if args.tend == -1.0:
        args.tend = float(time[-2] if time.size >= 3 else time[-1])

    if args.tstart > args.tend:
        raise ValueError(
            f"Empty time interval: tstart={args.tstart} is greater than "
            f"tend={args.tend}."
        )

    # Metric determinant for the block-diagonal/poloidally orthogonal metric
    # expression used by the original diagnostic.
    metric_det = (
        field_diag["CovariantMetricTensor_11"]
        * field_diag["CovariantMetricTensor_22"]
        * field_diag["CovariantMetricTensor_33"]
        - field_diag["CovariantMetricTensor_12"]
        * field_diag["CovariantMetricTensor_21"]
        * field_diag["CovariantMetricTensor_33"]
    )
    metric_det = metric_det.sel(tor1=radial_slice)

    # Avoid tiny negative values caused by floating-point roundoff, but fail
    # clearly if the metric determinant is genuinely negative.
    min_metric_det = float(metric_det.min().compute().item())
    if min_metric_det < -1e-12:
        raise ValueError(
            "The metric determinant is negative "
            f"(minimum value: {min_metric_det}). Check the metric components."
        )
    Jacobian = np.sqrt(metric_det.clip(min=0))

    density_rthetat = field_diag["density"].sel(tor1=radial_slice)
    flux_rho_rthetat = _get_flux(field_diag, RADIAL_FLUX_NAMES, "radial").sel(tor1=radial_slice)
    flux_theta_rthetat = _get_flux(field_diag, POLOIDAL_FLUX_NAMES, "poloidal").sel(tor1=radial_slice)

    density_rthetat = density_rthetat.chunk({time_dim: -1})
    dndt_rthetat = density_rthetat.differentiate(time_dim)
    dndt_rthetat = dndt_rthetat.roll({time_dim: -1}, roll_coords=False)

    # Periodic padding in the poloidal angle for the angular derivative.
    tor2_pad_width = 2
    tor2 = np.asarray(field_diag["tor2"].values)
    if tor2.size <= tor2_pad_width:
        raise ValueError(
            "Not enough tor2 grid points for periodic padding "
            f"(need more than {tor2_pad_width}, found {tor2.size})."
        )

    tor2pad = np.concatenate(
        (
            tor2[-tor2_pad_width:] - 2.0 * np.pi,
            tor2,
            tor2[:tor2_pad_width] + 2.0 * np.pi,
        )
    )

    # Radial and poloidal divergence terms.
    dflux_rhodr_rthetat = (
        (Jacobian * flux_rho_rthetat).differentiate("tor1") / Jacobian
    )

    angular_flux = Jacobian * flux_theta_rthetat
    angular_flux = angular_flux.pad(
        tor2=(tor2_pad_width, tor2_pad_width), mode="wrap"
    ).assign_coords(tor2=tor2pad)
    angular_derivative = angular_flux.differentiate("tor2").isel(
        tor2=slice(tor2_pad_width, -tor2_pad_width)
    )
    dflux_thetadtheta_rthetat = angular_derivative / Jacobian

    divflux_rthetat = dflux_rhodr_rthetat + dflux_thetadtheta_rthetat

    # Time-average the conservation-equation terms over the requested interval.
    time_selection = {time_dim: slice(args.tstart, args.tend)}
    dndt_rtheta = dndt_rthetat.sel(**time_selection).mean(dim=time_dim)
    divflux_rtheta = divflux_rthetat.sel(**time_selection).mean(dim=time_dim)
    bilan_rtheta = dndt_rtheta + divflux_rtheta

    formats = getattr(args, "formats", ["png", "pdf"])
    dpi = getattr(args, "dpi", 300)
    labels = getattr(args, "species_labels", None)
    output_dir = Path(".")

    for i in range(len(species)):
        name = species_label(i, labels).capitalize()
        dndt_species = dndt_rtheta.sel(species=i)
        divflux_species = divflux_rtheta.sel(species=i)
        bilan_species = bilan_rtheta.sel(species=i)

        # ---------------------------------------------------------------
        # Figure 1: time-averaged terms of the balance in the (R, Z) plane.
        # ---------------------------------------------------------------
        shared = max(_absmax(dndt_species), _absmax(divflux_species))
        plots = (
            (dndt_species, r"$\langle \partial_t n \rangle_t$", shared),
            (-divflux_species, r"$-\langle \nabla\cdot\mathbf{\Gamma} \rangle_t$", shared),
            (bilan_species, r"$\langle \partial_t n + \nabla\cdot\mathbf{\Gamma} \rangle_t$",
             _absmax(bilan_species)),
        )

        fig, ax = plt.subplots(1, 3, figsize=(DOUBLE_COLUMN, 2.9), constrained_layout=True,
                               sharey=True)
        for k, (axis, (data, title, vmax)) in enumerate(zip(ax, plots)):
            image = axis.pcolormesh(
                R_coord, Z_coord, data,
                cmap="RdBu_r", norm=colors.Normalize(-vmax, vmax),
                shading="auto", rasterized=True,
            )
            _style_rz_axis(axis, R_coord, Z_coord)
            axis.set_title(f"({'abc'[k]}) {title}", loc="left")
            if k > 0:
                axis.set_ylabel("")
            if k != 0:
                cbar = fig.colorbar(image, ax=axis if k == 2 else ax[:2],
                                    pad=0.02, aspect=25, shrink=0.9)
                cbar.ax.minorticks_on()
                cbar.formatter.set_powerlimits((-2, 3))
                cbar.update_ticks()
        fig.suptitle(
            f"{name}: time average over $t \\in [{args.tstart:.4g},\\,{args.tend:.4g}]$"
        )
        _save(fig, output_dir / f"fig_conservation_2d_species{i}", formats, dpi)

        # ---------------------------------------------------------------
        # Figure 2: flux vector field at the selected final time
        # ---------------------------------------------------------------
        tor1_step = 5
        tor2_step = 5
        radial_indices = slice(None, None, tor1_step)
        angular_indices = slice(None, None, tor2_step)

        flux_rho_sel = flux_rho_rthetat.sel(
            {time_dim: args.tend}, method="nearest"
        ).sel(
            species=i,
            tor1=radial_slice,
        ).isel(tor1=radial_indices, tor2=angular_indices)

        flux_theta_sel = flux_theta_rthetat.sel(
            {time_dim: args.tend}, method="nearest"
        ).sel(
            species=i,
            tor1=radial_slice,
        ).isel(tor1=radial_indices, tor2=angular_indices)

        tor1_grid = flux_rho_sel["tor1"]
        tor2_grid = flux_rho_sel["tor2"]
        tor1_mesh, tor2_mesh = np.meshgrid(
            np.asarray(tor1_grid), np.asarray(tor2_grid), indexing="ij"
        )

        # Convert (rho, theta) flux components to Cartesian (R, Z) components.
        flux_R = (
            flux_rho_sel * np.cos(tor2_mesh)
            - flux_theta_sel * tor1_mesh * np.sin(tor2_mesh)
        )
        flux_Z = (
            flux_rho_sel * np.sin(tor2_mesh)
            + flux_theta_sel * tor1_mesh * np.cos(tor2_mesh)
        )

        divflux_at_tend = divflux_rthetat.sel(
            {time_dim: args.tend}, method="nearest"
        ).sel(species=i)
        t_plot = float(divflux_at_tend[time_dim].values)

        fig, axis = plt.subplots(figsize=(SINGLE_COLUMN + 0.6, 3.3), constrained_layout=True)
        vmax = _absmax(divflux_at_tend)
        background = axis.pcolormesh(
            R_coord, Z_coord, -divflux_at_tend,
            cmap="RdBu_r", norm=colors.Normalize(-vmax, vmax),
            shading="auto", rasterized=True,
        )
        quiv = axis.quiver(
            R_coord.isel(tor1=radial_indices, tor2=angular_indices),
            Z_coord.isel(tor1=radial_indices, tor2=angular_indices),
            flux_R,
            flux_Z,
            width=0.0035, headwidth=3.5, headlength=4, color="k", pivot="mid",
        )
        magnitude = float(np.nanmax(np.hypot(np.asarray(flux_R), np.asarray(flux_Z))))
        if magnitude > 0:
            ref = float(f"{magnitude:.1g}")
            axis.quiverkey(quiv, 0.62, 1.04, ref, rf"$|\mathbf{{\Gamma}}| = {_sci_tex(ref)}$",
                           labelpos="E", coordinates="axes", fontproperties={"size": 7})
        _style_rz_axis(axis, R_coord, Z_coord)
        axis.set_title(f"{name}, $t = {t_plot:.4g}$", loc="left")
        cbar = fig.colorbar(background, ax=axis, pad=0.02, aspect=25)
        cbar.set_label(r"$-\nabla\cdot\mathbf{\Gamma}$")
        cbar.ax.minorticks_on()
        cbar.formatter.set_powerlimits((-2, 3))
        cbar.update_ticks()

        _save(fig, output_dir / f"fig_flux_vector_species{i}", formats, dpi)


if __name__ == "__main__":
    main()