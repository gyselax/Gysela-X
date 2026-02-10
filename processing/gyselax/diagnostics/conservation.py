from Field import Field
import argparse
import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    # Read the arguments of the python program
    parser = argparse.ArgumentParser(description="Conservation Diagnostics")
    parser.add_argument(
        "--path",
        required=True,
        type=str,
        help="Path to the directory containing the simulation's results.",
    )
    parser.add_argument(
        "-rmin",
        required=False,
        type=float,
        help="Minimum radial position for analysis.",
        default=0.05,
    )
    parser.add_argument(
        "-rmax",
        required=False,
        type=float,
        help="Maximum radial position for analysis.",
        default=0.95,
    )
    parser.add_argument(
        "-tstart",
        required=False,
        type=float,
        help="Starting time for analysis.",
        default=0.,
    )
    parser.add_argument(
        "-tend",
        required=False,
        type=float,
        help="End time for analysis.",
        default=-1.,
    )
    args = parser.parse_args()

    # Read the data file
    field_diag = Field(args.path)
    tor1 = field_diag['tor1']
    time = field_diag['time_diags']
    species = field_diag['species']

    if args.tstart <= time[0]:
        args.tstart = time[1]
    if args.tend == -1.:
        args.tend = time[-2]

    density_rt = np.mean(field_diag['density'], axis=3)  # poloidal average of the density
    flux_rt = np.mean(field_diag['flux'], axis=3)  # poloidal average of the flux

    # Compute terms in conservation equation
    dndt_rt = density_rt.chunk({'time_diags': -1}).differentiate('time_diags')
    dndt_rt = dndt_rt.roll(time_diags=-1)  # correct for gradient shifting

    dfluxdr_rt = flux_rt.differentiate('tor1')

    # Time-averaged terms
    dndt_r = np.mean(dndt_rt.sel(time_diags=slice(args.tstart, args.tend)), axis=0)
    dfluxdr_r = np.mean(dfluxdr_rt.sel(time_diags=slice(args.tstart, args.tend)), axis=0)

    # Plotting of the evolution of the terms in the conservation equation
    for i in range(len(species)):
      im = []
      fig, ax = plt.subplots(1, 2, sharey=True)
      
      dndt_rt_sel = dndt_rt.sel(time_diags=slice(args.tstart, args.tend), species=i, tor1=slice(args.rmin, args.rmax))
      dfluxdr_rt_sel = dfluxdr_rt.sel(time_diags=slice(args.tstart, args.tend), species=i, tor1=slice(args.rmin, args.rmax))

      vabsmax = np.max([np.abs(dndt_rt_sel).max(), np.abs(dfluxdr_rt_sel).max()])

      im.append(ax[0].pcolormesh(tor1.sel(tor1=slice(args.rmin, args.rmax)),
                       time.sel(time_diags=slice(args.tstart, args.tend)),
                       dndt_rt_sel,
                       cmap='RdBu', vmin=-vabsmax, vmax=vabsmax))
      ax[0].set_xlabel('$r$')
      ax[0].set_ylabel('time')
      ax[0].set_title(r'$\partial_t <n>_\theta$')

      im.append(ax[1].pcolormesh(tor1.sel(tor1=slice(args.rmin, args.rmax)),
                       time.sel(time_diags=slice(args.tstart, args.tend)),
                       -dfluxdr_rt_sel,
                       cmap='RdBu', vmin=-vabsmax, vmax=vabsmax))
      ax[1].set_xlabel('$r$')
      ax[1].set_title(r'$-\partial_r <\Gamma>_\theta$')

      fig.suptitle('Species ' + str(i))

      # Adjust layout
      plt.tight_layout()
      fig.colorbar(im[0], ax=ax, orientation='vertical')
      fig_name = "fig_conservation_terms_species" + str(i) + ".png"
      fig.savefig(fig_name)
      print("Figure saved: " + fig_name)

    # Plotting of the time-averaged terms in the conservation equation
    for i in range(len(species)):
      fig, ax = plt.subplots(1, 1)
      ax.plot(tor1.sel(tor1=slice(args.rmin, args.rmax)), dndt_r.sel(species=i, tor1=slice(args.rmin, args.rmax)), label=r'$\partial_t <n>_\theta$')
      ax.plot(tor1.sel(tor1=slice(args.rmin, args.rmax)), -dfluxdr_r.sel(species=i, tor1=slice(args.rmin, args.rmax)), label=r'$-\partial_\rho <\Gamma>_\theta$')
      ax.plot(tor1.sel(tor1=slice(args.rmin, args.rmax)), dndt_r.sel(species=i, tor1=slice(args.rmin, args.rmax))+dfluxdr_r.sel(species=i, tor1=slice(args.rmin, args.rmax)), label=r'$\partial_t <n>_\theta + \partial_\rho <\Gamma>_\theta$')
      ax.set_xlabel('$r$')
      ax.legend()
      ax.set_title('Species ' + str(i))

      # Adjust layout
      plt.tight_layout()
      fig_name = "fig_conservation_time_averaged_species" + str(i) + ".png"
      fig.savefig(fig_name)
      print("Figure saved: " + fig_name)