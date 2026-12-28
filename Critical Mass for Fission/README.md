# Critical Mass of U-235: a Toy Monte Carlo

A homework project that estimates the critical mass of a U-235 sphere by following individual neutrons through it. It is meant to illustrate Monte Carlo methods, not to give accurate nuclear data.

The assumptions, algorithm and results are written up in Nuclear_HW_2.pdf.

## Method

- Start 100 neutrons at the centre of the sphere, half with thermal and half with epithermal energies.
- For each neutron, draw a path length for fission, elastic scattering, inelastic scattering and absorption, $x = -\ln(u)/(n\sigma)$ with $u$ uniform on (0, 1). The shortest one decides what happens.
- Move the neutron. Fission produces 2 or 3 fast neutrons for the next generation, absorption ends the history, and scattering continues it.
- Cap each generation at 100 neutrons and follow up to 30 generations.
- Estimate $k_{eff}$ as the mean ratio of successive generation sizes over 500 runs.

Random sampling is used for the path lengths (inverse transform), the energy spectra (Maxwell-Boltzmann, 1/E and Watt), the scattering directions, the number of fission neutrons and reflection at the surface. Cross sections are interpolated from ENDF data.

## Known limitations

- Elastic scattering angles are measured from a fixed z-axis, not from the neutron's incoming direction, so fast neutrons drift towards +z.
- The "reflector" does not turn neutrons around. A reflected neutron stays outside the sphere and continues its random walk from there.
- Neutrons lose no energy in elastic collisions, and inelastic scattering uses a simplified spectrum.
- The fission multiplicity is 2 or 3 with equal probability, independent of energy.
- U-238 is ignored: lower enrichment only reduces the U-235 number density.
