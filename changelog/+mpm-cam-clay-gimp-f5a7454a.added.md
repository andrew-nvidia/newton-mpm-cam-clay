Support GIMP integration (`integration_scheme="gimp"`) with the Modified Cam-Clay model in `SolverImplicitMPM`:

  - Each quadrature point of a particle adds its share (overlap volume over particle volume) of the log volume change and plastic compression, and of the rotated stress, elastic deformation and plastic volume ratio; the particle's cap, specific volume and stress follow from these sums once per step.
  - With PIC integration the share is one and results are unchanged.
  - Use GIMP for undrained or volume-constrained problems: with PIC, the particles' own volume can drift from the volume of the material they represent, which lowers the Cam-Clay effective pressure and strength.
