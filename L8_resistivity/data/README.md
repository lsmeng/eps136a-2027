# Data provenance
calibration.csv is an exact synthetic homogeneous Wenner calibration: rho=100 ohm m,
positive I=0.02 A at A, sink at B, delta_V=V(M)-V(N), a in m. No field observations.
UID-specific Schlumberger voltages are generated locally by lab136a.make_sounding.
The geometry has AB/2 from 1 to 350 m and MN/2=(AB/2)/12, so all four electrodes move.
This is a scaled Schlumberger geometry, not a protocol with fixed MN and overlapping branches.
Noise is independent Gaussian in log apparent resistivity with standard deviation 0.02.
Physics context: course Lec17_resistivity.pdf and Hw6.pdf (26W read-only archive).
The image-series extension is derived in the notebook; no external dataset/download required.
