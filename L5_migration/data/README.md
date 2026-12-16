# Legacy teaching data provenance

These are synthetic SU course examples, not field observations. Source: 26W Lab4/Lab4.zip.
Geometry: Lab4_instructions.pdf pp. 3–4 explicitly gives 40 m spacing, 80 traces, and 2000 m/s first-medium speed.
Positions are reconstructed as x=0:40:3160 m, not from the offset header (zero offset is not surface position).
dt and sample count come from SU headers. Constant 2000 m/s migration is an illustrative assumption, not a verified full velocity model.
The original velocity grids are retained only in scratch; they are not substituted for a constant speed or presented as UID truth.
Sparse sampling produces smiles/endpoint artifacts. No gain, filtering, or resampling is applied.

Archive SHA256: `571d4f7426531d04e8de8a67f0dcdac62ccec1c1ab414b1a3bbe94c1e67c3508`

- simple.su: SHA256 `f864b09b30a22255d4296b6286a2d038ba55bc2cf4d53771a32a2b193b2dac07`, byte order >, shape (501, 80), dt=0.004 s.
- spikedata.su: SHA256 `f65251dee78b2bd76ead778d59cddf0fc201c4b748295204030198d9b0a14d77`, byte order >, shape (501, 80), dt=0.004 s.
