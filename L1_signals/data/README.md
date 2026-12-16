# Shared real traces

Extracted without filtering, gain, resampling, or amplitude normalization from the read-only 26W Lab2 `Data1.zip`. `convert_data.py` reproduces the extraction with the L4 minimal SU reader (copied verbatim). `provenance.json` records archive-member SHA256, byte order, original gather dimensions and selected trace indices. Selection is the middle column of each gather.

- seismic: trace 400 (zero based), 601 samples, header dt=4000 microseconds = 0.004 s.
- sonar: trace 292, 3000 samples, header dt=100 microseconds = 0.0001 s.

NPZ contains `trace` (original float32 amplitudes), `time_s`, `dt_s`. Units of amplitude and acquisition/processing history are undocumented. Time intervals are interpreted from SU headers as microseconds, following the legacy format; no independent field calibration is available. No offsets or source strength inferred. Compare relative spectral shapes, not absolute amplitudes or intrinsic earth bandwidth. These are two selected traces, not representative surveys.
