# Legacy data provenance

Read-only source: `/Volumes/X10/teaching/EPS136A/bruinlearn_26W/files/Lab3/Simple_SU_Activities-20250204T063609Z-001.zip`.
Extracted only into this prototype's `scratch/Simple_SU_Activities/`; conversion: `convert_data.py` and `lab136a.read_su`.

All arrays use `(time, trace)` order. Original samples are float32, big-endian SU, dt=4000 microseconds; NPZ stores dt in seconds and time_s includes delrt=4 milliseconds. Float32 samples are preserved without amplitude normalization.

- `oz8w.npz`: the windowed oz8 shot used in Activity02/03 (bandpass / f-k). **Actual offset/sx/gx headers are all zero.** The legacy scripts' comments and explicit dx parameter give 25 m trace spacing and offsets 25..1775 m; offsets_m is reconstructed from that documentation, not read from headers. This geometry is a teaching assumption. Raw offsets remain in original_offset.
- `oz14h4.npz`: prepared oz14 gather used in Activity01. Header offsets decrease 11030..690; scripts explicitly label feet. Sorted in increasing offset and converted with 0.3048 m/ft (dx=67.056 m). Sample columns are reordered together with offsets.
- `oz8.npz` and `oz14.npz`: original shots also retained, with zero offsets and zero coordinates. No trustworthy absolute geometry is invented; offsets_m is empty, dx_m is NaN, and trace_index is the proper horizontal axis. The notebook uses the documented prepared/windowed versions above.

`provenance.json` records input SU SHA256 checksums, shape, original units, and any documented/reconstructed geometry. These are instructional legacy data, not a new acquisition survey. All four NPZs together are under 5 MB. Synthetic CMPs are generated locally per UID, not stored here.
