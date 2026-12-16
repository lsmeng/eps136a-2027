# L3 data provenance

Source: read-only course archive Lab2/Data5.zip, member Data5/seismic.segy (749,552,400 bytes). Converted offline with segyio; no student installation required. See provenance.json for source SHA-256, selection and actual sizes.

- survey_headers.npz: all 120,120 trace headers; source/receiver coordinates, signed offset, CDP, shot ID, original coordinate scalar and unit flag. Full-survey coverage only, no amplitudes.
- reflection_subset.npz: original 1500 samples at dt=0.004 s, float32 converted from IBM floats; selected trace headers and original zero-based trace indices. No gain, filtering, decimation, time shifts or normalization. Three complete shots (180, 200, 220), three complete CDPs (245, 265, 285), receiver 3800 m and offset −1012 m over shots 160–240, combined as a union. Other coincident traces may extend the last two gathers beyond that range. Do not infer full-survey fold from this subset.

Coordinate scalar is 1. Signed offset agrees exactly with receiver_x−source_x. All y coordinates are zero. Binary MeasurementSystem=1 and old Lab2 instructions label distances in metres; coordinate-unit header=3 conflicts with those and is preserved as a legacy defect. No geographic interpretation is justified. The exact relation is midpoint_m = 1606 + 12.5*CDP; CDP itself is an index. Raw coordinate fields are retained alongside interpreted metre coordinates. Survey location and land/marine provenance are not documented; do not assert that a real slow event must be ground roll.

The large extracted SEG-Y is deleted after conversion and NPZ read-back validation; original ZIP is untouched. To reconvert, unzip the same source ZIP into L3_reflection/scratch/, then run convert_data.py. Only this offline tool imports segyio.
