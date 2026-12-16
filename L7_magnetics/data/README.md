# San Andreas survey provenance

Source: course Lab7/Lab7.zip, member Lab7/MAGDATA4.txt.
SHA256 of source member: d8afa009dfb2839c5b32b96c201488a729a81717e5365f881325447b80be4c6f.
925 rows; original row order retained. Columns 1, 2, 4 become latitude_deg,
longitude_deg, field_nt. Original columns 3 and 5 are unused and their units are not assumed.
Route 0: original rows 0–673 (northward); route 1: rows 674 onward (southward),
following the supplied Lab7 task, not inferred from a new time series.

Local equirectangular coordinates use minimum latitude/longitude as reference,
Earth radius 6371000 m. Projection is 27 degrees clockwise from geographic north,
matching the legacy vector [sin(27), cos(27)]. Its old prose saying “0=E/W”
contradicts that vector; this lab explicitly adopts the vector convention.
I=59 degrees is the old lab's fixed teaching value, not a current field lookup.
Beta=90 degrees is a fixed shape assumption; geographic projection and magnetic
model coordinates are approximate, not a measured declination correction.

No independent fault trace, pipe plan, sensor height, diurnal correction, or regional
field correction accompanies this file. The two routes are kept separate. Fitted
centers are candidate anomaly sources, not verified fault locations. Model strength
units are defined by the displayed equations; old arbitrary intensity units are not reused.
The original checkpoint solution and formula images are never distributed.
