# Data provenance
`gravity_data_2024_Tuesday.csv` is copied byte-for-byte from the course's 26W BruinLearn Lab6 directory (Geology Building, 2024-01-23). The original mean column is rounded and unused. `load_building` keeps all triplicate readings and their timestamps except first visit reading 2, following old Lab6.ipynb; the historical reason for that exclusion is unknown. This is a stated processing choice, not an inferred instrument failure.

G-530 calibration row from Lab6_instructions.pdf appendix: 3100 counts = 3184.60 mGal; factor 1.02782 mGal/count until 3200 counts. All observations lie in this interval. The supplied calibration is an instrument scale, not absolute g.

Building assumptions from the same instructions: floor spacing 3.7 m; five crossed slabs, each 0.3 m thick, density 2700 kg/m³. Crossing a floor changes its pull from upward to downward, giving twice the slab attraction. These finite floors are approximated by infinite slabs.

Per-UID profile is generated locally by lab136a.py with a SHA-256 seed. A fixed-radius sphere is evaluated at each actual station elevation; signed planar free-air/terrain background and independent 0.0005 mGal Gaussian noise are added. The datum background and center x=0 are known. No real field-survey interpretation is claimed. UID is never transmitted.

Source course files remain read-only. No external download is needed in local mode. The instructor must replace DATA_BASE_URL and the demonstration video placeholder before Colab distribution.
