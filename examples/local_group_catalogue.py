"""
Known Local Group galaxies within 850 kpc of the Sun.

Distances (kpc) from McConnachie (2012, updated 2021 compilation), Pace
(2024, Local Volume Database) and the discovery papers. Names are Simbad
resolvable. Entries far beyond the Milky Way halo (M31 and its satellites,
isolated dwarfs) have few or no stars bright enough for Gaia, but are kept
for completeness. ``overrides`` adjust the pipeline for very extended or
very crowded systems (search/field radius in deg, magnitude limit).
"""

# (name, distance_kpc, overrides). Objects missing from Simbad are given
# explicit coordinates (no_simbad=True; discovery papers). Leo Minor I and
# Virgo II take theirs, and their distances, from the Local Volume Database
# (Cerny et al. 2023, ApJ 953, 1). Bootes VI and Draco III are the two
# candidate dwarf galaxies found in UNIONS by Smith et al. (2026,
# arXiv:2611.34775): positions, distances and proper motions from their
# Table 2. The other two systems of that work, UNIONS 2 and UNIONS 3, are
# not classified as galaxies and are left out.
# pmra/pmdec overrides (mas/yr) are
# literature values used when Simbad has none: MV20 = McConnachie & Venn
# (2020), Pace+22 = Pace, Erkal & Li (2022), Smith+26 = Smith et al. (2026);
# zero for distant systems.
LOCAL_GROUP = [
    # --- Milky Way satellites: Magellanic Clouds and Sagittarius -------
    ("LMC", 50, dict(search_radius=4.0, field_radius=6.0, max_gmag=18.5)),
    ("SMC", 64, dict(search_radius=2.5, field_radius=4.0, max_gmag=18.5)),
    ("Sagittarius dSph", 26, dict(search_radius=2.0, field_radius=3.5, max_gmag=19.0)),
    # --- Classical dwarf spheroidals -----------------------------------
    ("Sculptor dSph", 86, {}),
    ("Fornax dSph", 147, {}),
    ("Carina dSph", 105, {}),
    ("Sextans dSph", 86, {}),
    ("Leo I dSph", 254, {}),
    ("Leo II dSph", 233, {}),
    ("Draco dSph", 76, {}),
    ("Ursa Minor dSph", 76, {}),
    # --- Ultra-faint and faint Milky Way satellites ---------------------
    ("Bootes I", 66, {}),
    ("Bootes II", 42, {}),
    ("Bootes III", 47, {}),
    ("Bootes IV", 209, {}),
    ("Bootes V", 100, {}),
    ("Bootes VI", 110, dict(no_simbad=True, ra=235.912, dec=40.002, pmra=-0.3, pmdec=-0.1)),          # Smith+26
    ("Canes Venatici I", 218, dict(no_simbad=True, ra=202.0146, dec=33.5559, search_radius=0.4, pmra=-0.10, pmdec=-0.13)),            # MV20,
    ("Canes Venatici II", 160, dict(no_simbad=True, ra=194.2927, dec=34.3226, pmra=-0.11, pmdec=-0.37)),          # MV20,
    ("NAME Coma Dwarf Galaxy", 44, dict(pmra=0.47, pmdec=-1.72)),  # MV20,
    ("NAME Hercules Dwarf Galaxy", 132, dict(pmra=-0.03, pmdec=-0.36)),  # MV20,
    ("Leo IV", 154, {}),
    ("Leo V", 178, {}),
    ("Leo T", 417, {}),
        ("Leo VI", 111, {}),
    ("Leo Minor I", 82, dict(no_simbad=True, ra=164.261, dec=28.875)),
    ("Segue 1", 23, {}),
    ("Segue 2", 35, {}),
    ("Ursa Major I", 97, {}),
    ("Ursa Major II", 32, dict(no_simbad=True, ra=132.875, dec=63.13, search_radius=0.6, pmra=1.73, pmdec=-1.88)),               # MV20,
    ("Ursa Major III", 10, {}),
    ("Willman 1", 38, {}),
    ("Pisces II", 183, {}),
    ("Hydrus I", 28, {}),
    ("Horologium I", 79, {}),
    ("Horologium II", 78, {}),
    ("Reticulum II", 30, {}),
    ("Reticulum III", 92, {}),
    ("Eridanus II", 366, {}),
    ("Eridanus IV", 77, {}),
    ("Tucana II", 58, {}),
    ("Tucana III", 25, {}),
    ("Tucana IV", 48, {}),
    ("Tucana V", 55, dict(pmra=-0.19, pmdec=-1.18)),                  # Pace+22,
    ("Grus I", 120, {}),
    ("Grus II", 53, {}),
    ("Phoenix II", 84, {}),
    ("NAME Pic I", 114, {}),
    ("Pictor II", 45, {}),
    ("Columba I", 183, {}),
    ("Carina II", 36, dict(no_simbad=True, ra=114.1066, dec=-57.9991, pmra=1.80, pmdec=0.15)),                 # Pace+22,
    ("Carina III", 28, dict(no_simbad=True, ra=114.6298, dec=-57.8997, search_radius=0.3, pmra=3.13, pmdec=1.35)),                # Pace+22,
    ("Crater II", 118, dict(no_simbad=True, ra=177.310, dec=-18.413, search_radius=1.0, pmra=-0.07, pmdec=-0.11)),           # MV20,
    ("Aquarius II", 108, dict(pmra=-0.25, pmdec=0.52)),             # MV20,
    ("Aquarius III", 85, {}),
    ("Draco II", 20, {}),
    ("Draco III", 130, dict(no_simbad=True, ra=280.267, dec=75.678, pmra=-0.1, pmdec=0.29)),          # Smith+26
    ("Sagittarius II", 70, {}),
    ("Triangulum II", 30, {}),
    ("Cetus II", 30, {}),
    ("Cetus III", 251, dict(no_simbad=True, ra=31.331, dec=-4.270)),
    ("Virgo I", 87, dict(no_simbad=True, ra=180.038, dec=-0.681)),
    ("Virgo II", 72, dict(no_simbad=True, ra=225.059, dec=5.909)),
        ("Pegasus III", 215, {}),
    ("Pegasus IV", 90, {}),
    ("Hydra II", 134, {}),
    ("Antlia II", 132, dict(no_simbad=True, ra=143.8868, dec=-36.7673, search_radius=1.5, field_radius=3.0, pmra=-0.10, pmdec=0.13)),            # MV20,
    ("Centaurus I", 116, {}),
    ("Sextans II", 126, {}),
    ("DELVE 2", 71, {}),
    ("Indus II", 214, {}),
    # --- Isolated Local Group dwarfs within 850 kpc ---------------------
    ("NAME Phoenix Dwarf Galaxy", 415, dict(pmra=0.08, pmdec=-0.05)),  # MV20,
    ("NGC 6822", 490, dict(pmra=0.0, pmdec=0.0)),
    ("IC 1613", 720, dict(pmra=0.0, pmdec=0.0)),
    ("NAME Cetus Dwarf Galaxy", 755, dict(pmra=0.0, pmdec=0.0)),
    ("Leo A", 800, dict(pmra=0.0, pmdec=0.0)),
    ("IC 10", 794, dict(pmra=0.0, pmdec=0.0)),
    ("LGS 3", 769, dict(pmra=0.0, pmdec=0.0)),
    ("Pegasus V", 692, dict(pmra=0.0, pmdec=0.0)),
    # --- M31, M33 and the M31 satellites -------------------------------
    ("M 31", 785, dict(search_radius=1.5, field_radius=3.0)),
    ("M 33", 840, dict(search_radius=1.0, field_radius=2.5)),
    ("M 32", 805, dict(pmra=0.0, pmdec=0.0)),
    ("NGC 205", 824, dict(pmra=0.0, pmdec=0.0)),
    ("NGC 147", 675, dict(pmra=0.0, pmdec=0.0)),
    ("NGC 185", 617, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda I", 745, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda II", 652, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda III", 748, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda V", 773, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda VI", 783, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda VII", 762, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda IX", 766, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda X", 701, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XI", 763, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XIII", 760, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XIV", 793, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XV", 770, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XVI", 525, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XVII", 727, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XX", 802, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXI", 827, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXIII", 748, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXIV", 600, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXV", 813, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXVI", 762, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXVII", 828, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXVIII", 661, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXIX", 731, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXX", 681, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXXI", 756, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXXII", 772, dict(pmra=0.0, pmdec=0.0)),
    ("Andromeda XXXIII", 640, dict(pmra=0.0, pmdec=0.0)),
]
