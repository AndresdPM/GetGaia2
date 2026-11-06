"""
Milky Way globular clusters (Harris 1996, 2010 edition), with Simbad
resolvable names, for the validation run against Vasiliev & Baumgardt (2021).

Entries are ``(name, overrides)``. Clusters in the bulge and the inner disk
(|b| < 5 deg, heavy extinction and crowding) are listed but flagged with
``bulge=True`` so that they can be excluded with ``--exclude-bulge``.
Most clusters are compact: the default search radius (twice the Simbad
diameter) and cone (three times the search radius) are adequate; a few
extended or nearby ones get explicit radii.
"""

GLOBULAR_CLUSTERS = [
    ("NGC 104", dict(search_radius=1.0, field_radius=2.5)),      # 47 Tuc
    ("NGC 288", {}), ("NGC 362", {}), ("NGC 1261", {}), ("Pal 1", {}), ("AM 1", {}),
    ("Eridanus Cluster", {}), ("Pal 2", {}), ("NGC 1851", {}), ("NGC 1904", {}), ("NGC 2298", {}),
    ("NGC 2419", {}), ("Pyxis Cluster", {}), ("NGC 2808", {}), ("E 3", {}), ("Pal 3", {}), ("NGC 3201", {}),
    ("Pal 4", {}), ("Crater Cluster", {}), ("NGC 4147", {}), ("NGC 4372", {}), ("Rup 106", {}),
    ("NGC 4590", {}), ("NGC 4833", {}), ("NGC 5024", {}), ("NGC 5053", {}),
    ("NGC 5139", dict(search_radius=1.0, field_radius=2.5)),     # omega Cen
    ("NGC 5272", {}), ("NGC 5286", {}), ("AM 4", {}), ("NGC 5466", {}), ("NGC 5634", {}), ("NGC 5694", {}),
    ("IC 4499", {}), ("NGC 5824", {}), ("Pal 5", {}), ("NGC 5897", {}), ("NGC 5904", {}),
    ("NGC 5927", {}), ("NGC 5946", dict(bulge=True)), ("Cl VDBH 176", dict(bulge=True)), ("NGC 5986", {}),
    ("Lynga 7", dict(bulge=True)), ("Pal 14", {}), ("NGC 6093", {}), ("NGC 6101", {}), ("NGC 6121", {}),
    ("NGC 6139", dict(bulge=True)), ("Terzan 3", dict(bulge=True)), ("NGC 6144", {}), ("NGC 6171", {}),
    ("ESO 452-SC11", dict(bulge=True)), ("NGC 6205", {}), ("NGC 6229", {}), ("NGC 6218", {}),
    ("FSR 1735", dict(bulge=True, no_simbad=True, ra=253.044, dec=-47.058)), ("NGC 6235", {}), ("NGC 6254", {}), ("NGC 6256", dict(bulge=True)),
    ("Pal 15", {}), ("NGC 6266", {}), ("NGC 6273", {}), ("NGC 6284", {}), ("NGC 6287", {}),
    ("NGC 6293", dict(bulge=True)), ("NGC 6304", dict(bulge=True)), ("NGC 6316", dict(bulge=True)),
    ("NGC 6341", {}), ("NGC 6325", dict(bulge=True)), ("NGC 6333", {}), ("NGC 6342", dict(bulge=True)),
    ("NGC 6356", dict(bulge=True)), ("NGC 6355", dict(bulge=True)), ("NGC 6352", {}), ("IC 1257", {}),
    ("Terzan 2", dict(bulge=True)), ("NGC 6366", {}), ("Terzan 4", dict(bulge=True)), ("Haute-Provence 1", dict(bulge=True)),
    ("NGC 6362", {}), ("Liller 1", dict(bulge=True)), ("NGC 6380", dict(bulge=True)), ("Terzan 1", dict(bulge=True)),
    ("Ton 2", dict(bulge=True)), ("NGC 6388", {}), ("NGC 6402", {}), ("NGC 6401", dict(bulge=True)),
    ("NGC 6397", dict(search_radius=0.6, field_radius=1.5)), ("Pal 6", dict(bulge=True)), ("NGC 6426", {}),
    ("Djorg 1", dict(bulge=True)), ("Terzan 5", dict(bulge=True)), ("NGC 6440", dict(bulge=True)),
    ("NGC 6441", dict(bulge=True)), ("Terzan 6", dict(bulge=True)), ("NGC 6453", dict(bulge=True)),
    ("UKS 1", dict(bulge=True)), ("NGC 6496", {}), ("Terzan 9", dict(bulge=True)), ("Djorg 2", dict(bulge=True)),
    ("NGC 6517", dict(bulge=True)), ("Terzan 10", dict(bulge=True)), ("NGC 6522", dict(bulge=True)),
    ("NGC 6535", {}), ("NGC 6528", dict(bulge=True)), ("NGC 6539", dict(bulge=True)), ("NGC 6540", dict(bulge=True)),
    ("NGC 6544", dict(bulge=True)), ("NGC 6541", {}), ("ESO 280-SC06", {}), ("NGC 6553", dict(bulge=True)),
    ("NGC 6558", dict(bulge=True)), ("IC 1276", dict(bulge=True)), ("Terzan 12", dict(bulge=True)),
    ("NGC 6569", dict(bulge=True)), ("Cl VDBH 261", dict(bulge=True)), ("NGC 6584", {}), ("NGC 6624", dict(bulge=True)),
    ("NGC 6626", dict(bulge=True)), ("NGC 6638", dict(bulge=True)), ("NGC 6637", dict(bulge=True)),
    ("NGC 6642", dict(bulge=True)), ("NGC 6652", {}), ("NGC 6656", dict(search_radius=0.6, field_radius=1.5)),
    ("Pal 8", dict(bulge=True)), ("NGC 6681", {}), ("NGC 6712", dict(bulge=True)), ("NGC 6715", {}),
    ("NGC 6717", {}), ("NGC 6723", {}), ("NGC 6749", dict(bulge=True)), ("NGC 6752", {}), ("NGC 6760", dict(bulge=True)),
    ("NGC 6779", {}), ("Terzan 7", {}), ("Pal 10", dict(bulge=True)), ("Arp 2", {}), ("NGC 6809", {}),
    ("Terzan 8", {}), ("Pal 11", {}), ("NGC 6838", {}), ("NGC 6864", {}), ("NGC 6934", {}), ("NGC 6981", {}),
    ("NGC 7006", {}), ("NGC 7078", {}), ("NGC 7089", {}), ("NGC 7099", {}), ("Pal 12", {}), ("Pal 13", {}),
    ("NGC 7492", {}),
]
