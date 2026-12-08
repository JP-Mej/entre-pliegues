"Distribución del pueblo: dónde está cada cosa."
HOUSES = {'lights': dict(x=-8.0, z=-1.7, width=3.3, height=3.2, color=(0.96, 0.74, 0.34), collider=(1.9, 2.6)), 'mirrors': dict(x=-3.9, z=0.3, width=2.7, height=2.7, color=(0.38, 0.7, 0.72), collider=(1.6, 2.5)), 'garden': dict(x=-12.2, z=0.3, width=2.6, height=2.6, color=(0.91, 0.51, 0.39), collider=(1.6, 2.4))}
HOUSE_ORDER = ('lights', 'mirrors', 'garden')
PAPER_HOUSE_SIGNS = True
HOUSE_SIGNS = {'lights': dict(name='SÓLIDOS', icon='solids'), 'mirrors': dict(name='ESPEJOS', icon='mirror'), 'garden': dict(name='JARDÍN', icon='flower')}
START = (-8.0, 0.13, 6.9)
PLAZA = (-8.0, 3.5)
PLAZA_RADII = (2.9, 2.1)
FOUNTAIN_RADIUS = 1.0
CROSSING = (14.0, 2.4)
MAIN_PATH = ((-5.2, 2.95), (-2.8, 2.45), (2.8, 2.4), CROSSING, (23.6, 2.4))
SIDE_PATHS = (((-10.45, 2.5), (-12.2, 1.25)), ((-8.0, 1.3), (-8.0, -0.75)), ((-5.55, 2.4), (-3.9, 1.25)), ((-8.0, 5.7), (-8.0, 7.7)), ((13.45, 3.05), (11.65, 5.35)), ((16.45, 3.05), (18.15, 5.15)))
EXPLANADE = (23.6, 27.6, 1.4, 3.5)
SIGNS = (((-5.4, 4.8), ('casas', 'castillo', 'museo')), ((15.4, 3.6), ('castillo', 'museo', 'pueblo')))
_TREES = ((-18, 5, 3.8, 'round', 'green'), (-5, -6.8, 3.0, 'pine', 'pine'), (6, 6, 2.8, 'pine', 'autumn'), (3.9, 6.9, 2.9, 'round', 'green'), (22.1, -7.9, 3.8, 'oak', 'autumn'), (31.5, -6.8, 4.6, 'round', 'gold'), (32.8, 1.6, 3.5, 'oak', 'gold'), (32.8, 7.9, 3.4, 'pine', 'autumn'))
TREES = tuple((t[:3] for t in _TREES))
TREE_STYLES = {t[:2]: t[3:] for t in _TREES}
LAMPS = ((-11.2, 3.5, 5.9), (3.6, 3.5, 3.5), (12.75, 3.0, 1.45))
MARKERS = ((6, -6), (15.25, 1.45), (-17.6, -3.2))
CRATES = ((-16, 4.2), (-15, 4.5), (-15.7, 4.4))
FLOWERS = ((-15.8, 0.2, 1.7), (-15.0, 2.7, 1.2), (-17.3, 2.0, 1.0))
WINDMILL = (18.8, 6.7)
SCULPTURE = (29.0, 2.8)
PICNIC = (11.4, 6.6)
MUSEUM = dict(x=25.6, front_z=1.4, width=5.6, depth=4.0, height=4.2)

def house(scene):
    return HOUSES[scene]

def houses_in_order():
    """(escena, datos) en el orden de construcción."""
    return [(scene, HOUSES[scene]) for scene in HOUSE_ORDER]

def house_colliders():
    """Colisionadores de las casas: (x, z, medio ancho, fondo)."""
    return [(h['x'], h['z'], *h['collider']) for _, h in houses_in_order()]
PAPER_FILL_PARQUE = True
PARK_PROPS = dict(kiosk=(31.2, -2.5, -0.4), balloon_cart=(22.5, 6.1, 0.35), flower_beds=((27.9, 6.3, 0.2), (29.8, 6.4, -0.15), (28.9, 7.75, 0.05)), benches=((24.6, 5.0, -0.6), (30.1, 4.1, 0.0), (20.2, -2.7, -2.06), (24.6, -4.1, 2.51), (15.5, 6.8, -1.571)), bushes=((19.45, -4.15, 0.95), (20.25, -4.55, 0.75), (19.2, -3.35, 0.7), (28.1, -5.0, 1.0), (28.8, -4.2, 0.75), (23.4, -5.7, 0.85)), stones=((20.0, -3.85, 0.18), (18.85, -3.95, 0.14)), pots=((32.35, 3.95, 1.25), (33.35, 4.7, 1.05), (31.6, 4.75, 0.9)), bins=((15.45, 7.9),), tree=(25.9, -6.0, 3.6))
VILLAGE_PROPS = (('carreta', -11.0, 7.3, 0.0), ('huerto', -13.5, -5.0, 0.0), ('pozo', -8.6, -6.15, 0.2), ('tendedero', -4.6, -3.95, -0.1), ('carretilla', -13.25, 6.0, 0.0), ('banca', -15.0, 7.15, 2.04), ('maceta', -14.3, 7.6, 0.0, 1.5, 4), ('maceta', -15.8, 6.3, 0.5, 1.4, 1), ('buzon', 7.25, 3.7, 3.1416), ('barril', 8.15, 4.45, 0.0, 1.0, 1), ('barril', 8.72, 4.0, 0.5), ('pacas', 5.3, -1.05, 0.12), ('calabaza', 6.55, -0.45, 0.0, 0.22), ('calabaza', 7.1, -0.95, 1.2, 0.16), ('calabaza', 6.9, -0.05, 0.6, 0.13), ('calabaza', 4.4, -0.35, 2.0, 0.18), ('calabaza', 7.55, -0.3, 0.3, 0.12), ('cerca', 5.6, -2.22, 0.0, 3.0), ('arbusto', 8.55, -1.4, 0.3, 1.0, 0), ('arbusto', 3.9, -1.7, 1.0, 1.0, 1), ('arbusto', 7.75, -2.05, 0.0, 1.0, 1), ('arbol', 7.6, -3.9, 0.0, 2.9))
