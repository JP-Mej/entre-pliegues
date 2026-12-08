"Disponibilidad de herramientas por ubicación física, independiente de la cámara."
from salas.scene_catalog import INTERIORS


def interaction_zone(scene, position, previous='village'):
    return scene if scene in INTERIORS else 'village'


def has_tools(zone):
    return zone in INTERIORS and zone != 'castle'
