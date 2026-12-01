"""Disponibilidad de herramientas por ubicación física, independiente de la cámara."""
from scene_catalog import INTERIORS


def interaction_zone(scene, position, previous='village'):
    if scene in INTERIORS:
        return scene
    x, y, z = position
    margin = .65 if previous == 'workshop' else 0.
    if 16.8-margin <= x <= 35.+margin and -4.5-margin <= z <= 6.8+margin and y < 3.:
        return 'workshop'
    return 'village'


def has_tools(zone):
    return zone == 'workshop' or zone in INTERIORS
