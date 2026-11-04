"""Temperature-to-colour mapping utilities.

This module is the single source of truth for converting a stellar
temperature (in Kelvin) to an approximate visual colour. It is shared by
the data layer (``bodies``) and the presentation layer (``render``) so
the logic is not duplicated.
"""

# Anchor points for the temperature -> colour mapping.
# Each entry is (temperature, (r, g, b)) with r/g/b in 0-255.
# Temperatures are in Kelvin.
_COLOR_ANCHORS = [
    (3500.0, (255, 153, 102)),  # Red
    (5000.0, (255, 204, 153)),  # Orange
    (6000.0, (255, 255, 153)),  # Yellow
    (7500.0, (255, 255, 255)),  # White
    (10000.0, (204, 204, 204)),  # Blue-white
    (30000.0, (153, 153, 255)),  # Blue
]


def temperature_to_color(temperature: float) -> str:
    """Return an approximate hex colour for a given temperature (Kelvin).

    This is a simplified blackbody colour approximation used for
    visualisation. It is not physically exact but gives a sensible
    blue-white-yellow-orange-red progression from hot to cool stars.

    Parameters
    ----------
    temperature : float
        Stellar effective temperature in Kelvin.

    Returns
    -------
    str
        A hex colour string (e.g. ``"#9999FF"``).
    """
    r, g, b = _temperature_to_rgb(temperature)
    return f"#{r:02X}{g:02X}{b:02X}"


def _temperature_to_rgb(temperature: float):
    """Return an ``(r, g, b)`` tuple for a given temperature.

    Linearly interpolates between the discrete colour anchors so that
    colour changes smoothly with temperature rather than jumping between
    bands.

    Parameters
    ----------
    temperature : float
        Stellar effective temperature in Kelvin.

    Returns
    -------
    tuple of int
        ``(r, g, b)`` values in 0-255.
    """
    # Clamp to the anchor range
    if temperature <= _COLOR_ANCHORS[0][0]:
        return _COLOR_ANCHORS[0][1]
    if temperature >= _COLOR_ANCHORS[-1][0]:
        return _COLOR_ANCHORS[-1][1]

    for i in range(len(_COLOR_ANCHORS) - 1):
        t1, c1 = _COLOR_ANCHORS[i]
        t2, c2 = _COLOR_ANCHORS[i + 1]
        if t1 <= temperature <= t2:
            alpha = (temperature - t1) / (t2 - t1)
            return tuple(int(round(c1[j] + alpha * (c2[j] - c1[j]))) for j in range(3))

    return _COLOR_ANCHORS[-1][1]
