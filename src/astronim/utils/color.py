"""Temperature-to-colour convenience helpers.

The real implementation lives in
:func:`astronim.quantities.color.blackbody_rgb`, which is vectorised and
used by :meth:`astronim.quantities.ColorQuantity.blackbody`.  This module
only wraps it for the common "give me a hex string for this temperature"
case, so there is a single source of truth for the physics.
"""

from ..quantities.color import blackbody_rgb

__all__ = ["temperature_to_color"]


def temperature_to_color(temperature: float) -> str:
    """Return an approximate hex colour for a given temperature (Kelvin).

    A thin wrapper around :func:`~astronim.quantities.color.blackbody_rgb`
    for when a hex string is more convenient than an RGB triple.

    Parameters
    ----------
    temperature : float
        Stellar effective temperature in Kelvin.

    Returns
    -------
    str
        A hex colour string (e.g. ``"#9999FF"``).
    """
    r, g, b = blackbody_rgb(temperature)
    return f"#{int(round(r * 255)):02X}{int(round(g * 255)):02X}{int(round(b * 255)):02X}"
