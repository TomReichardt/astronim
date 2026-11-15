"""A camera that projects 3D scene positions to 2D screen coordinates.

The physics layer works in 3D scene units (``frame.pos`` is a ``(..., 3)``
array), but manim's 2D mobjects (``Circle``, ``Annulus``, ``VMobject``)
draw in the plane.  A :class:`Camera` holds a viewing direction, a zoom
and a pan, and turns 3D positions into screen coordinates.

The default camera looks straight down the ``-z`` axis (the standard
top-down view) with ``zoom=1`` and no pan, which is the identity
transform and matches the current behaviour exactly.
"""

import numpy as np

__all__ = ["Camera"]


def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.array([0.0, 0.0, 1.0])


class Camera:
    """Turns 3D positions into 2D screen coordinates.

    The transform is orientation, then zoom, then pan.  All three are
    pure post-hoc operations: they commute with the orbital mechanics, so
    they can be changed at any time (including during an animation)
    without touching the physics.

    Parameters
    ----------
    direction : array_like, optional
        The viewing direction (a 3-vector pointing from the camera
        toward the scene).  Defaults to ``(0, 0, -1)`` (looking down
        the ``-z`` axis, the standard top-down view).
    up : array_like, optional
        The up direction of the screen.  Defaults to ``(0, 1, 0)``.
    zoom : float, optional
        Scene units per system unit.  ``1.0`` (default) leaves lengths
        unchanged; larger values magnify.
    pan : array_like, optional
        ``(x, y)`` offset in scene units, applied after zoom.
        Defaults to no offset.

    Attributes
    ----------
    direction : ndarray
        The (normalised) viewing direction.
    up : ndarray
        The (normalised) up direction.
    zoom : float
        Scene units per system unit.
    pan : ndarray
        ``(x, y)`` offset in scene units.
    """

    def __init__(self, direction=(0.0, 0.0, -1.0), up=(0.0, 1.0, 0.0), zoom: float = 1.0, pan=(0.0, 0.0)):
        self.direction = _normalize(np.asarray(direction, dtype=float))
        self.up = _normalize(np.asarray(up, dtype=float))
        self.zoom = float(zoom)
        self.pan = np.asarray(pan, dtype=float).reshape(2)

    def project(self, pos):
        """Project 3D positions onto the screen plane.

        The screen plane is perpendicular to ``direction``; the returned
        coordinates are ``(x, y)`` in that plane, with ``y`` along
        ``up``.  For the default top-down camera this is the identity
        (``x``, ``y`` unchanged).

        Parameters
        ----------
        pos : array_like
            Shape ``(..., 3)`` scene positions.

        Returns
        -------
        ndarray
            Shape ``(..., 2)`` screen coordinates.
        """
        pos = np.asarray(pos, dtype=float)
        # Build an orthonormal screen basis: right = forward x up,
        # screen_up = right x forward.
        right = _normalize(np.cross(self.direction, self.up))
        screen_up = _normalize(np.cross(right, self.direction))
        x = pos @ right
        y = pos @ screen_up
        return np.stack([x, y], axis=-1)

    def apply(self, pos):
        """Project, zoom and pan 3D positions into screen coordinates.

        Parameters
        ----------
        pos : array_like
            Shape ``(..., 3)`` positions in system units.

        Returns
        -------
        ndarray
            Shape ``(..., 3)`` screen positions, with ``z = 0``.
        """
        xy = self.project(pos) * self.zoom + self.pan
        return np.concatenate([xy, np.zeros(xy.shape[:-1] + (1,))], axis=-1)
