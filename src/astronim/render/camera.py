"""A camera that projects 3D scene positions to 2D screen coordinates.

The physics layer works in 3D scene units (``frame.pos`` is a ``(..., 3)``
array), but manim's 2D mobjects (``Circle``, ``Annulus``, ``VMobject``)
draw in the plane.  A :class:`Camera` holds a viewing direction and
projects 3D positions onto the screen plane, so the same system can be
viewed from any angle.

The default camera looks straight down the ``-z`` axis (the standard
top-down view), which is the identity projection and matches the current
behaviour exactly.
"""

import numpy as np

__all__ = ["Camera"]


def _normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.array([0.0, 0.0, 1.0])


class Camera:
    """Projects 3D scene positions onto the 2D screen plane.

    Parameters
    ----------
    direction : array_like, optional
        The viewing direction (a 3-vector pointing from the camera
        toward the scene).  Defaults to ``(0, 0, -1)`` (looking down
        the ``-z`` axis, the standard top-down view).
    up : array_like, optional
        The up direction of the screen.  Defaults to ``(0, 1, 0)``.

    Attributes
    ----------
    direction : ndarray
        The (normalised) viewing direction.
    up : ndarray
        The (normalised) up direction.
    """

    def __init__(self, direction=(0.0, 0.0, -1.0), up=(0.0, 1.0, 0.0)):
        self.direction = _normalize(np.asarray(direction, dtype=float))
        self.up = _normalize(np.asarray(up, dtype=float))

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
