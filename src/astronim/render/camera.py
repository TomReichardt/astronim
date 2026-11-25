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

__all__ = ["Camera", "DEFAULT_FRAME"]

#: Default manim frame size in scene units (width, height).
DEFAULT_FRAME = (14.222, 8.0)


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
    zoom : float or callable, optional
        Scene units per system unit.  ``1.0`` (default) leaves lengths
        unchanged; larger values magnify.  Pass a callable of the
        animation progress ``s`` to zoom over time (e.g. to keep an
        inspiralling binary the same size on screen).
    pan : array_like or callable, optional
        ``(x, y)`` offset in scene units, applied after zoom.  Defaults
        to no offset.  Pass a callable of the animation progress ``s`` to
        pan over time (e.g. to keep a moving barycentre centred).
    anchor : bool, optional
        If True, keep the system's barycentre at the centre of the screen
        by panning the camera.  This is the natural view for a system
        whose barycentre moves -- e.g. one where a star loses most of its
        mass -- because the bodies then stay put and the camera follows
        the centre of mass instead.  Defaults to False (the origin is
        fixed).  The pan is computed by
        :class:`~astronim.render.view.SystemView`, which is the only
        thing that knows the system.
    ease : float, optional
        Fraction of the animation over which the camera settles on a new
        barycentre when ``anchor`` is True.  ``0`` snaps immediately;
        larger values glide.  Defaults to 0.05.

    Attributes
    ----------
    direction : ndarray
        The (normalised) viewing direction.
    up : ndarray
        The (normalised) up direction.
    zoom : float or callable
        Scene units per system unit, or a callable of ``s``.
    pan : ndarray or callable
        ``(x, y)`` offset in scene units, or a callable of ``s``.
    anchor : bool
        Whether the view should keep the barycentre centred.
    ease : float
        Easing fraction for the anchored pan.
    """

    def __init__(
        self,
        direction=(0.0, 0.0, -1.0),
        up=(0.0, 1.0, 0.0),
        zoom=1.0,
        pan=(0.0, 0.0),
        *,
        anchor: bool = False,
        ease: float = 0.05,
    ):
        self.direction = _normalize(np.asarray(direction, dtype=float))
        self.up = _normalize(np.asarray(up, dtype=float))
        self.zoom = zoom
        self.pan = pan if callable(pan) else np.asarray(pan, dtype=float).reshape(2)
        self.anchor = bool(anchor)
        self.ease = float(ease)

    def zoom_at(self, s):
        """The zoom in effect at animation progress ``s``.

        Parameters
        ----------
        s : float or array_like
            Animation progress.  An array gives one zoom per value, which
            is what a trail needs when the zoom varies over time.

        Returns
        -------
        float or ndarray
            Scene units per system unit.
        """
        if not callable(self.zoom):
            return float(self.zoom)
        s = np.asarray(s, dtype=float)
        return float(self.zoom(float(s))) if s.ndim == 0 else np.asarray(self.zoom(s), dtype=float)

    def pan_at(self, s):
        """The pan in effect at animation progress ``s``.

        Parameters
        ----------
        s : float or array_like
            Animation progress.  An array gives one ``(x, y)`` offset per
            value, which is what a trail needs when the pan varies over
            time.

        Returns
        -------
        ndarray
            ``(2,)`` for scalar ``s``, ``(n, 2)`` for an array.
        """
        if not callable(self.pan):
            return self.pan
        s = np.asarray(s, dtype=float)
        out = self.pan(float(s)) if s.ndim == 0 else self.pan(s)
        return np.asarray(out, dtype=float)

    def project(self, pos):
        """Project 3D positions onto the screen plane.

        The screen plane is perpendicular to ``direction``; the returned
        coordinates are ``(x, y)`` in that plane, with ``y`` along
        ``up``.  For the default top-down camera this is the identity
        (``x``, ``y`` unchanged).

        The ``z`` of the result is the *depth* along the viewing
        direction, kept so that manim can sort mobjects back to front.
        It is the same quantity manim's own ``ThreeDCamera`` produces, so
        a scene rendered with either camera sorts the same way.

        Parameters
        ----------
        pos : array_like
            Shape ``(..., 3)`` scene positions.

        Returns
        -------
        ndarray
            Shape ``(..., 3)`` screen coordinates, with ``z`` the depth.
        """
        pos = np.asarray(pos, dtype=float)
        # Build an orthonormal screen basis: right = forward x up,
        # screen_up = right x forward.
        right = _normalize(np.cross(self.direction, self.up))
        screen_up = _normalize(np.cross(right, self.direction))
        x = pos @ right
        y = pos @ screen_up
        # ``direction`` points from the camera into the scene, so depth
        # along the view is its negation.  manim's ThreeDCamera uses the
        # opposite sign, and matching it keeps z-sorting consistent.
        z = -(pos @ self.direction)
        return np.stack([x, y, z], axis=-1)

    def apply(self, pos, zoom=None, pan=None):
        """Project, zoom and pan 3D positions into screen coordinates.

        Parameters
        ----------
        pos : array_like
            Shape ``(..., 3)`` positions in system units.
        zoom : float or array_like, optional
            Zoom to use instead of ``self.zoom``.  Required when ``zoom``
            is a callable, since only the caller knows the current
            progress.  An array of shape ``pos.shape[:-1]`` applies a
            different zoom per position, which is what a trail needs when
            the zoom varies over time.
        pan : array_like, optional
            ``(2,)`` or ``(..., 2)`` offset to use instead of
            ``self.pan``.  Required when ``pan`` is a callable, for the
            same reason as ``zoom``.

        Returns
        -------
        ndarray
            Shape ``(..., 3)`` screen positions, with ``z`` the depth
            along the viewing direction (so manim can sort back to
            front).

        Raises
        ------
        ValueError
            If ``zoom`` or ``pan`` is a callable and no explicit value is
            given.
        """
        if zoom is None:
            if callable(self.zoom):
                raise ValueError("this camera's zoom is a callable; pass zoom=... (see zoom_at)")
            zoom = self.zoom
        if pan is None:
            if callable(self.pan):
                raise ValueError("this camera's pan is a callable; pass pan=... (see pan_at)")
            pan = self.pan
        zoom = np.asarray(zoom, dtype=float)
        if zoom.ndim > 0:
            zoom = zoom.reshape(zoom.shape + (1,))
        xyz = self.project(pos)
        xy = xyz[..., :2] * zoom + np.asarray(pan, dtype=float)
        return np.concatenate([xy, xyz[..., 2:]], axis=-1)
