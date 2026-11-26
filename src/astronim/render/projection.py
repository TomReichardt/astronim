"""Projecting 3D scene positions onto the screen plane.

The physics layer works in 3D (``frame.pos`` is a ``(..., 3)`` array),
but manim's mobjects draw in the plane.  Something has to turn one into
the other, and this module is that something.

It is deliberately tiny and free of state.  The *orientation* comes from
whatever manim camera the scene is using -- :func:`rotation` reads it off
the camera, so a scene rendered with a ``ThreeDCamera`` and a
``SystemView`` given the same camera agree by construction.  The *zoom*
and *pan* are plain numbers (or callables of the animation progress)
owned by :class:`~astronim.render.view.SystemView`, because they are
about fitting a particular system into a particular frame, not about
where the camera is pointing.
"""

import numpy as np

__all__ = ["rotation", "screen_matrix", "project"]

#: The rotation of a camera that looks straight down ``z``.
IDENTITY = np.eye(3)


def rotation(camera=None):
    """The rotation matrix a manim camera projects with.

    manim's ``ThreeDCamera`` projects a point ``p`` as ``p @ rot.T``, so
    using its matrix directly makes astronim's projection agree with
    manim's exactly -- including the roll that ``gamma`` introduces.  A
    plain 2D ``Camera`` has no rotation at all, which is the identity.

    Parameters
    ----------
    camera : manim.Camera or None
        The scene's camera.  ``None`` means the default top-down view.

    Returns
    -------
    ndarray
        Shape ``(3, 3)`` rotation matrix.
    """
    get = getattr(camera, "get_rotation_matrix", None)
    if get is None:
        return IDENTITY.copy()
    return np.asarray(get(), dtype=float)


def screen_matrix(rot=IDENTITY, zoom=1.0):
    """The linear part of the projection, as a ``(3, 3)`` matrix.

    :func:`project` is affine: a rotation, then a zoom on the screen
    plane, then a pan.  Anything that needs to map a *shape* rather than
    a point -- a ring that should draw as an ellipse under a tilted
    camera, say -- can apply this matrix to the shape's control points
    and get the same answer as projecting each point.

    Parameters
    ----------
    rot : array_like, optional
        Shape ``(3, 3)`` rotation matrix, as returned by
        :func:`rotation`.
    zoom : float, optional
        Scene units per system unit.

    Returns
    -------
    ndarray
        Shape ``(3, 3)`` matrix ``M`` with ``project(p) == p @ M.T``
        (ignoring the pan).
    """
    scale = np.diag([zoom, zoom, 1.0])
    return scale @ np.asarray(rot, dtype=float)


def project(points, rot=IDENTITY, zoom=1.0, pan=(0.0, 0.0)):
    """Project 3D points onto the screen plane, then zoom and pan.

    The result keeps the depth along the viewing axis as its ``z``, so
    manim can sort mobjects back to front.  The zoom and pan act on the
    screen plane only, so they leave the depth alone.

    Parameters
    ----------
    points : array_like
        Shape ``(..., 3)`` positions in scene units.
    rot : array_like, optional
        Shape ``(3, 3)`` rotation matrix, as returned by
        :func:`rotation`.  Defaults to the identity, which is the
        top-down view.
    zoom : float or array_like, optional
        Scene units per system unit.  An array of shape
        ``points.shape[:-1]`` applies a different zoom per point, which
        is what a trail needs when the zoom varies over time.
    pan : array_like, optional
        ``(2,)`` or ``(..., 2)`` offset in scene units, applied after
        the zoom.

    Returns
    -------
    ndarray
        Shape ``(..., 3)`` screen positions, with ``z`` the depth.
    """
    points = np.asarray(points, dtype=float)
    rotated = points @ np.asarray(rot, dtype=float).T
    zoom = np.asarray(zoom, dtype=float)
    if zoom.ndim > 0:
        zoom = zoom.reshape(zoom.shape + (1,))
    xy = rotated[..., :2] * zoom + np.asarray(pan, dtype=float)
    return np.concatenate([xy, rotated[..., 2:]], axis=-1)
