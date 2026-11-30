"""The evaluated state of a system: one instant, or many at once.

A :class:`Frame` is what :meth:`~astronim.systems.base.System.evaluate`
returns and the only thing an artist ever reads.  It is a plain data
object -- no physics, no manim -- holding the parallel dicts that
evaluation fills in, plus the two lookups an artist actually wants:

* :meth:`Frame.get_node_state` -- position, active mask, radius and
  properties of one node, already converted to scene units.
* :meth:`Frame.get_event_state` -- whether one event is happening, and
  its properties.

Both accept a node (or event) *or* its name, so an artist can hold
either.  Keeping the lookups here rather than on ``System`` means an
artist never needs the tree: it is handed a frame and nothing else.

The frame also carries the scalar conveniences :attr:`Frame.progress`
and :attr:`Frame.now`, because artists always receive a frame evaluated
at a single progress value even though the underlying arrays may hold
many.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..bodies import Body

if TYPE_CHECKING:
    from .base import System

__all__ = ["EventState", "NodeState", "Frame"]


@dataclass(frozen=True)
class EventState:
    """Everything a frame knows about one event.

    Attributes
    ----------
    name : str
        The event's unique name.
    active : bool
        Whether the event is happening at this frame's time.
    props : dict or None
        Extra properties the event exposes, if any.
    """

    name: str
    active: bool
    props: dict | None = None


@dataclass(frozen=True)
class NodeState:
    """Everything a frame knows about one node.

    A :class:`Frame` stores its data as parallel dicts keyed by node,
    which is efficient to build but awkward to read: an artist that
    already holds the node would have to look it up four times.  This
    bundles those lookups into one object, so an artist can write
    ``frame.get_node_state(node).pos`` instead of ``frame.pos[node]``.

    Attributes
    ----------
    name : str
        The node's unique name.
    pos : ndarray
        ``(..., 3)`` position, in scene units -- the frame's ``scale``
        has already been applied, so an artist can place a mobject at it
        directly.
    active : bool or ndarray
        False for nodes in an inactive ``Switch`` stage.
    radius : float or ndarray or None
        Radius in scene units, for bodies only.
    props : dict or None
        Body properties (``color``, ``opacity``, ...), for bodies only.
    """

    name: str
    pos: np.ndarray
    active: object
    radius: object = None
    props: dict | None = None


@dataclass
class Frame:
    """The system at one progress value (or an array of them).

    Attributes
    ----------
    system : System
        The system that produced this frame.
    s : ndarray
        Animation progress value(s) that were evaluated.  A scalar for
        the frames artists receive; an array only when many progress
        values are evaluated at once (see :func:`~astronim.render.sample_path`).
    t : ndarray
        Simulation time(s) corresponding to ``s``.
    pos : dict
        Node -> ``(..., 3)`` position (bodies, groups' barycentres,
        switches).  In physical units, except that the semi-major axis is
        log-compressed when the system was built with ``log=True``.
    active : dict
        Node -> ``(...)`` bool; False for nodes in an inactive Switch stage.
    radius : dict
        Body -> ``(...)`` radius, always in physical units (mapping radii
        to scene units is the render layer's job).
    props : dict
        Body -> ``{name: value}``; ``'color'`` is ``(..., 3)`` RGB, the
        rest scalar.
    scale : float
        Scene units per system unit.  A frame straight from
        :meth:`System.evaluate` carries ``1.0`` -- the system is purely
        physical.  :class:`~astronim.render.view.SystemView` sets this to
        its own :attr:`~astronim.render.view.SystemView.unit` before
        handing the frame to the artists, so they can convert their
        geometry with :meth:`to_scene`.
    """

    system: "System"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    active: dict
    radius: dict
    props: dict
    scale: float = 1.0

    def get_node_state(self, ref) -> NodeState:
        """Everything this frame knows about one node.

        ``ref`` may be a node or its name, so an artist can hold either.
        This is the one lookup an artist needs::

            st = frame.get_node_state(self.body)
            st.pos, st.active, st.radius, st.props

        Parameters
        ----------
        ref : str or Node
            The node to look up.

        Returns
        -------
        NodeState
            Its position, active mask, radius and properties.
        """
        node = self.system.resolve(ref)
        radius = self.radius.get(node)
        return NodeState(
            name=node.name,
            pos=np.asarray(self.pos[node], dtype=float) * self.scale,
            active=self.active[node],
            radius=None if radius is None else np.asarray(radius, dtype=float) * self.scale,
            props=self.props.get(node),
        )

    def get_event_state(self, ref) -> EventState:
        """Everything this frame knows about one event.

        Parameters
        ----------
        ref : str or Event
            The event to look up.

        Returns
        -------
        EventState
            Its active status and properties.
        """
        event = self.system.resolve(ref)
        return EventState(
            name=event.name,
            active=bool(event.active_at(self.now)),
            props=self.props.get(event),
        )

    @property
    def progress(self) -> float:
        """Animation progress as a scalar.

        Artists always receive a frame evaluated at one progress value,
        so this is the plain number they want; ``s`` stays an array for
        the batch callers.
        """
        return float(np.asarray(self.s).reshape(-1)[0])

    @property
    def now(self) -> float:
        """Simulation time as a scalar.

        The scalar counterpart of ``t``, for the same reason as
        :attr:`progress`.
        """
        return float(np.asarray(self.t).reshape(-1)[0])

    def to_scene(self, points):
        """Convert system-unit positions to scene units.

        An artist that draws something the frame does not already contain
        (an orbit curve, a trail, a ring) converts it with this, so it
        lands where the bodies did.  It is a plain multiplication by
        :attr:`scale` -- a unit conversion, not a projection: the camera
        does the projecting.

        Parameters
        ----------
        points : array_like
            Shape ``(..., 3)`` positions in the system's own units.

        Returns
        -------
        ndarray
            Shape ``(..., 3)`` positions in scene units.
        """
        return np.asarray(points, dtype=float) * self.scale

    def centre_of_mass(self, nodes=None):
        """Mass-weighted mean position of the active bodies.

        The barycentre is a *derived* quantity -- nothing in the tree
        stores it, because it is not a node.  It is computed from the
        frame so it stays correct when masses change: a star that loses
        most of its mass moves the barycentre towards its companion.

        Parameters
        ----------
        nodes : iterable of Node, optional
            Restrict the average to these nodes (default: every body in
            the system).

        Returns
        -------
        ndarray
            ``(..., 3)`` centre of mass, in the system's own units.
        """
        if nodes is None:
            nodes = self.system.nodes_of(Body)
        total = None
        acc = None
        for b in nodes:
            m = np.asarray(b.mass_at(self.t), dtype=float)
            m = np.where(np.asarray(self.active[b], dtype=bool), m, 0.0)
            p = np.asarray(self.pos[b], dtype=float)
            term = m[..., None] * p
            acc = term if acc is None else acc + term
            total = m if total is None else total + m
        if acc is None:
            return np.zeros(np.shape(self.t) + (3,))
        return acc / np.maximum(total, 1e-30)[..., None]
