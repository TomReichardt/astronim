"""The evaluated state of a system: one instant, or many at once.

A :class:`Frame` is what :meth:`~astronim.systems.base.System.evaluate` returns
and the only thing an artist ever reads.  It is a plain data object -- no
physics, no manim -- holding the parallel dicts that evaluation fills in, plus
the two lookups an artist wants: :meth:`Frame.get_node_state` and
:meth:`Frame.get_event_state`.  Both accept a node (or event) *or* its name.

Keeping the lookups here rather than on ``System`` means an artist never needs
the tree: it is handed a frame and nothing else.
"""

from dataclasses import dataclass, field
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

    A :class:`Frame` stores its data as parallel dicts keyed by node, which is
    efficient to build but awkward to read.  This bundles the lookups into one
    object, so an artist can write ``frame.get_node_state(node).pos``.

    Attributes
    ----------
    name : str
        The node's unique name.
    pos : ndarray
        ``(..., 3)`` position in scene units -- the frame's ``scale`` has already
        been applied.
    active : bool or ndarray
        False for nodes in an inactive ``Switch`` stage.
    radius : float or ndarray or None
        Radius in scene units, for bodies only.  The body's own ``radius`` is in
        system units; ``frame.scale`` is what converts one to the other.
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
        Animation progress value(s) that were evaluated.  A scalar for the
        frames artists receive; an array only when many are evaluated at once.
    t : ndarray
        Simulation time(s) corresponding to ``s``.
    pos : dict
        Node -> ``(..., 3)`` position.  In physical units, except that the
        semi-major axis is log-compressed when the system was built with
        ``log=True``.
    active : dict
        Node -> ``(...)`` bool; False for nodes in an inactive Switch stage.
    radius : dict
        Body -> ``(...)`` radius, always in physical units.  This is the
        declared radius, not masked by ``active``: a body that does not exist
        still reports the radius it was given.
    props : dict
        Body -> ``{name: value}``; ``'color'`` is ``(..., 3)`` RGB, the rest
        scalar.  These are the declared quantities, so they are *not* masked by
        ``active`` either -- ``props[body]["mass"]`` keeps the value the body
        was given.  Use :meth:`~astronim.bodies.base.Body.mass_at` for the mass
        the body actually contributes, which is zero once it stops existing.
    scale : float
        Scene units per system unit.  A frame straight from
        :meth:`System.evaluate` carries ``1.0``;
        :class:`~astronim.render.view.SystemView` sets this to its own unit
        before handing the frame to the artists.
    right, up : ndarray
        The camera's screen axes, as unit 3-vectors.  An artist that draws a
        flat shape facing the viewer projects onto these.  They default to the
        face-on axes, so a frame evaluated without a camera still draws
        correctly when the camera looks straight down ``-z``.
    """

    system: "System"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    active: dict
    radius: dict
    props: dict
    scale: float = 1.0
    right: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))

    def get_node_state(self, ref) -> NodeState:
        """Everything this frame knows about one node.

        ``ref`` may be a node or its name, so an artist can hold either::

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

        Artists always receive a frame evaluated at one progress value, so this
        is the plain number they want; ``s`` stays an array for batch callers.
        """
        return float(np.asarray(self.s).reshape(-1)[0])

    @property
    def now(self) -> float:
        """Simulation time as a scalar (the counterpart of :attr:`progress`)."""
        return float(np.asarray(self.t).reshape(-1)[0])

    def to_scene(self, points):
        """Convert system-unit positions to scene units.

        An artist that draws something the frame does not already contain (an
        orbit curve, a trail, a ring) converts it with this, so it lands where
        the bodies did.  It is a plain multiplication by :attr:`scale` -- a unit
        conversion, not a projection.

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

        The barycentre is *derived* -- nothing in the tree stores it, because it
        is not a node.  Computing it from the frame keeps it correct when masses
        change: a star that loses most of its mass moves the barycentre towards
        its companion.

        Parameters
        ----------
        nodes : iterable of Node, optional
            Restrict the average to these nodes (default: every body in the
            system).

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
