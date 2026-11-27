"""Base system: a tree of bodies plus time and evaluation.

A :class:`System` is the common foundation for any animated
astrophysical scene.  It owns:

  * the tree of :class:`~astronim.nodes.base.Node` objects
    (bodies, groups, switches),
  * the :class:`~astronim.systems.timemap.TimeMap` that maps animation
    progress to simulation time,
  * the :class:`Frame` evaluation contract.

A ``System`` is purely physical: :meth:`System.evaluate` returns
positions and radii in the system's own units.  Mapping those to scene
units is a *rendering* concern, owned by
:class:`~astronim.render.view.SystemView`.

The one exception is ``log``: compressing the semi-major axis
logarithmically changes *which orbit is drawn*, so it has to be applied
before the Kepler solve and therefore belongs to the geometry, not the
renderer.  Set it once with ``System(..., log=True)``; the resulting
:attr:`System.log_map` is then available to the render layer for
mapping body radii consistently.

Concrete placements (e.g. :class:`~astronim.orbit.group.OrbitPlacement`)
provide the physics; this keeps the tree and time logic in one place so
that non-Kepler systems (an asteroid belt, a planetary ring, a
mass-transfer stream, ...) can reuse it without reimplementing the
common machinery.
"""

from dataclasses import dataclass

import numpy as np

from ..bodies import Body
from ..nodes import Group, Node, PlacementContext, Switch
from ..scale import fit_scale, log_scale, system_extent
from .timemap import TimeMap

__all__ = ["System", "Frame", "NodeState"]


# ----------------------------------------------------------------------------
# Evaluated state
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class NodeState:
    """Everything a frame knows about one node.

    A :class:`Frame` stores its data as parallel dicts keyed by node,
    which is efficient to build but awkward to read: an artist that
    already holds the node would have to look it up four times.  This
    bundles those lookups into one object, so an artist can write
    ``frame[node].pos`` instead of ``frame.pos[node]``.

    Attributes
    ----------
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
        Scene units per system unit.  The render layer sets this so
        artists can convert their geometry with :meth:`to_scene`; a frame
        straight from :meth:`System.evaluate` carries the system's own
        ``scale``.
    """

    system: "System"
    s: np.ndarray
    t: np.ndarray
    pos: dict
    active: dict
    radius: dict
    props: dict
    scale: float = 1.0

    def __getitem__(self, ref) -> NodeState:
        """Everything this frame knows about one node.

        ``ref`` may be a node or its name, so an artist can hold either.
        This is the one lookup an artist needs::

            st = frame[self.body]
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
            pos=np.asarray(self.pos[node], dtype=float) * self.scale,
            active=self.active[node],
            radius=None if radius is None else np.asarray(radius, dtype=float) * self.scale,
            props=self.props.get(node),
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
        from ..bodies import Body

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


# ----------------------------------------------------------------------------
# System
# ----------------------------------------------------------------------------
class System:
    """A tree of bodies plus the time mapping that drives it.

    A ``System`` is purely physical: :meth:`evaluate` returns positions
    and radii in the system's own units.  Mapping them to scene units is
    the render layer's job (see
    :class:`~astronim.render.view.SystemView`).

    Parameters
    ----------
    root : Node
        Top node (usually a Group).
    time_map : TimeMap
        Mapping from animation progress to simulation time.
    speed : speed policy, optional
        How fast objects move relative to the animation time.  For
        example ``FixedOrbits("binary", 10)`` makes the reference
        group complete 10 orbits over the whole animation.  This is
        applied to every placement that has a ``speed`` attribute; it
        is the usual way to set the pace of an animation.
    n_samples : int, optional
        Number of samples on the internal progress grid.
    events : sequence of Event, optional
        Events that need the assembled system to work out what they do
        (e.g. :class:`~astronim.events.Supernova`, which has to read the
        pre-event orbit).  Each is attached after the placements are,
        in the order given.
    log : bool, optional
        If True, compress the semi-major axis logarithmically before the
        Kepler solve, so orbits spanning orders of magnitude all get
        visible room.  This changes *which orbit is drawn* (a log-scaled
        ellipse is still an ellipse, just a different one), which is why
        it lives on the geometry rather than the renderer.  Defaults to
        False (physically faithful).  The resulting map is exposed as
        :attr:`log_map` so the render layer can map body radii the same
        way and keep drawn sizes comparable.

    Attributes
    ----------
    nodes : list of Node
        All nodes in the tree (depth-first).
    placements : list of Placement
        Every placement in the tree, in depth-first order.
    log : bool
        Whether the semi-major axis is log-compressed.
    log_map : Scale or None
        The physical -> compressed length map used for the semi-major
        axis, or ``None`` when ``log`` is False.
    """

    def __init__(
        self,
        root: Node,
        time_map: TimeMap,
        *,
        speed=None,
        n_samples: int = 20001,
        events=None,
        log: bool = False,
    ):
        self.root, self.time_map = root, time_map
        self.speed = speed
        self.log = bool(log)
        self.log_map = None

        self.nodes = list(root.walk())
        names = [n.name for n in self.nodes]
        if len(set(names)) != len(names):
            dup = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"node names must be unique; duplicated: {dup}")
        if len({id(n) for n in self.nodes}) != len(self.nodes):
            raise ValueError("a node appears twice in the tree")
        self._by_name = {n.name: n for n in self.nodes}
        self.parent = {}
        for n in self.nodes:
            for c in n.children():
                self.parent[c] = n

        self.s_grid = np.linspace(0.0, 1.0, n_samples)
        self.t_grid = self.time_map(self.s_grid)

        # A placement owns its own physics, so it is prepared directly:
        # no registry, no second object, no lookup by type.  The speed
        # policy is a property of the whole animation, so it is applied
        # here rather than passed to every group.
        self.placements = [p for p in (getattr(n, "placement", None) for n in self.nodes) if p is not None]
        if self.speed is not None:
            for p in self.placements:
                if hasattr(p, "speed"):
                    p.speed = self.speed
        for n in self.nodes:
            p = getattr(n, "placement", None)
            if p is not None:
                p.prepare(self, n)

        # The speed policy is one number for the whole animation, and it
        # may read any group's phase table, so it runs once every table
        # exists.  ``k`` is then frozen: an event that rebuilds a table
        # must not rescale the phase the animation has already used.
        if self.speed is not None:
            k = self.speed.factor(self)
            for p in self.placements:
                if hasattr(p, "k"):
                    p.k = k
        else:
            # No system-wide policy: each placement keeps its own default.
            for p in self.placements:
                if hasattr(p, "k"):
                    p.k = p.speed.factor(self)

        # Events that need the assembled system (they read the pre-event
        # orbit, so they must run after the placements are prepared).
        self.events = list(events or ())
        for e in self.events:
            e.attach(self)

        # Log compression is geometry, not rendering: it changes the
        # semi-major axis the Kepler solve sees.  Build the map once, from
        # the system's own extent, so it is fixed for the system's life.
        #
        # The span is arbitrary: it is a pure scale factor, and the
        # system's own ``scale`` cancels it exactly.  Using 1.0 keeps this
        # layer free of any screen geometry.
        #
        # ``scale`` is measured after the map exists, because measuring it
        # evaluates the system, and a log system's positions are already
        # compressed.  Both need a placeholder first: evaluating reads
        # ``scale``, and a log system's evaluation reads ``log_map``.
        self.scale = 1.0
        if self.log:
            lo, hi = system_extent(self)
            self.log_map = log_scale(lo, hi, span=1.0, center=False)

        # The system's own units are whatever its physics uses (AU, solar
        # radii, log-compressed units), and they can span orders of
        # magnitude.  ``scale`` is the single constant that converts them
        # to scene units, measured once over the system's whole life so it
        # never overflows the frame.  It is a unit conversion, not a camera
        # move: zooming and panning belong to the scene.
        self.scale = fit_scale(self)

    # -- lookup -----------------------------------------------------------
    def nodes_of(self, cls):
        """All nodes that are instances of ``cls`` (or a subclass).

        This is the generic way to query the tree by node type, so
        ``System`` does not need a growing set of type-specific
        attributes (``bodies``, ``orbit_groups``, ...).  For example
        ``system.nodes_of(Body)`` returns every leaf body.

        Parameters
        ----------
        cls : type
            A node class (or tuple of classes).

        Returns
        -------
        list of Node
            The matching nodes, in tree (depth-first) order.
        """
        return [n for n in self.nodes if isinstance(n, cls)]

    def find(self, name: str) -> Node:
        """Look up a node by name.

        Parameters
        ----------
        name : str
            The node's unique name.

        Returns
        -------
        Node
            The matching node.
        """
        return self._by_name[name]

    def resolve(self, ref) -> Node:
        """Resolve a node reference (name or node) to a node.

        Parameters
        ----------
        ref : str or Node
            A node name or a node object.

        Returns
        -------
        Node
            The resolved node.
        """
        return self.find(ref) if isinstance(ref, str) else ref

    def host_group(self, node):
        """Nearest enclosing Group of ``node`` (skipping Switches).

        Parameters
        ----------
        node : Node
            The node to look up.

        Returns
        -------
        Group or None
            The nearest enclosing group, or None if there is none.
        """
        p = self.parent.get(node)
        while p is not None and not isinstance(p, Group):
            p = self.parent.get(p)
        return p

    def s_at(self, t):
        """Progress at which simulation time ``t`` is shown.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            The corresponding animation progress.
        """
        return self.time_map.inverse(t)

    def placement_for(self, placement_type):
        """Return the placement instance of a given type.

        A placement owns its own physics, so this is the way to reach it:
        ``system.placement_for(OrbitPlacement)`` returns the orbit
        placement of the first orbit group in the tree.

        Parameters
        ----------
        placement_type : type
            A ``Placement`` subclass.

        Returns
        -------
        Placement or None
            The first placement of that type, or None if there is none.
        """
        for p in self.placements:
            if isinstance(p, placement_type):
                return p
        return None

    # -- evaluation -------------------------------------------------------
    def _place(self, node, ctx):
        """Fill positions for ``node`` and its subtree.

        ``ctx`` carries the node's barycentre and active mask, plus the
        output dicts being filled.  Internal nodes delegate to their
        placement strategy; ``Switch`` nodes place each stage with its
        own active mask.

        Positions are in physical units, except that the semi-major axis
        is log-compressed when the system was built with ``log=True``.

        Parameters
        ----------
        node : Node
            The node to place.
        ctx : PlacementContext
            The evaluation state, centred on ``node``'s barycentre.
        """
        c = ctx.c + self._offset(node, ctx.t)
        ctx.pos[node], ctx.act[node] = c, ctx.active
        if isinstance(node, Switch):
            for i, st in enumerate(node.stages):
                ctx.place(st, c, ctx.active & node.stage_active(i, ctx.t))
        else:
            node.place_children(self, ctx.at(c))

    def _offset(self, node, t):
        """Displacement of ``node``'s centre at time ``t`` (zeros if none)."""
        off = getattr(node, "offset", None)
        if off is None:
            return 0.0
        return np.asarray(off(t), dtype=float)

    def evaluate(self, s, *, with_props: bool = True) -> Frame:
        """Evaluate the system at progress ``s``.
        Positions are in physical units, except that the semi-major axis
        is log-compressed when the system was built with ``log=True``.
        Radii are always physical; mapping them to scene units is the
        render layer's job.

        Parameters
        ----------
        s : float or array_like
            Animation progress value(s) (scalar, or array for many samples at
            once).
        with_props : bool, optional
            If False, skip radii and body properties (``frame.radius`` and
            ``frame.props`` come back empty), which is much cheaper when you
            only need positions, e.g. to sample a path.

        Returns
        -------
        Frame
            The evaluated frame.
        """
        s = np.asarray(s, dtype=float)
        t = self.time_map(s)
        pos, act = {}, {}
        ctx = PlacementContext(
            system=self,
            s=s,
            t=t,
            pos=pos,
            act=act,
            c=np.zeros(s.shape + (3,)),
            active=np.ones(s.shape, dtype=bool),
        )
        self._place(self.root, ctx)
        if not with_props:
            return Frame(self, s, t, pos, act, {}, {}, self.scale)
        bodies = self.nodes_of(Body)
        radius = {b: np.asarray(b.props["radius"](t), dtype=float) for b in bodies}
        props = {b: {k: v(t) for k, v in b.props.items()} for b in bodies}
        return Frame(self, s, t, pos, act, radius, props, self.scale)

    # -- diagnostics (delegated to orbit.diagnostics) ---------------------
    def tree_str(self, s: float = 0.0) -> str:
        """Indented outline of the hierarchy with masses at progress ``s``.

        Parameters
        ----------
        s : float, optional
            Animation progress at which to evaluate masses.

        Returns
        -------
        str
            The indented tree outline.
        """
        from .diagnostics import tree_str

        return tree_str(self, s=s)

    # -- diagnostics (delegated to orbit.diagnostics) ---------------------
    def check_layout(self, n: int = 2000, tol: float = 0.0, verbose: bool = True):
        """Warn where a group's orbit is too small for its children to clear each other.

        Parameters
        ----------
        n : int, optional
            Number of progress samples to check.
        tol : float, optional
            Minimum allowed clearance in physical units.
        verbose : bool, optional
            If True, print the issues.

        Returns
        -------
        list of str
            Human-readable issue descriptions.

        Notes
        -----
        This checks the *physical* layout.  Whether the result looks
        right on screen also depends on the length scale chosen by the
        view (see :class:`~astronim.render.view.SystemView`).
        """
        from ..orbit.diagnostics import check_layout

        return check_layout(self, n=n, tol=tol, verbose=verbose)

    def check_motion(self, run_time: float, fps: int = 30, max_rad_per_frame: float = 1.0, verbose: bool = True):
        """Report orbits per group and the fastest rotation per frame.

        The rotation measured is the true on-screen angular step of the
        relative orbit, so for an eccentric orbit it includes the speed-up at
        periapsis.  Rotation above ~1 rad/frame looks like strobing/aliasing.

        Parameters
        ----------
        run_time : float
            Animation run time in seconds.
        fps : int, optional
            Frames per second.
        max_rad_per_frame : float, optional
            Threshold above which a group is flagged as too fast.
        verbose : bool, optional
            If True, print the report.

        Returns
        -------
        list of dict
            One row per group with keys ``group``, ``orbits``,
            ``max_rad_per_frame``, ``ok``.

        Notes
        -----
        Reduce ``gamma`` or the orbit count, or pick a faster-moving
        reference.
        """
        from ..orbit.diagnostics import check_motion

        return check_motion(self, run_time, fps=fps, max_rad_per_frame=max_rad_per_frame, verbose=verbose)
