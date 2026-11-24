"""The base gravitating body (no manim dependency).

A :class:`Body` is a :class:`~astronim.nodes.Leaf`: a leaf node of the
tree with no children, drawn by an artist.  It carries time-dependent
properties (``mass``, ``radius``, ``color``, ``opacity``, ...) as
:class:`~astronim.quantities.Quantity` objects.
"""

import numpy as np

from ..nodes import Leaf
from ..quantities import ColorQuantity, Quantity, as_color_quantity, as_quantity


class Body(Leaf):
    """Base class for any gravitating body.

    A body has a name and a set of time-dependent properties (``mass``,
    ``radius``, ``color``, ``opacity``, ...) stored as
    :class:`~astronim.quantities.Quantity` objects.

    Parameters
    ----------
    name : str, optional
        A human-readable name for the body.
    mass : number or Quantity, optional
        Mass (in the system's units).
    radius : number or Quantity, optional
        Radius (in the system's units).
    color : str or ColorQuantity, optional
        Colour as a hex string, colour name, or ColorQuantity.
    opacity : number or Quantity, optional
        Opacity in ``[0, 1]``.
    **props
        Extra time-dependent properties (``teff``, ``luminosity``, ...)
        attached as Quantities.  Keys ending in ``"color"`` are treated as
        colours.
    style : dict, optional
        Keyword arguments for this body's artists.  Each artist takes the
        keys it understands and ignores the rest, so one dict styles the
        whole body: ``Body("b", style=dict(glow=0.9, font_size=28))``.

    Attributes
    ----------
    name : str
        The body's name.
    props : dict
        Property name -> Quantity or ColorQuantity.
    """

    def __init__(self, name: str = "", mass=1.0, radius=1.0, color="white", opacity=1.0, *, style=None, **props):
        super().__init__(style=style)
        self.name = name
        self.props: dict = {}
        # Defaults; overridden by any props passed in.
        self.set("mass", mass)
        self.set("radius", radius)
        self.set("color", color)
        self.set("opacity", opacity)
        for k, v in props.items():
            self.set(k, v)

    def set(self, key: str, value):
        """Attach or replace a property.

        Keys ending in ``'color'`` are treated as colours.

        Parameters
        ----------
        key : str
            Property name.
        value : Quantity, ColorQuantity, or coercible
            The property value.

        Returns
        -------
        Body
            ``self`` (for chaining).
        """
        if key.endswith("color"):
            self.props[key] = as_color_quantity(value)
        elif isinstance(value, (Quantity, ColorQuantity)):
            self.props[key] = value
        else:
            self.props[key] = as_quantity(value)
        return self

    def mass_at(self, t):
        """Mass (in the system's units) at simulation time ``t``.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            The mass(es).
        """
        return self.props["mass"](t)

    def artists(self, system):
        """A body is a disc plus its name.

        :attr:`~astronim.nodes.Node.style` is split between the two
        artists: each takes the keys it understands, so
        ``Body("b", style=dict(glow=0.9, font_size=28))`` gives the glow
        to the sphere and the font size to the label.

        Parameters
        ----------
        system : System
            The system being drawn.

        Returns
        -------
        list of Artist
            A :class:`~astronim.render.SphereArtist` and a
            :class:`~astronim.render.LabelArtist`.
        """
        from ..render.artists import LabelArtist, SphereArtist
        from ..render.base import accepts

        return [
            SphereArtist(self, **accepts(SphereArtist, self.style)),
            LabelArtist(self, **accepts(LabelArtist, self.style)),
        ]

    def __repr__(self):
        return f"Body({self.name!r})"


class Star(Body):
    """A star: a :class:`Body` drawn with a soft halo.

    The halo is the only difference from a plain body, so it is
    expressed as one extra keyword rather than a separate artist class.
    A ``glow`` in :attr:`~astronim.nodes.Node.style` overrides it.
    """

    def artists(self, system):
        """A star is a glowing disc plus its name.

        Parameters
        ----------
        system : System
            The system being drawn.

        Returns
        -------
        list of Artist
            A glowing :class:`~astronim.render.SphereArtist` and a
            :class:`~astronim.render.LabelArtist`.
        """
        from ..render.artists import LabelArtist, SphereArtist
        from ..render.base import accepts

        style = {"glow": 0.4, **self.style}
        return [
            SphereArtist(self, **accepts(SphereArtist, style)),
            LabelArtist(self, **accepts(LabelArtist, style)),
        ]


class Planet(Body):
    """A planet: a :class:`Body` drawn as a plain disc."""


class Moon(Body):
    """A moon: a :class:`Body` drawn as a plain disc."""


class Ring(Leaf):
    """A single concentric ring band around a body (visual only).

    A ring is a leaf node with no children, drawn by a
    :class:`~astronim.render.RingArtist` as a filled annulus.  It has
    no mass (``mass_at`` returns 0) and is placed at its group's
    barycentre by a :class:`~astronim.orbit.group.ConcentricGroup`.

    Parameters
    ----------
    name : str
        A unique name for the ring.
    inner, outer : number or Quantity
        Inner and outer radii of the band (physical units; mapped to
        scene units by the view's
        :class:`~astronim.render.camera.Camera`).
    color : str, optional
        Fill colour (hex string or colour name).
    opacity : float, optional
        Fill opacity in ``[0, 1]``.
    style : dict, optional
        Keyword arguments for the ring's artist (e.g. ``glow``).
    """

    def __init__(self, name, *, inner, outer, color="grey", opacity=0.6, style=None):
        super().__init__(style=style)
        self.name = name
        self.inner = as_quantity(inner)
        self.outer = as_quantity(outer)
        self.color = color
        self.opacity = float(opacity)

    def mass_at(self, t):
        """A ring has no mass.

        Parameters
        ----------
        t : array_like
            Simulation time(s).

        Returns
        -------
        ndarray
            Zeros.
        """
        return np.zeros_like(np.asarray(t, dtype=float))

    def artists(self, system):
        """A ring is a filled annulus with a soft halo.

        Parameters
        ----------
        system : System
            The system being drawn.

        Returns
        -------
        list of Artist
            A :class:`~astronim.render.RingArtist`.
        """
        from ..render.artists import RingArtist
        from ..render.base import accepts

        style = {"glow": 0.5, **self.style}
        return [RingArtist(self, **accepts(RingArtist, style))]
