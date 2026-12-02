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

    Attributes
    ----------
    name : str
        The body's name.
    props : dict
        Property name -> Quantity or ColorQuantity.  An event's edits
        land here only when the :class:`~astronim.systems.base.System` is
        built, so a read before that sees the unedited value.
    """

    def __init__(self, name: str = "", mass=1.0, radius=1.0, color="white", opacity=1.0, **props):
        super().__init__()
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

    def __repr__(self):
        return f"Body({self.name!r})"


class Star(Body):
    """A star: a :class:`Body` drawn with a soft halo.

    The halo is the only difference from a plain body, so it is
    expressed as one extra keyword rather than a separate artist class.
    """


class Planet(Body):
    """A planet: a :class:`Body` drawn as a plain disc."""


class Moon(Body):
    """A moon: a :class:`Body` drawn as a plain disc."""


class Ring(Leaf):
    """A single concentric ring band around a body (visual only).

    A ring is a leaf node with no children, drawn by a
    :class:`~astronim.render.RingArtist` as a filled annulus.  It has
    no mass (``mass_at`` returns 0) and is placed at its group's
    barycentre by a :class:`~astronim.nodes.concentric.ConcentricGroup`.

    Parameters
    ----------
    name : str
        A unique name for the ring.
    inner, outer : number or Quantity
        Inner and outer radii of the band (physical units; mapped to
        scene units by the view).
    color : str, optional
        Fill colour (hex string or colour name).
    opacity : float, optional
        Fill opacity in ``[0, 1]``.
    """

    def __init__(self, name, *, inner, outer, color="grey", opacity=0.6):
        super().__init__()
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
