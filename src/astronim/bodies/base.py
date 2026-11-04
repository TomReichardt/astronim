"""The base gravitating body (no manim dependency).

A :class:`Body` is pure data: it carries time-dependent properties
(``mass``, ``radius``, ``color``, ``opacity``, ...) as
:class:`~astronim.quantities.Quantity` objects.  It is
the leaf node of the orbital tree used by
:class:`~astronim.orbit.system.OrbitSystem` (via
:class:`~astronim.orbit.group.Group`).
"""

from ..quantities import ColorQuantity, Quantity, as_color_quantity, as_quantity


class Body:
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
        Property name -> Quantity or ColorQuantity.
    """

    def __init__(self, name: str = "", mass=1.0, radius=1.0, color="white", opacity=1.0, **props):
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

    # -- OrbitSystem integration ------------------------------------------
    def children(self):
        """Child nodes for tree traversal.

        A Body is a leaf in a Group tree, so this returns an empty tuple.

        Returns
        -------
        tuple
            Empty tuple.
        """
        return ()

    def walk(self):
        """Yield this body and all bodies orbiting it (recursively).

        Yields
        ------
        Body
            This body (a leaf has no descendants).
        """
        yield self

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

    def place_children(self, system, c, active, s, t, pos, act):
        """Place this body's children (a leaf has none).

        Parameters
        ----------
        system : System
            The system being evaluated.
        c : ndarray
            Scene position of this body.
        active : ndarray
            Active mask for this body.
        s, t : ndarray
            Progress and simulation-time values.
        pos, act : dict
            Output dicts, filled in place.
        """
        return

    def __repr__(self):
        return f"Body({self.name!r})"
