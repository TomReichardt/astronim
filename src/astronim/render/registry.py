"""Registry mapping node classes to artist factories.

This mirrors the :data:`~astronim.systems.mechanics.PLACEMENT_MECHANICS`
registry: instead of hard-coding which artists a ``System`` needs, the
render layer looks up artist *factories* by node class.  Subclass a node
(``Body``, ``Leaf``, ``Group``, ...) and register artist factories for
your custom type; ``SystemView`` then auto-builds the right artists.

A factory is a callable ``factory(node, system) -> Artist | list[Artist]``.
``artists_for`` walks ``type(node).__mro__`` so a subclass inherits its
base class's artists unless it registers its own.
"""

__all__ = ["ARTIST_REGISTRY", "register", "artists_for"]


#: Node class -> list of artist factories.
ARTIST_REGISTRY = {}


def register(node_type, *factories):
    """Register artist factories for a node class.

    Parameters
    ----------
    node_type : type
        The node class to register against.
    *factories : callable
        Each ``factory(node, system) -> Artist | list[Artist]``.
    """
    ARTIST_REGISTRY.setdefault(node_type, []).extend(factories)


def artists_for(node, system):
    """Build the artists for ``node`` from the registry.

    Walks ``type(node).__mro__`` and uses the *most specific* class
    that has registrations: a subclass's own registrations replace its
    base class's (so registering for ``Star`` overrides the inherited
    ``Body`` artists).  Factories are called as ``factory(node,
    system)`` and may return a single ``Artist`` or a list of them.

    Parameters
    ----------
    node : Node
        The node to build artists for.
    system : System
        The system (passed to factories).

    Returns
    -------
    list of Artist
        The artists for ``node``.
    """
    out = []
    for cls in type(node).__mro__:
        factories = ARTIST_REGISTRY.get(cls, ())
        if not factories:
            continue
        for factory in factories:
            result = factory(node, system)
            if isinstance(result, (list, tuple)):
                out.extend(result)
            else:
                out.append(result)
        # Most specific class with registrations wins; don't also use
        # base-class factories.
        break
    return out
