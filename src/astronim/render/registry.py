"""Registry for overriding a node's artists from outside the class.

A node declares its own look with :meth:`~astronim.nodes.Node.artists`,
so the common case needs nothing here.  This registry exists for the two
cases a method cannot cover:

* a node type you do not own (a third-party class), and
* a node you want to draw differently *without* subclassing it.

An explicit registration wins over the node's own method, so
``register(Star, factory)`` replaces what ``Star.artists`` would have
returned.  A factory is a callable ``factory(node, system) -> Artist |
list[Artist]``; ``artists_for`` walks ``type(node).__mro__`` so a
subclass inherits its base class's registration unless it registers its
own.

See Also
--------
astronim.nodes.Node.artists
    The default, and the place to look first.
"""

__all__ = ["ARTIST_REGISTRY", "register", "artists_for"]


#: Node class -> list of artist factories.
ARTIST_REGISTRY = {}


def register(node_type, *factories):
    """Register artist factories for a node class.

    An explicit registration takes precedence over the node's own
    :meth:`~astronim.nodes.Node.artists` method.

    Idempotent: registering the same factory for the same node class
    more than once is a no-op (the factory is only added the first
    time).

    Parameters
    ----------
    node_type : type
        The node class to register against.
    *factories : callable
        Each ``factory(node, system) -> Artist | list[Artist]``.
    """
    existing = ARTIST_REGISTRY.setdefault(node_type, [])
    for factory in factories:
        if factory not in existing:
            existing.append(factory)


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
