"""Turning a ``System`` into the artists that draw it.

This is the second step of building a visualisation:

1. build the ``System`` (physics),
2. **assemble the artists** (this module),
3. render it (:class:`~astronim.render.view.SystemView`).

There is no separate framing step: a ``SystemView`` is a plain manim
``VGroup``, so zooming, panning and tilting are ordinary manim
operations on the scene's camera.

The rule is simple: **a subject says what it is, the registry says how
it looks**.  :func:`assemble` walks every node and event, looks its type
up in :data:`~astronim.render.defaults.DEFAULT_KINDS`, and builds the
artists that entry names.  Nothing here knows what a ``Body`` or an
``OrbitGroup`` is.  A group's extra artists come from the type of its
placement, in :data:`~astronim.render.defaults.PLACEMENT_KINDS`.

There is exactly one layer.  A caller who wants a different look edits
the built view -- ``view.find(...).set(...)``, ``view.add(...)``,
``view.remove(...)`` -- rather than describing the change up front and
having it merged here.  That keeps this function a single pass with no
merge rules to reason about, and it means the view is the one place that
knows what is currently drawn.

The result is a dict keyed by ``(subject, name)`` rather than a list,
because a name is how an artist is addressed afterwards::

    view.find(star, "sphere").set(glow=0.9)

Dicts preserve insertion order, so iterating the values still gives a
stable draw order.
"""

from .defaults import DEFAULT_KINDS, PLACEMENT_KINDS

__all__ = ["assemble"]


def _split(factory):
    """Normalise a registry entry to a ``(factory, kwargs)`` pair.

    A registry entry may be a bare factory or a ``(factory, kwargs)``
    pair; both mean the same thing, so they are reduced to one shape.

    Parameters
    ----------
    factory : type, callable, or tuple
        The registry entry.

    Returns
    -------
    tuple
        ``(factory, kwargs)``.
    """
    return factory if isinstance(factory, tuple) else (factory, {})


def _nearest(table, subject):
    """The most specific entry in ``table`` for ``subject``'s type.

    Walks the subject's MRO, so a ``Star`` gets the ``Star`` entry, a
    ``Planet`` falls back to ``Body``, and a ``Body`` falls back to
    ``Leaf``.  A type with no entry gets an empty table.

    Parameters
    ----------
    table : dict
        A registry keyed by type.
    subject : Node or Event
        The subject to look up.

    Returns
    -------
    dict
        The matching ``{name: factory}`` table.
    """
    return next((table[c] for c in type(subject).__mro__ if c in table), {})


def assemble(system, kinds=None, placement_kinds=None):
    """Build the artists that draw ``system``.

    Parameters
    ----------
    system : System
        The system to draw.
    kinds : dict, optional
        Replacement registry entries, keyed by type.  A type named here
        uses this entry *instead of* the default one, so a project can
        restyle a whole class without editing the library.  Types not
        named here keep their default look.
    placement_kinds : dict, optional
        Replacement entries for the artists a group gets from its
        placement's type, keyed by placement class.  Separate from
        ``kinds`` because these factories take ``(group, placement)``
        rather than ``(subject,)``.

    Returns
    -------
    dict
        ``{(subject, name): Artist}``, in draw order.
    """
    table = {**DEFAULT_KINDS, **(kinds or {})}
    by_placement = {**PLACEMENT_KINDS, **(placement_kinds or {})}
    out = {}
    for subject in (*system.nodes, *system.events):
        for name, entry in _nearest(table, subject).items():
            make, kwargs = _split(entry)
            out[(subject, name)] = make(subject, **kwargs)
    for node in system.nodes:
        placement = getattr(node, "placement", None)
        if placement is None:
            continue
        entry = next((by_placement[c] for c in type(placement).__mro__ if c in by_placement), {})
        for name, spec in entry.items():
            if (node, name) in out:
                raise ValueError(f"{node.name!r} has a default artist {name!r} from both its type and its placement")
            make, kwargs = _split(spec)
            out[(node, name)] = make(node, placement, **kwargs)
    return out
