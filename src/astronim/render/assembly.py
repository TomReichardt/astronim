"""Turning a ``System`` into the artists that draw it.

**A subject says what it is, the registry says how it looks.**  :func:`assemble`
walks every node and event, looks its type up in
:data:`~astronim.render.defaults.DEFAULT_KINDS`, and builds the artists that
entry names.  A group's extra artists come from the type of its placement, in
:data:`~astronim.render.defaults.PLACEMENT_KINDS`.

The result is a dict keyed by ``(subject, name)``, because a name is how an
artist is addressed afterwards.  Dicts preserve insertion order, so iterating
the values gives a stable draw order.
"""

from .defaults import DEFAULT_KINDS, PLACEMENT_KINDS

__all__ = ["assemble"]


def _split(factory):
    """Normalise a registry entry to a ``(factory, kwargs)`` pair.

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

    Walks the subject's MRO, so a ``Star`` gets the ``Star`` entry and a
    ``Planet`` falls back to ``Body``.  A type with no entry gets an empty table.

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


def assemble(system, kinds=None, placement_kinds=None, overrides=None):
    """Build the artists that draw ``system``.

    Parameters
    ----------
    system : System
        The system to draw.
    kinds : dict, optional
        Replacement registry entries, keyed by type.  A type named here uses this
        entry *instead of* the default one, so a project can restyle a whole
        class without editing the library.
    placement_kinds : dict, optional
        Replacement entries for the artists a group gets from its placement's
        type, keyed by placement class.  Separate from ``kinds`` because these
        factories take ``(group, placement)`` rather than ``(subject,)``.
    overrides : dict, optional
        Entries keyed by *event* type that replace one body artist, e.g.
        ``{MassTransfer: {"sphere": factory}}``.  Applied last, so an event can
        change how a body it involves is drawn without the body's own type
        knowing about the event.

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
        for leaf in placement.leaves():
            entry = next((by_placement[c] for c in type(leaf).__mro__ if c in by_placement), {})
            for name, spec in entry.items():
                if (node, name) in out:
                    raise ValueError(
                        f"{node.name!r} has a default artist {name!r} from both its type and its placement"
                    )
                make, kwargs = _split(spec)
                out[(node, name)] = make(node, leaf, **kwargs)
    _apply_overrides(out, system, overrides or {})
    return out


def _apply_overrides(out, system, overrides):
    """Let each event replace one body artist, in place.

    An override names a ``(subject, name)`` entry that must already exist.  Two
    events on the *same* subject may both claim it only if they agree on the
    companion: then they want the same artist, and building it twice would
    leave the second one dead.  Two events naming *different* companions want
    different shapes for one star, which no single artist can be, so that
    raises rather than letting the first event win in silence.
    """
    claimed = {}
    for event in system.events:
        # Exact type, not the MRO: an override names one event class, and
        # walking the MRO would let ``MassTransfer`` claim every ``Event``.
        for name, entry in overrides.get(type(event), {}).items():
            subject = getattr(event, "donor", None)
            if subject is None or (subject, name) not in out:
                raise ValueError(f"{type(event).__name__} overrides {name!r}, but no such artist exists")
            companion = getattr(event, "accretor", None)
            if (subject, name) in claimed:
                first = claimed[(subject, name)]
                if first.accretor is not companion:
                    raise ValueError(
                        f"{subject.name!r} is drawn as {name!r} by both "
                        f"{first.name!r} and {event.name!r}, which name different companions "
                        f"({first.accretor.name!r} and {companion.name!r}); one star cannot be two lobes"
                    )
                continue
            claimed[(subject, name)] = event
            make, kwargs = _split(entry)
            # The factory takes the event: it needs the companion to build the
            # lobe, and the subject alone does not know about it.
            out[(subject, name)] = make(event, **kwargs)
