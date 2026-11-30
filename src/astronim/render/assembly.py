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
``OrbitGroup`` is.

Three layers are merged per subject, most specific last:

``DEFAULT_KINDS``
    The library default, keyed by type.
``kinds``
    A caller-supplied table of the same shape, so a project can restyle
    a whole class without editing the library.
``overrides``
    ``{subject: {name: ...}}``, for one subject at a time.  A value of
    ``None`` removes that artist, a dict tweaks its style keywords, and
    a factory replaces or adds it.

``styles`` is a fourth, orthogonal knob: ``{factory: {kwarg: value}}``
applies to every artist built by that factory, so
``styles={SphereArtist: {"glow": 0.9}}`` makes every sphere glow.

The result is a dict keyed by ``(subject, name)`` rather than a list,
because a name is how an artist is addressed afterwards::

    view.artist(star, "sphere").glow = 0.9

Dicts preserve insertion order, so iterating the values still gives a
stable draw order.
"""

from functools import reduce

from .defaults import DEFAULT_KINDS

__all__ = ["assemble"]


def _split(factory):
    """Normalise a registry entry to a ``(factory, kwargs)`` pair.

    A registry entry may be a bare factory or a ``(factory, kwargs)``
    pair; both mean the same thing, so they are reduced to one shape
    before merging.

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


def _merge(parts, edits):
    """Apply one layer of edits to a ``{name: (factory, kwargs)}`` table.

    Parameters
    ----------
    parts : dict
        The table built so far.
    edits : dict
        ``{name: None | dict | factory}``.  ``None`` removes the artist,
        a dict merges into its style keywords, and a factory replaces it
        (or adds a new one).

    Returns
    -------
    dict
        A new table; the input is not modified.
    """
    parts = dict(parts)
    for name, edit in edits.items():
        if edit is None:
            parts.pop(name, None)
        elif isinstance(edit, dict):
            factory, kwargs = parts[name]
            parts[name] = (factory, {**kwargs, **edit})
        else:
            parts[name] = _split(edit)
    return parts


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


def assemble(system, kinds=None, styles=None, overrides=None):
    """Build the artists that draw ``system``.

    Parameters
    ----------
    system : System
        The system to draw.
    kinds : dict, optional
        Extra or replacement registry entries, keyed by type.  Merged
        over :data:`~astronim.render.defaults.DEFAULT_KINDS`, so a
        project can restyle a whole class without editing the library.
    styles : dict, optional
        ``{factory: {kwarg: value}}``, applied to every artist built by
        that factory.  The way to restyle a class of artist everywhere.
    overrides : dict, optional
        ``{subject: {name: ...}}``, for individual subjects.  A value of
        ``None`` removes that artist, a dict tweaks its style keywords,
        and a factory replaces or adds it.  Keys may be subjects or
        their names.

    Returns
    -------
    dict
        ``{(subject, name): Artist}``, in draw order.
    """
    kinds, styles = kinds or {}, styles or {}
    overrides = {system.resolve(k): v for k, v in (overrides or {}).items()}
    out = {}
    for subject in (*system.nodes, *system.events):
        layers = (
            _nearest(DEFAULT_KINDS, subject),
            _nearest(kinds, subject),
            overrides.get(subject, {}),
        )
        for name, (make, kwargs) in reduce(_merge, layers, {}).items():
            style = {**styles.get(make, {}), **kwargs}
            out[(subject, name)] = make(subject, **style)
    return out
