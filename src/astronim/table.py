"""Load tabular simulation output into Quantities (numpy only, no pandas needed)."""

import numpy as np

from .quantities import Quantity

__all__ = ["Table"]


class Table:
    """Columns of simulation output indexed by a time column.

    Examples
    --------
    >>> tab = Table.from_csv("history.csv", time="star_age", time_scale=1.0)
    >>> m1 = tab.quantity("star_1_mass")
    >>> r1 = tab.quantity("radius", interp="log")

    Parameters
    ----------
    columns : dict
        Column name -> array of values.
    time : str
        Name of the time column.
    time_scale : float, optional
        Multiplier applied to the time column.

    Attributes
    ----------
    columns : dict
        Column name -> float array.
    time_name : str
        Name of the time column.
    t : ndarray
        The scaled time column.
    """

    def __init__(self, columns: dict, time: str, time_scale: float = 1.0):
        if time not in columns:
            raise KeyError(f"time column {time!r} not found; have {sorted(columns)}")
        self.columns = {k: np.asarray(v, dtype=float) for k, v in columns.items()}
        self.time_name = time
        self.t = self.columns[time] * time_scale

    @classmethod
    def from_dict(cls, columns: dict, time: str, time_scale: float = 1.0):
        """Build a table from a dictionary of columns.

        Parameters
        ----------
        columns : dict
            Column name -> array of values.
        time : str
            Name of the time column.
        time_scale : float, optional
            Multiplier applied to the time column.

        Returns
        -------
        Table
            The new table.
        """
        return cls(columns, time, time_scale)

    @classmethod
    def from_csv(
        cls,
        path,
        time: str,
        time_scale: float = 1.0,
        delimiter=None,
        comments: str = "#",
        skip_header: int = 0,
        names=None,
    ):
        """Read a whitespace- or delimiter-separated text file.

        Delegates to :func:`numpy.genfromtxt`.  Column names come from the
        header line (or pass ``names=[...]`` explicitly); use ``skip_header``
        to jump over preamble lines.  ``comments`` marks comment lines.

        Parameters
        ----------
        path : str or path-like
            Path to the file.
        time : str
            Name of the time column.
        time_scale : float, optional
            Multiplier applied to the time column.
        delimiter : str, optional
            Column delimiter (default: whitespace).
        comments : str, optional
            Comment marker.
        skip_header : int, optional
            Number of header lines to skip.
        names : list of str, optional
            Explicit column names (default: from the header line).

        Returns
        -------
        Table
            The new table.

        Raises
        ------
        ValueError
            If no data rows could be read, or no column names could be found.
        """
        data = np.genfromtxt(
            path,
            delimiter=delimiter,
            comments=comments,
            skip_header=skip_header,
            names=(names if names is not None else True),
            dtype=float,
        )
        if data.ndim == 0 or data.size == 0:
            raise ValueError("could not read any data rows; check the file / skip_header")
        col_names = names if names is not None else data.dtype.names
        if col_names is None:
            raise ValueError("could not find column names; pass names=[...]")
        columns = {name: data[name] for name in col_names}
        return cls(columns, time, time_scale)

    @property
    def time_range(self):
        """Minimum and maximum of the time column.

        Returns
        -------
        tuple of float
            ``(t_min, t_max)``.
        """
        return float(np.nanmin(self.t)), float(np.nanmax(self.t))

    def __getitem__(self, name: str):
        return self.columns[name]

    def quantity(self, name: str, scale: float = 1.0, interp: str = "linear") -> Quantity:
        """Return a column as a :class:`Quantity`.

        Parameters
        ----------
        name : str
            Column name.
        scale : float, optional
            Multiplier applied to the column values.
        interp : str, optional
            Interpolation kind (see :meth:`Quantity.interp`).

        Returns
        -------
        Quantity
            The column as a quantity.
        """
        return Quantity.table(self.t, self.columns[name] * scale, interp=interp, name=name)

    # Backward-compatible alias matching orbitviz's naming.
    def timeline(self, name: str, scale: float = 1.0, interp: str = "linear") -> Quantity:
        """Alias for :meth:`quantity` (backward compatibility).

        Parameters
        ----------
        name : str
            Column name.
        scale : float, optional
            Multiplier applied to the column values.
        interp : str, optional
            Interpolation kind.

        Returns
        -------
        Quantity
            The column as a quantity.
        """
        return self.quantity(name, scale=scale, interp=interp)
