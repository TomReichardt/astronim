"""Load tabular simulation output into Quantities (numpy only, no pandas needed)."""

import numpy as np

from .quantities import Quantity

__all__ = ["Table"]


class Table:
    """Columns of simulation output indexed by a time column.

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
