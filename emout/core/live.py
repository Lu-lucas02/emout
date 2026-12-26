"""Data of a running simulation, in the types that saved output has.

:class:`LiveData` receives what the ``[export]`` table of ``plasma.toml``
sends to a Python program, through the CoToCoA library. Slices of the grid
arrive as :class:`~emout.core.data.data.Data1d` to ``Data3d`` and particles as
``ParticleSnapshot``, so the same analysis works during and after the
simulation. Values that are not a slice of the grid arrive as
:class:`LiveValues`.
"""

from __future__ import annotations

import re
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Union

import numpy as np

from emout.local_data_policy import LOCAL_DATA_POLICY_ALLOW

from .data import Data, ParticleData
from .data.factory import data_from_array
from .data.particle_data_series import ParticleSnapshot
from .facade import Emout
from .io.directory import DirectoryInspector
from .io.grid import GridDataLoader
from .units import output_interval, particle_units

_ALIASES = {"potential": "phisp"}


@dataclass
class LiveValues:
    """Values at points or along a line, or one number for the whole grid.

    ``values`` are in EMSES units. One number is an array without dimensions,
    and ``float()`` returns it. ``coordinates`` has the position of each value
    in grid units by axis, without the axes that were reduced. ``name`` is the
    name of the quantity in :class:`~emout.Emout`, e.g. ``phisp``, and ``time``
    is in EMSES units.
    """

    values: np.ndarray
    name: str
    valunit: Optional[Any]
    axisunit: Optional[Any]
    coordinates: Dict[str, np.ndarray]
    step: int
    time: float
    port: str

    def __array__(self, dtype=None, copy=None):
        return np.array(self.values, dtype=dtype)

    def __float__(self) -> float:
        return float(self.values)

    @property
    def val_si(self) -> np.ndarray:
        """Values in SI units."""
        if self.valunit is None:
            raise ValueError("valunit is not set.")
        return self.valunit.reverse(self.values)

    def _position(self, axis: str) -> np.ndarray:
        if axis not in self.coordinates:
            raise AttributeError(f"{self.name} from port {self.port} has no position on the {axis} axis")
        return self.coordinates[axis]

    @property
    def x(self) -> np.ndarray:
        """X positions in grid units."""
        return self._position("x")

    @property
    def y(self) -> np.ndarray:
        """Y positions in grid units."""
        return self._position("y")

    @property
    def z(self) -> np.ndarray:
        """Z positions in grid units."""
        return self._position("z")

    @property
    def x_si(self) -> np.ndarray:
        """X positions in SI units."""
        return self.axisunit.reverse(self.x)

    @property
    def y_si(self) -> np.ndarray:
        """Y positions in SI units."""
        return self.axisunit.reverse(self.y)

    @property
    def z_si(self) -> np.ndarray:
        """Z positions in SI units."""
        return self.axisunit.reverse(self.z)


class LiveData:
    """Receive the data of a running simulation.

    The simulation waits for a program that takes its data, so leaving the
    ``with`` block normally receives and drops what is still to come, and an
    exception that leaves it ends the whole job.

    Parameters
    ----------
    name : str
        Name of this program in ``[export.programs]``.
    directory : Path or str, optional
        Directory of the input file.
    inpfilename, input_path : Path or str, optional
        Input file, found in the same way as by :class:`~emout.Emout`.

    Examples
    --------
    >>> with emout.LiveData("viewer") as data:
    ...     for frame in data.stream("phi"):
    ...         frame.plot(savefilename=f"phi_{frame.step:08d}.png")
    """

    def __init__(
        self,
        name: str,
        directory: Union[Path, str] = "./",
        *,
        inpfilename: Union[Path, str] = "plasma.inp",
        input_path: Union[Path, str, None] = None,
    ):
        try:
            from cotocoa import Context
        except ImportError as exc:
            raise ImportError(
                "emout.LiveData needs cotocoa 0.4.0 or later (Python 3.10 or later), which is not on PyPI: "
                "pip install git+https://github.com/Nkzono99/cotocoa.git"
            ) from exc

        self.name = name
        self._inspector = DirectoryInspector(directory, inpfilename=inpfilename, input_path=input_path)
        if self.inp is None:
            raise FileNotFoundError(
                f"No input file of the simulation in {self._inspector._input_directory}; give directory or input_path"
            )
        self._loader = GridDataLoader(self._inspector, Emout.name2unit)
        self._context = Context(name)
        self._message = None

    @property
    def inp(self):
        """Input parameters, as ``Emout.inp``."""
        return self._inspector.inp

    @property
    def unit(self):
        """Unit translators, as ``Emout.unit``."""
        return self._inspector.unit

    @property
    def comm(self):
        """The mpi4py communicator of the ranks of this program."""
        return self._context.comm

    def __enter__(self) -> "LiveData":
        self._context.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            # The job ends below, before Python would show where the error is.
            traceback.print_exception(exc_type, exc, tb)
        else:
            self._complete()
            for message in self._context.receive():
                message.complete()
        self._context.__exit__(exc_type, exc, tb)

    def stream(self, port: Optional[str] = None) -> Iterator:
        """Iterate over the data as it arrives, until the simulation ends.

        A frame returns to the simulation when the loop asks for the next one.
        A frame that ``break`` leaves returns at the next ``stream()`` or at the
        end of the ``with`` block. All ranks of this program get every frame
        and must run the same loop.

        Parameters
        ----------
        port : str, optional
            Port to receive. Leave it out if this program has several ports,
            and tell the frames apart by ``frame.port``.

        Yields
        ------
        Data, ParticleSnapshot or LiveValues
            One frame with ``name``, ``step``, ``time`` and ``port``. It may be
            kept and changed.
        """
        self._complete()
        for message in self._context.receive(port):
            self._message = message
            yield self._frame(message)
            self._complete()

    def _complete(self) -> None:
        # Not when the generator is closed: that also happens while an exception
        # leaves the loop, and complete() waits for the other ranks.
        message, self._message = self._message, None
        if message is not None:
            message.complete()

    def _frame(self, message):
        name = self._quantity(message)
        return self._rows(message, name) if message.form == "rows" else self._grid(message, name)

    def _quantity(self, message) -> str:
        """Return the name that the source of a message has in Emout."""
        name = message.source.partition(".")[2]
        if not name:
            # The message only names the program; the input file has the rest.
            toml = self._inspector.toml
            connections = toml.to_dict().get("export", {}).get("connections", []) if toml is not None else []
            sources = {c.get("from", "") for c in connections if c.get("to") == f"{self.name}.{message.port}"}
            name = sources.pop().rpartition(".")[2] if len(sources) == 1 else message.port
        return re.sub(r"^particles(\d+)$", r"p\1", _ALIASES.get(name, name))

    def _rows(self, message, name: str) -> ParticleSnapshot:
        units = particle_units(self.unit) if self.unit is not None else {}
        fields = {}
        for column in message.columns:
            values = np.array(message.column(column))
            fields[column] = ParticleData(values, valunit=units.get(column), name=column)
            if values.dtype.kind == "i":
                fields[column].values = values  # a float has too few digits for an id
        frame = ParticleSnapshot(fields)
        frame.name, frame.step, frame.time, frame.port = name, message.step, message.time, message.port
        return frame

    def _grid(self, message, name: str) -> Union[Data, LiveValues]:
        tunit, axisunit, valunit = self._loader.units(name)
        positions = message.coordinates
        if message.form == "array":
            positions = {a: o + np.arange(n) for a, o, n in zip(message.axes, message.offset, message.shape)}

        if not set(message.axes) <= set("xyz"):
            return LiveValues(
                np.array(message.array).reshape(() if message.axes == ("value",) else message.shape),
                name=name,
                valunit=valunit,
                axisunit=axisunit,
                coordinates=positions,
                step=message.step,
                time=message.time,
                port=message.port,
            )

        interval = output_interval(self.inp)
        index, rest = divmod(message.step, interval)
        # The time axis counts saved outputs. A step between two of them has a fraction.
        slices = {"tslice": slice(index + rest / interval, index + 1, 1) if rest else slice(index, index + 1, 1)}
        size = dict(zip(message.grid_axes, message.grid_shape))
        for axis in "zyx":
            at = positions.get(axis)
            if at is None:  # reduced: the whole axis, as after mean(axis=..., keep_metadata=True)
                slices[f"{axis}slice"] = slice(0, size.get(axis, 1), 1)
            else:
                stride = int(at[1] - at[0]) if len(at) > 1 else 1
                slices[f"{axis}slice"] = slice(int(at[0]), int(at[-1]) + 1, stride)

        axes = [axis for axis in "zyx" if axis in message.axes]
        frame = data_from_array(
            np.array(message.array.transpose([message.axes.index(axis) for axis in axes]), order="C"),
            name=name,
            slice_axes=["tzyx".index(axis) for axis in axes],
            axisunits=[tunit] + [axisunit] * 3,
            valunit=valunit,
            local_data_policy=LOCAL_DATA_POLICY_ALLOW,
            emout_inp=self.inp,
            emout_unit=self.unit,
            **slices,
        )
        frame._mark_values_derived()  # there is no file to read them from again
        frame.port = message.port
        return frame
