# Data of a Running Simulation (`emout.LiveData`)

`emout.LiveData` receives data from a running EMSES simulation in the same types as the HDF5 output.
The same analysis function works on data of the running simulation and on saved output.

## Requirements

- An [EMSES](https://github.com/Nkzono99/MPIEMSES3D) that reads `[export]` from `plasma.toml`
- Python 3.10 or later and [CoToCoA](https://github.com/Nkzono99/cotocoa) 0.4.0 or later, which carries the data (it is not on PyPI; install it from GitHub)

```bash
pip install git+https://github.com/Nkzono99/cotocoa.git
export COTOCOA_LIBRARY=/path/to/cotocoa/build/libcotocoa.so
```

Build `libcotocoa.so` and mpi4py with the MPI that EMSES uses. See
[Installing CoToCoA](https://github.com/Nkzono99/cotocoa/blob/main/docs/INSTALL.md) for the steps.

## Quick Start

In `plasma.toml`, name the program that receives the data and what to send.

```toml
[export.programs.viewer]
command = "python viewer.py"
ranks = 1

[[export.connections]]
from = "phisp"        # EMSES field
to = "viewer.phi"     # program.port
every = 100
selection = { z = 64 }
```

Put `viewer.py` in the directory of `plasma.toml`.

```python
import emout

def plot(frame):
    frame.plot(savefilename=f"phi_{frame.step:08d}.png")

with emout.LiveData("viewer") as data:
    for frame in data.stream("phi"):
        plot(frame)
```

Running EMSES starts `viewer.py` as well, and the `for` loop ends when the simulation ends.
The argument of `LiveData` is the name given in `[export.programs]`.

`frame` is the same `Data2d` as `emout.Emout("output_dir").phisp[t, 64, :, :]`.
After the simulation, use the same function on the saved output.

```python
for frame in emout.Emout("output_dir").phisp[:, 64, :, :]:
    plot(frame)
```

## Types of the Data

The settings of `[[export.connections]]` decide the type.

| Setting | Type | The same after the simulation (`p = data.phisp`) |
| --- | --- | --- |
| none | `Data3d` | `p[t]` |
| `selection = { x = [10, 50, 2] }` (range and stride) | `Data3d` | `p[t, :, :, 10:51:2]` |
| `selection = { z = 64 }` | `Data2d` | `p[t, 64, :, :]` |
| `selection = { y = 32, z = 64 }` | `Data1d` | `p[t, 64, 32, :]` |
| `reduce = { op = "mean", over = ["z"] }` | `Data1d` / `Data2d` of the remaining axes | `p[:].mean(axis="z", keep_metadata=True)[t]` |
| particles (`from = "particles1"`) | `ParticleSnapshot` | `data.p1[t]` |
| `points`, `line` | `LiveValues` | none |
| `selection` that fixes all three axes, or `reduce = "max"` etc. over the whole grid | `LiveValues` | one number |

Axis order is `(z, y, x)`, as in saved output. A quantity with `dtype = "float32"` arrives as `float32`.
You may keep the arrays and change them.

Every type has these attributes.

| Attribute | Meaning |
| --- | --- |
| `frame.name` | Name of the quantity in `Emout` (`phisp`, `nd1p`, `p1`, …) |
| `frame.step` | Step number of the simulation |
| `frame.time` | Time in EMSES units (`step * dt`). `data.unit.t.reverse(frame.time)` gives seconds |
| `frame.port` | Name of the port that received it. Only data of a running simulation has it |
| `frame.reduce` | Operation of `reduce` (`"max"`, `"mean"`, …), or `None`. Only grid data of a running simulation has it |

`step`, `time` and `t_si` (seconds) of `Data1d` to `Data3d` also work on data read from saved output.
`t` counts the HDF5 outputs, so it has a fraction at a step that HDF5 does not save.

The data does not tell the range of an axis that `reduce` removed.

## Particles

```python
with emout.LiveData("viewer") as data:
    for electrons in data.stream("electrons"):
        electrons.vx.val_si.to_series().hist(bins=200)
        electrons.xvx()                      # Phase space (x, vx)
        fast = electrons.tid.values[abs(electrons.vx.values) > 10]
```

With `columns`, only those columns are there. `tid.values` holds 64-bit integers.

## Points, Lines and Single Numbers

`LiveValues` has the values as `values` and `val_si`, and their positions on the grid as `x`, `y`, `z` and `x_si`, `y_si`, `z_si`.

```python
import matplotlib.pyplot as plt

times, tops = [], []
with emout.LiveData("viewer") as data:
    for frame in data.stream():
        if frame.port == "line":
            plt.plot(frame.z_si, frame.val_si)
        elif frame.port == "top":            # reduce = "max"
            times.append(data.unit.t.reverse(frame.time))
            tops.append(float(frame.val_si))
```

`float(frame)` returns a single number. There is no position on an axis that was reduced.

## Several Ports

A program with two or more ports calls `stream()` without a port and tells the data apart by `frame.port`.
The order of arrival is not fixed, so match quantities that belong together by `step`.
Send only one quantity to a port. The name and the unit of mixed quantities are not known.

```python
parts = {}
with emout.LiveData("viewer") as data:
    for frame in data.stream():              # Ports ex and ez
        parts.setdefault(frame.step, {})[frame.port] = frame
        if len(parts[frame.step]) == 2:
            pair = parts.pop(frame.step)
            emout.VectorData2d([pair["ex"], pair["ez"]], name="exz").plot()
```

## Keeping the Simulation Going

- **EMSES waits for slow processing.** The work on one frame counts as done when the `for` loop asks for the next.
  Raise `every`, or do heavy work outside the `with` block.
- **EMSES goes on after `break`.** Leaving the `with` block receives and drops the rest of the data, so the line
  after `with` runs once the simulation has ended. Calling `stream()` again inside `with` continues where the loop stopped.
- **An exception that leaves the `with` block stops the whole job, including EMSES.** Use `try` / `except` inside the loop
  around work, such as plotting, whose failure should not stop the simulation.

```python
with emout.LiveData("viewer") as data:
    for frame in data.stream("phi"):
        try:
            plot(frame)
        except Exception as error:
            print(f"step {frame.step}: {error}")
```

## Analysis on Several Processes

With `ranks` of 2 or more, every rank gets the same data. `data.comm` is an mpi4py communicator of
the ranks of this program only. Run the same loop on all ranks, and `break` at the same place.

```python
with emout.LiveData("viewer") as data:
    rank, size = data.comm.Get_rank(), data.comm.Get_size()
    for frame in data.stream("volume"):
        part = frame[rank::size].val_si.sum()
        total = data.comm.reduce(part)
```

## Input File

Unit conversion uses `plasma.toml` or `plasma.inp` in the working directory.
Give another place or name with the same arguments as for `Emout`.

```python
emout.LiveData("viewer", "/path/to/run")
emout.LiveData("viewer", input_path="/path/to/run/case1.toml")
```

Without a unit conversion key in the input, plots stay in EMSES units, as with `Emout`.

## Related Pages

- [Plotting](plotting.md)
- [Unit conversion](units.md)
- [Quick start](quickstart.md)
