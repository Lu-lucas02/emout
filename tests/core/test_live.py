"""LiveData against saved output, with a stand-in for the cotocoa package."""

import pickle
import sys
from types import ModuleType, SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pytest

import emout
from emout.core.data import Data1d, Data2d, Data3d, ParticleData
from emout.core.data.particle_data_series import ParticleSnapshot
from emout.core.live import LiveValues

NX, NY, NZ = 6, 5, 4
INTERVAL = 10  # steps between two saved outputs
DT = 0.002
INPUT = f"""
[meta.unit_conversion]
dx = 0.5
to_c = 10000.0

[jobcon]
nstep = 100

[digcon]
field_output_interval = {INTERVAL}

[tmgrid]
dt = {DT}
nx = {NX}
ny = {NY}
nz = {NZ}

[[species]]
wp = 2.0
qm = -1.0

[export.programs.viewer]
command = "python viewer.py"
ranks = 1

[[export.connections]]
from = "potential"
to = "viewer.phi"
every = 10
selection = {{ z = 2, x = [1, 5, 2] }}
"""
IDS = (np.int64(40) << 48) + np.arange(7)  # differ only beyond the digits of a float64


def field(name, step):
    """A grid quantity as (x, y, z), the order in which the simulation sends it."""
    x, y, z = np.indices((NX + 1, NY + 1, NZ + 1))
    return 100.0 * step + 10 * x - y + 0.25 * z * z + len(name)


def particles(step):
    n = np.arange(len(IDS), dtype=float)
    return {"x": n * 0.5 + step, "vx": -n, "tid": IDS}


class Message:
    """What CoToCoA hands over: read-only, first axis fastest, positions as floats."""

    def __init__(self, port, step, array, *, source, axes, form="grid", coordinates=None, offset=None, table=None):
        self.port, self.step, self.time, self.source_port, self.form = port, step, step * DT, source, form
        self.reduce = None
        self.array = np.array(array, order="F")
        self.array.flags.writeable = False
        self.shape, self.axes, self.offset = self.array.shape, axes, offset
        self.coordinates = {axis: np.asarray(at, dtype=float) for axis, at in (coordinates or {}).items()}
        grid = form == "grid"
        self.grid_shape, self.grid_axes = ((NX + 1, NY + 1, NZ + 1), ("x", "y", "z")) if grid else ((), ())
        self.table, self.columns = table, tuple(table or ())
        self.completed = 0
        self.answer = None

    def column(self, name):
        return self.table[name]

    def complete(self):
        assert not self.completed, "completed twice"
        self.completed += 1


def grid(port, step, *, name="phisp", select=None, reduce=None, dtype=None):
    """Extract a frame as a connection with ``selection`` and ``reduce`` does."""
    array, axes, coordinates = field(name, step), [], {}
    index = []
    for axis, size in zip("xyz", array.shape):
        at = (select or {}).get(axis, slice(0, size))
        index.append(at)
        if reduce is None or axis not in reduce[1]:
            coordinates[axis] = [at] if isinstance(at, int) else np.arange(size)[at]
        if not isinstance(at, int) and axis in coordinates:
            axes.append(axis)
    if reduce is not None:
        array = array[tuple(slice(i, i + 1) if isinstance(i, int) else i for i in index)]
        array = getattr(array, reduce[0])(axis=tuple("xyz".index(axis) for axis in reduce[1]))
    else:
        array = array[tuple(index)]
    if not axes:
        array, axes = np.reshape(array, (1,)), ["value"]
    message = Message(
        port, step, np.asarray(array, dtype=dtype), source=name, axes=tuple(axes), coordinates=coordinates
    )
    message.reduce = reduce and reduce[0]
    return message


def rows(port, step, dtype=float, columns=("x", "vx", "tid")):
    table = {c: v if c == "tid" else v.astype(dtype) for c, v in particles(step).items() if c in columns}
    for values in table.values():
        values.flags.writeable = False
    array = np.stack([v.astype(dtype) for v in table.values()], axis=1)
    return Message(port, step, array, source="particles1", axes=("row", "column"), form="rows", table=table)


def question(port, step, *, name="e0", shape=(3,), axes=("axis_0",), coordinates=None):
    """Ask for a value: a message without an array. Without coordinates, as cotocoa did before selections of inputs."""
    offset = (0,) * len(shape)
    message = Message(port, step, np.empty(shape), source=name, axes=axes, form="array", offset=offset)
    message.coordinates = {axis: np.asarray(at, dtype=float) for axis, at in (coordinates or {}).items()}
    message.array = None
    return message


@pytest.fixture
def cotocoa(monkeypatch):
    """Replace the package. ``state.messages`` is what the simulation sends."""
    state = SimpleNamespace(messages=[], opened=0, closed=0, aborted=None)

    class Context:
        def __init__(self, name):
            self.name, self.comm, self.active, self.left = name, None, None, None

        def open(self):
            self.comm, self.left = "comm of " + self.name, list(state.messages)
            state.opened += 1

        def receive(self, name=None):
            if name is not None and any(m.port != name for m in state.messages):
                raise RuntimeError(f"receive {name}: this program also gets other ports")
            while True:
                if self.active is not None and not self.active.completed:
                    raise RuntimeError("receive: complete the previous message first")
                if not self.left:
                    return
                self.active = self.left.pop(0)
                yield self.active

        def __exit__(self, exc_type, exc, tb):
            if exc_type:
                state.aborted = f"{exc_type.__name__}: {exc}"  # the real one shows the traceback and ends the job
                return
            assert not self.left and self.active.completed, "close before the end of the stream"
            state.closed += 1

    class App:
        """One process; the real one with several is tested in cotocoa."""

        def __init__(self, name, *, frame, queue):
            self.name, self.frame, self.queue, self.handlers = name, frame, queue, []

        def each(self, *ports):
            return lambda function: self.handlers.append((ports, function)) or function

        def provide(self, port):
            return self.each(port)

        @staticmethod
        def on(*sources):
            return lambda method: setattr(method, "sources", sources) or method

        def register(self, cls, *args, **kwargs):
            made = cls(*args, **kwargs)
            self.object = made
            self.handlers += [(m.sources, m) for m in map(made.__getattribute__, dir(made)) if hasattr(m, "sources")]
            return cls

        def run(self):
            for message in state.messages:
                for ports, handler in self.handlers:
                    if message.port in ports:
                        message.answer = handler(self.frame(message))
                message.complete()
            return [self.object.finish()] if hasattr(self, "object") else []

    module = ModuleType("cotocoa")
    module.Context, module.App = Context, App
    monkeypatch.setitem(sys.modules, "cotocoa", module)
    return state


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A directory with the input file and saved output of steps 0, 10 and 20."""
    (tmp_path / "plasma.toml").write_text(INPUT, encoding="utf-8")
    for name in ("phisp", "phibk", "ex", "ez", "nd1p"):
        with h5py.File(tmp_path / f"{name}00_0000.h5", "w") as h5:
            group = h5.create_group(name)
            for i in range(3):
                group[f"{i:04}"] = field(name, i * INTERVAL).T
    for name in ("x", "vx", "tid"):
        with h5py.File(tmp_path / f"p1{name}00_0000.h5", "w") as h5:
            group = h5.create_group(f"p1{name}")
            for i in range(3):
                group[f"{name}{i:04}"] = particles(i * INTERVAL)[name]
    monkeypatch.chdir(tmp_path)
    return tmp_path


def receive(cotocoa, *messages, port=None):
    cotocoa.messages = list(messages)
    with emout.LiveData("viewer") as data:
        frames = list(data.stream(port))
    assert all(m.completed == 1 for m in messages) and cotocoa.closed == 1
    return frames


def assert_same_data(live, saved):
    assert type(live) is type(saved)
    assert live.name == saved.name and live.use_axes == saved.use_axes and live.dtype == saved.dtype
    np.testing.assert_array_equal(np.asarray(live), np.asarray(saved))
    for axis in ("t", "z", "y", "x", "t_si", "z_si", "y_si", "x_si"):
        np.testing.assert_array_equal(getattr(live, axis), getattr(saved, axis), err_msg=axis)
    assert str(live.valunit) == str(saved.valunit) and str(live.axisunits) == str(saved.axisunits)
    assert live.step == saved.step and live.time == saved.time and live.inp.nx == saved.inp.nx
    assert live.flags.writeable


@pytest.mark.parametrize("name", ["phisp", "phibk", "ex", "nd1p"])
@pytest.mark.parametrize(
    "select, index",
    [
        ({}, ()),
        ({"z": 2}, (2,)),
        ({"y": 3}, (slice(None), 3)),
        ({"x": 1}, (slice(None), slice(None), 1)),
        ({"x": 4, "y": 0}, (slice(None), 0, 4)),
        ({"y": 5, "z": 4}, (4, 5)),
        ({"x": slice(1, 6, 2), "z": slice(1, 3)}, (slice(1, 3), slice(None), slice(1, 6, 2))),
        ({"x": slice(1, 6, 2), "z": 1}, (1, slice(None), slice(1, 6, 2))),
        ({"y": slice(2, 3)}, (slice(None), slice(2, 3))),
    ],
)
def test_selection_is_the_saved_slice(run, cotocoa, name, select, index):
    saved = getattr(emout.Emout(run), name)
    frames = receive(cotocoa, *(grid("phi", i * INTERVAL, name=name, select=select) for i in range(3)), port="phi")
    assert [type(f) for f in frames] == [{1: Data1d, 2: Data2d, 3: Data3d}[saved[(0, *index)].ndim]] * 3
    for i, frame in enumerate(frames):
        assert_same_data(frame, saved[(i, *index)])
        assert frame.port == "phi" and frame.step == i * INTERVAL and frame.flags.c_contiguous


def test_frame_behaves_like_saved_data(run, cotocoa):
    saved = emout.Emout(run).phisp[1, :, 2, :]
    (frame,) = receive(cotocoa, grid("phi", INTERVAL, select={"y": 2}))
    assert_same_data(frame[1:, 2], saved[1:, 2])
    np.testing.assert_array_equal(np.asarray(frame.val_si), np.asarray(saved.val_si))
    assert frame.val_si.step == INTERVAL
    for data in (frame, saved):
        fig, ax = plt.subplots()
        data.plot(ax=ax)
        assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("x [m]", "z [m]", "phisp [V]")
        assert ax.images[0].get_extent() == pytest.approx((0, NX * 0.5, 0, NZ * 0.5))
        plt.close(fig)
    frame[frame > 1000] = 0
    assert frame.max() <= 1000


def test_one_function_for_running_and_saved_data(run, cotocoa):
    def analyse(frame):
        return frame.name, frame.step, frame.time, float(frame.t_si[0]), frame.x_si[int(frame.val_si[2].argmax())]

    live = receive(cotocoa, *(grid("phi", i * INTERVAL, select={"z": 2}) for i in range(3)), port="phi")
    saved = emout.Emout(run).phisp[:, 2, :, :]
    assert [analyse(f) for f in live] == [analyse(f) for f in saved]
    assert [f.step for f in saved] == [0, 10, 20]


def test_frames_can_be_pickled(run, cotocoa):
    frame, electrons = receive(cotocoa, grid("phi", INTERVAL, select={"z": 2}), rows("electrons", INTERVAL))
    saved = emout.Emout(run).phisp[1, 2]
    for data in (frame, saved):
        assert_same_data(pickle.loads(pickle.dumps(data)), saved)
    assert pickle.loads(pickle.dumps(frame)).port == "phi"
    assert pickle.loads(pickle.dumps(electrons)).step == INTERVAL


def test_components_make_a_vector(run, cotocoa):
    messages = [grid(name, INTERVAL, name=name, select={"y": 2}) for name in ("ex", "ez")]
    vector = emout.VectorData2d(receive(cotocoa, *messages), name="exz")
    saved = emout.Emout(run).exz[1, :, 2, :]
    for axis in "xz":
        assert_same_data(vector.components[axis], saved.components[axis])


def test_step_between_saved_outputs(run, cotocoa):
    frames = receive(cotocoa, *(grid("phi", step, select={"z": 0}) for step in (9, 13, 1000003)))
    assert [f.step for f in frames] == [9, 13, 1000003]
    assert [f.t.tolist() for f in frames] == [[0.9], [1.3], [100000.3]]
    unit = emout.Emout(run).unit
    for frame in frames:
        assert frame.t_si == pytest.approx([unit.t.reverse(frame.step * DT)])
        assert frame.time == pytest.approx(frame.step * DT)
        assert frame[1:].step == frame.step
        assert frame.masked(np.asarray(frame) < 0).val_si.gifplot(axis=0, action="frames") is not None


def test_float32_is_kept(run, cotocoa):
    (frame,) = receive(cotocoa, grid("phi", 0, dtype=np.float32))
    assert frame.dtype == np.float32


def test_reduction_over_some_axes_keeps_the_others(run, cotocoa):
    saved = emout.Emout(run).phisp[:]
    frames = receive(
        cotocoa,
        grid("mean", 2 * INTERVAL, reduce=("mean", "y")),
        grid("profile", 2 * INTERVAL, reduce=("mean", "xy")),
    )
    assert_same_data(frames[0], saved.mean(axis="y", keep_metadata=True)[2])
    assert_same_data(frames[1], saved.mean(axis=("x", "y"), keep_metadata=True)[2])


def test_points_and_line(run, cotocoa):
    at = {"x": [0, 1.5, 3], "y": [1, 1, 1], "z": [4, 2, 0]}
    message = Message("line", 7, [1.0, 2.0, 4.0], source="potential", axes=("point",), coordinates=at)
    (line,) = receive(cotocoa, message)
    unit = emout.Emout(run).unit
    assert isinstance(line, LiveValues)
    assert (line.name, line.step, line.time, line.port) == ("phisp", 7, 7 * DT, "line")
    np.testing.assert_array_equal(line.val_si, unit.phi.reverse(np.array([1.0, 2.0, 4.0])))
    for axis in "xyz":
        np.testing.assert_array_equal(getattr(line, axis), at[axis])
        np.testing.assert_array_equal(getattr(line, f"{axis}_si"), unit.length.reverse(np.array(at[axis], float)))
    assert np.max(line) == 4 and line.valunit.unit == "V"


def test_single_numbers(run, cotocoa):
    probe, top = receive(
        cotocoa,
        grid("probe", INTERVAL, select={"x": 4, "y": 0, "z": 3}),
        grid("top", INTERVAL, name="nd1p", reduce=("max", "xyz")),
    )
    saved = emout.Emout(run)
    assert float(probe) == saved.phisp[1, 3, 0, 4] and probe.values.shape == ()
    assert probe.val_si == saved.unit.phi.reverse(float(probe))
    assert [probe.x, probe.y, probe.z] == [4, 0, 3]
    assert float(top) == saved.nd1p[1].max() and top.name == "nd1p" and top.valunit.unit == "/cc"
    assert (probe.reduce, top.reduce) == (None, "max")
    with pytest.raises(AttributeError, match="no position on the x axis"):
        top.x


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_particles_are_the_saved_snapshot(run, cotocoa, dtype):
    saved = emout.Emout(run).p1[1]
    (frame,) = receive(cotocoa, rows("electrons", INTERVAL, dtype))
    assert type(frame) is ParticleSnapshot and list(frame.keys()) == ["x", "vx", "tid"]
    assert (frame.name, frame.step, frame.time, frame.port) == ("p1", INTERVAL, INTERVAL * DT, "electrons")
    for column in ("x", "vx"):
        live = getattr(frame, column)
        assert type(live) is ParticleData and live.name == column
        np.testing.assert_array_equal(live.values, getattr(saved, column).values)
        np.testing.assert_array_equal(live.val_si.values, getattr(saved, column).val_si.values)
    assert frame.tid.values.dtype == np.int64 and np.array_equal(frame.tid.values, IDS)
    assert frame.tid.valunit is None and saved.tid.valunit is None
    fig, ax = plt.subplots()
    assert frame.xvx(ax=ax).get_xlabel() == "x [m]"
    plt.close(fig)


def test_particles_without_rows_or_with_some_columns(run, cotocoa):
    message = rows("electrons", 0, columns=("vx",))
    message.table = {"vx": np.empty(0)}
    (frame,) = receive(cotocoa, message)
    assert list(frame.keys()) == ["vx"] and len(frame.vx) == 0


def test_array_of_one_rank(run, cotocoa):
    """Context.send gives the place of the array by its offset instead of positions."""
    whole = field("phisp", 0)
    piece = Message("phi", 0, whole[2:5, :, 1:3], source="phisp", axes=("x", "y", "z"), form="array", offset=(2, 0, 1))
    (frame,) = receive(cotocoa, piece)
    assert_same_data(frame, emout.Emout(run).phisp[0, 1:3, :, 2:5])


def test_several_ports_arrive_in_order(run, cotocoa):
    messages = [grid("phi", 0, select={"z": 2}), rows("electrons", 0), grid("phi", 10, select={"z": 2})]
    assert [f.port for f in receive(cotocoa, *messages)] == ["phi", "electrons", "phi"]


def test_one_of_several_ports_is_an_error(run, cotocoa):
    cotocoa.messages = [grid("phi", 0), rows("electrons", 0)]
    with pytest.raises(RuntimeError, match="also gets other ports"):
        with emout.LiveData("viewer") as data:
            next(data.stream("phi"))


def test_frame_is_completed_when_the_loop_moves_on(run, cotocoa):
    cotocoa.messages = messages = [grid("phi", step) for step in range(3)]
    with emout.LiveData("viewer") as data:
        assert data.comm == "comm of viewer" and data.unit.dx == 0.5 and data.inp.nz == NZ
        for i, frame in enumerate(data.stream("phi")):
            assert [m.completed for m in messages] == [1] * i + [0] * (3 - i)


def test_break_drops_the_rest_without_ending_the_job(run, cotocoa):
    cotocoa.messages = messages = [grid("phi", step) for step in range(5)]
    with emout.LiveData("viewer") as data:
        for frame in data.stream("phi"):
            break
        assert next(data.stream("phi")).step == 1  # goes on where the loop stopped
        assert [m.completed for m in messages] == [1, 0, 0, 0, 0]
    assert all(m.completed for m in messages) and cotocoa.closed == 1 and cotocoa.aborted is None


def test_exception_ends_the_job(run, cotocoa):
    cotocoa.messages = messages = [grid("phi", step) for step in range(3)]
    with pytest.raises(ZeroDivisionError):
        with emout.LiveData("viewer") as data:
            for frame in data.stream("phi"):
                frame.step / 0
    assert cotocoa.aborted.startswith("ZeroDivisionError") and not cotocoa.closed
    assert not any(m.completed for m in messages)  # completing would wait for the other ranks


def test_without_unit_conversion(run, cotocoa):
    text = INPUT.replace("[meta.unit_conversion]\ndx = 0.5\nto_c = 10000.0\n", "")
    (run / "other.toml").write_text(text, encoding="utf-8")
    cotocoa.messages = [grid("phi", 10, select={"z": 2}), rows("electrons", 10), grid("top", 10, reduce=("max", "xyz"))]
    with emout.LiveData("viewer", input_path=run / "other.toml") as data:
        plane, electrons, top = data.stream()
    assert plane.valunit is None and plane.step == 10 and plane.t.tolist() == [1]
    assert electrons.x.valunit is None
    with pytest.raises(ValueError, match="valunit"):
        top.val_si
    fig, ax = plt.subplots()
    plane.plot(ax=ax)
    assert ax.get_xlabel() == "x"
    plt.close(fig)


def test_missing_input_file(tmp_path, cotocoa):
    with pytest.raises(FileNotFoundError, match="input_path"):
        emout.LiveData("viewer", tmp_path)
    assert not cotocoa.opened


def test_missing_cotocoa(run, monkeypatch):
    monkeypatch.setitem(sys.modules, "cotocoa", None)
    with pytest.raises(ImportError, match="github.com/Nkzono99/cotocoa"):
        emout.LiveData("viewer")


def test_app_gives_the_frames_of_live_data(run, cotocoa):
    cotocoa.messages = [grid("phi", 10, select={"z": 2}), rows("electrons", 10), grid("phi", 20, select={"z": 2})]
    app = emout.LiveApp("viewer", queue=3)
    assert app._app.name == "viewer" and app._app.queue == 3 and app.inp.nx == NX and app.unit is not None
    drawn = []

    @app.each("phi")
    def draw(frame):
        drawn.append(frame)

    @app.register
    class History:
        def __init__(self):
            self.frames = []

        @app.on("phi")
        def plane(self, frame):
            frame[:] = 0  # its own copy
            self.frames.append(frame.step)

        @app.on("electrons")
        def electrons(self, frame):
            self.frames.append(len(frame.x.val_si.to_series()))

        def finish(self):
            return self.frames

    assert app.run() == [[10, len(IDS), 20]]
    saved = emout.Emout(run).phisp
    for frame, index in zip(drawn, (1, 2)):
        assert_same_data(frame, saved[index, 2])


@pytest.mark.parametrize("positions", [{"axis_0": [0, 1, 2]}, None])
def test_app_gives_values_to_the_simulation(run, cotocoa, positions):
    at = {"x": [2, 3, 4], "y": [5], "z": [0, 1]}
    part = question("model_phi", 5, name="phi", shape=(3, 2), axes=("x", "z"), coordinates=at)
    whole = question("all_phi", 5, name="phi", shape=(3, 1, 2), axes=("x", "y", "z"))
    cotocoa.messages = [question("wave", 4, coordinates=positions), part, whole]
    app = emout.LiveApp("viewer")

    @app.provide("wave")
    def wave(now):
        assert (now.name, now.port, now.step, now.time, now.shape) == ("e0", "wave", 4, 4 * DT, (3,))
        assert now.coordinates == {}
        with pytest.raises(AttributeError, match="no position on the x axis"):
            now.x
        return app.unit.E.trans(np.array([2.0, 0, 0]))

    @app.provide("model_phi")
    def potential(now):
        assert now.axes == ("x", "z") and now.shape == (3, 2)
        np.testing.assert_array_equal(now.x, [2, 3, 4])
        np.testing.assert_array_equal(now.y, [5])
        np.testing.assert_allclose(now.z_si, [0, 0.5])
        assert now.x.dtype.kind == "i"
        return now.x[:, None] + now.z

    @app.provide("all_phi")
    def everywhere(now):
        assert {axis: list(at) for axis, at in now.coordinates.items()} == {"x": [0, 1, 2], "y": [0], "z": [0, 1]}
        return now.x[:, None, None] + now.z

    app.run()
    np.testing.assert_allclose(app.unit.E.reverse(cotocoa.messages[0].answer), [2, 0, 0])
    np.testing.assert_array_equal(part.answer, [[2, 3], [3, 4], [4, 5]])
    np.testing.assert_array_equal(whole.answer[:, 0], [[0, 1], [1, 2], [2, 3]])


def test_values_for_the_simulation_need_an_app(run, cotocoa, monkeypatch):
    cotocoa.messages = [question("wave", 4)]
    with pytest.raises(RuntimeError, match="takes e0 from wave: use emout.LiveApp"):
        receive(cotocoa, *cotocoa.messages)
    monkeypatch.delattr(sys.modules["cotocoa"].App, "provide")
    with pytest.raises(ImportError, match="newer cotocoa"):
        emout.LiveApp("viewer").provide("wave")


def test_app_needs_a_cotocoa_that_has_it(run, cotocoa, monkeypatch):
    monkeypatch.delattr(sys.modules["cotocoa"], "App")
    with pytest.raises(ImportError, match="newer cotocoa"):
        emout.LiveApp("viewer")
    assert emout.LiveData("viewer").name == "viewer"


@pytest.mark.parametrize("line, interval", [("ifdiag = 5", 5), ("", 1), ("ifdiag = 0", 1)])
def test_interval_of_saved_outputs(run, line, interval):
    text = INPUT.replace(f"field_output_interval = {INTERVAL}", line)
    (run / "plasma.toml").write_text(text, encoding="utf-8")
    data = emout.Emout(run)
    assert data.phisp[2, 0].step == 2 * interval
    assert data.phisp[2, 0].t_si == pytest.approx([data.unit.t.reverse(2 * interval * DT)])
    assert data.phisp[1:, 0, 0, 0].step.tolist() == [interval, 2 * interval]
