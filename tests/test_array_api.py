"""The core functions and the functional interface on JAX and PyTorch arrays.

The values are checked by test_regression_reference.py, which runs its core
and functional interface cases on these libraries too.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import magpylib as magpy
from magpylib._src.array_api_utils import cross, dot, padded_size
from magpylib._src.fields import field_BHfunc
from magpylib._src.fields.special_cel import _cel
from magpylib._src.utility import check_scipy_array_api_enabled

DATA = Path(__file__).parent / "testdata" / ("regression_reference" + ".npz")


@pytest.fixture(scope="module")
def reference():
    with np.load(DATA) as data:
        return dict(data)


@pytest.fixture(scope="module", params=["jax", "torch", "array_api_strict"])
def xp(request):
    """The array namespace of the library, computing in float64."""
    if request.param == "jax":
        jax = pytest.importorskip("jax")
        jax.config.update("jax_enable_x64", True)
        return jax.numpy
    return pytest.importorskip(request.param)


def _is_array(xp, val):
    return isinstance(val, type(xp.asarray(0.0)))


@pytest.mark.parametrize(
    "name", sorted(set(magpy.func.__all__) - {"cylinder_segment_field"})
)
def test_backend_output(name, xp, reference):
    """The functional interface returns an array of the input library, also
    when only one input is such an array and the others are lists."""
    prefix = f"func/{name}/B/broadcast|in|"
    inputs = {
        key.removeprefix(prefix): val.tolist()
        for key, val in reference.items()
        if key.startswith(prefix)
    }
    del inputs["orientations"]
    inputs["observers"] = xp.asarray(np.array(inputs["observers"]))
    out = getattr(magpy.func, name)("B", **inputs)
    assert _is_array(xp, out)
    assert str(out.dtype).endswith("float64")


@pytest.mark.parametrize(
    "name", sorted(set(magpy.core.__all__) - {"magnet_cylinder_segment_Hfield"})
)
def test_backend_output_core(name, xp, reference):
    """A core function returns an array of the input library."""
    prefix = f"core/{name}|in|"
    inputs = {
        key.removeprefix(prefix): xp.asarray(val)
        for key, val in reference.items()
        if key.startswith(prefix)
    }
    out = getattr(magpy.core, name)(**inputs)
    assert _is_array(xp, out)
    assert str(out.dtype).endswith("float64")


def test_backend_float32_warns(xp):
    """Other precision than float64 follows the input arrays, with a warning."""
    observers = xp.asarray([[1.0, 2.0, 3.0]], dtype=xp.float32)
    with pytest.warns(UserWarning, match="float32 instead of float64"):
        out = magpy.func.dipole_field("B", observers, (1.0, 0.0, 0.0), squeeze=False)
    assert str(out.dtype).endswith("float32")
    expected = magpy.func.dipole_field("B", np.asarray(observers), (1.0, 0.0, 0.0))
    np.testing.assert_allclose(np.asarray(out)[0], expected, rtol=1e-5)


def test_backend_numpy_scalar(xp):
    """A NumPy scalar is taken like a Python float, together with arrays of
    another library."""
    observers = xp.asarray(POINTS)
    out = magpy.func.sphere_field("B", observers, np.float64(1.0), (0.0, 0.0, 1.0))
    assert _is_array(xp, out)
    expected = magpy.func.sphere_field("B", POINTS, 1.0, (0.0, 0.0, 1.0))
    # rounding of the libraries apart, a float32 diameter would be off by 1e-8
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-13)


# torch looks for a Metal GPU on its first backward pass and warns on the
# virtual macOS machines of CI, which have none
@pytest.mark.filterwarnings("ignore:Skipping device Apple Paravirtual:UserWarning")
def test_backend_gradient(xp):
    """The field can be differentiated with respect to the observer."""
    if xp.__name__ == "array_api_strict":
        pytest.skip("array_api_strict has no automatic differentiation")
    position = [0.3, 0.4, 0.5]

    def field_z(observer):
        return magpy.func.sphere_field("B", observer, 1.0, (0.0, 0.0, 1.0))[2]

    if xp.__name__ == "torch":
        observer = xp.asarray(position, dtype=xp.float64).requires_grad_()
        (grad,) = xp.autograd.grad(field_z(observer), observer)
    else:
        import jax  # noqa: PLC0415

        grad = jax.grad(field_z)(xp.asarray(position))
    step = 1e-6 * np.eye(3)
    expected = [
        (field_z(np.array(position) + d) - field_z(np.array(position) - d)) / 2e-6
        for d in step
    ]
    np.testing.assert_allclose(np.asarray(grad), expected, rtol=1e-6)


def _jacobian(xp, func, point):
    """Jacobian of func at a point, by reverse mode differentiation."""
    if xp.__name__ == "torch":
        return np.asarray(xp.func.jacrev(func)(xp.asarray(point)))
    import jax  # noqa: PLC0415

    return np.asarray(jax.jacrev(func)(xp.asarray(point)))


def _jacobian_fd(func, point, step=1e-5):
    """Jacobian of func at a point, by central finite differences."""
    return np.stack(
        [(func(point + d) - func(point - d)) / (2 * step) for d in step * np.eye(3)],
        axis=-1,
    )


# SciPy's torch wrapper warns once when its Rotation gets a tensor that is
# differentiated in reverse mode
@pytest.mark.filterwarnings("ignore:torch.asarray. unspecified requires_grad")
@pytest.mark.filterwarnings("ignore:Skipping device Apple Paravirtual:UserWarning")
@pytest.mark.parametrize("radius", [0.0, 1e-12, 1e-7])
@pytest.mark.parametrize(
    "source",
    [
        ("circle_field", 2.0, 1e3),
        ("cylinder_field", (1.0, 2.0), (0.0, 0.0, 1.0)),
        ("cylinder_field", (1.0, 2.0), (0.3, -0.7, 0.0)),
        ("cylinder_field", (1.0, 2.0), (0.3, -0.7, 0.5)),
    ],
)
def test_backend_jacobian_on_axis(source, radius, xp):
    """The field of a circle and a cylinder can be differentiated on the axis
    and next to it, in- and outside of the cylinder, where the cylindrical
    coordinates of the observer cannot."""
    if xp.__name__ == "array_api_strict":
        pytest.skip("array_api_strict has no automatic differentiation")
    name, *inputs = source
    position = np.array((0.1, -0.2, 0.3))
    rotation = Rotation.from_rotvec((0.3, -0.2, 0.5))

    def field(observer):
        return getattr(magpy.func, name)(
            "B", observer, *inputs, positions=position, orientations=rotation
        )

    for z in (-2.5, -0.4, 0.7):
        point = position + rotation.apply((radius, 0.0, z))
        expected = _jacobian_fd(field, point)
        np.testing.assert_allclose(
            _jacobian(xp, field, point), expected, atol=1e-8 * np.abs(expected).max()
        )


# torch compiles its forward mode rules with the deprecated torch.jit.script
@pytest.mark.filterwarnings("ignore:`torch.jit.script` is:FutureWarning")
@pytest.mark.filterwarnings("ignore:Skipping device Apple Paravirtual:UserWarning")
@pytest.mark.parametrize(
    "point", [(1.0, 1.0, 3.0), (-1.0, 1.0, 3.0), (1.0, -1.0, -3.0), (3.0, 1.0, 1.0)]
)
def test_backend_jacobian_cuboid_edge_extension(point, xp):
    """The field of a cuboid can be differentiated on the extension of an
    edge, where it is smooth although terms of it are 0/0."""
    if xp.__name__ == "array_api_strict":
        pytest.skip("array_api_strict has no automatic differentiation")

    def field(observer):
        return magpy.func.cuboid_field("B", observer, (2.0, 2.0, 2.0), (0.1, 0.2, 1.0))

    point = np.array(point)
    expected = _jacobian_fd(field, point)
    if xp.__name__ == "torch":
        forward = np.asarray(xp.func.jacfwd(field)(xp.asarray(point)))
    else:
        forward = np.asarray(
            pytest.importorskip("jax").jacfwd(field)(xp.asarray(point))
        )
    for jacobian in (_jacobian(xp, field, point), forward):
        np.testing.assert_allclose(
            jacobian, expected, atol=1e-8 * np.abs(expected).max()
        )


@pytest.mark.filterwarnings("ignore:Skipping device Apple Paravirtual:UserWarning")
@pytest.mark.parametrize(
    "vertices",
    [
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)],  # first edge along x
        [(0.1, 0.2, 0.3), (1.0, -0.5, 0.2), (0.0, 1.0, -0.4)],
    ],
)
def test_backend_gradient_triangle_current_vertices(vertices, xp):
    """The field of a current triangle can be differentiated with respect to
    its vertices, also for edges along the axes."""
    if xp.__name__ == "array_api_strict":
        pytest.skip("array_api_strict has no automatic differentiation")
    observer = np.array((0.3, 0.4, 0.7))

    def field_sum(vertices, observer):
        return magpy.func.triangle_current_field(
            "H", observer, vertices, (1.0, 2.0, 0.0)
        ).sum()

    vertices = np.array(vertices)
    if xp.__name__ == "torch":
        verts = xp.asarray(vertices).requires_grad_()
        (grad,) = xp.autograd.grad(field_sum(verts, xp.asarray(observer)), verts)
    else:
        jax = pytest.importorskip("jax")
        grad = jax.grad(field_sum)(xp.asarray(vertices), xp.asarray(observer))
    steps = 1e-6 * np.eye(9).reshape(9, 3, 3)
    expected = np.reshape(
        [
            (field_sum(vertices + d, observer) - field_sum(vertices - d, observer))
            / 2e-6
            for d in steps
        ],
        (3, 3),
    )
    np.testing.assert_allclose(
        np.asarray(grad), expected, atol=1e-8 * np.abs(expected).max()
    )


@pytest.mark.filterwarnings("ignore:Skipping device Apple Paravirtual:UserWarning")
def test_backend_gradient_triangle_current_degenerate(xp):
    """A degenerate triangle, of field 0, leaves the gradient finite with
    respect to a parameter that it shares with another triangle."""
    if xp.__name__ == "array_api_strict":
        pytest.skip("array_api_strict has no automatic differentiation")
    triangle = np.array([(0.1, 0.2, 0.3), (1.0, -0.5, 0.2), (0.0, 1.0, -0.4)])
    collinear = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)])
    observers = np.array([(0.3, 0.4, 0.7)] * 2)

    def field_sum(shift, triangles, observers):
        return magpy.func.triangle_current_field(
            "H", observers, triangles + shift, (1.0, 2.0, 0.0)
        ).sum()

    triangles = np.stack((triangle, collinear))
    if xp.__name__ == "torch":
        shift = xp.zeros(3, dtype=xp.float64, requires_grad=True)
        out = field_sum(shift, xp.asarray(triangles), xp.asarray(observers))
        (grad,) = xp.autograd.grad(out, shift)
    else:
        jax = pytest.importorskip("jax")
        grad = jax.grad(field_sum)(
            xp.zeros(3), xp.asarray(triangles), xp.asarray(observers)
        )
    # the collinear triangle adds nothing
    expected = [
        (
            field_sum(d, triangle[np.newaxis], observers[:1])
            - field_sum(-d, triangle[np.newaxis], observers[:1])
        )
        / 2e-6
        for d in 1e-6 * np.eye(3)
    ]
    np.testing.assert_allclose(
        np.asarray(grad), expected, atol=1e-8 * np.abs(expected).max()
    )


JAX_INPUTS = {
    "circle_field": {"diameters": [2.0, 1.5], "currents": [1.0, 3.0]},
    "cuboid_field": {
        "dimensions": [(1.0, 2.0, 3.0), (2.0, 1.0, 1.0)],
        "polarizations": [(0.1, 0.2, 1.0), (1.0, 0.0, 0.3)],
    },
    "cylinder_field": {
        "dimensions": [(1.0, 2.0), (2.0, 1.0)],
        "polarizations": [(0.1, 0.2, 1.0), (1.0, 0.0, 0.3)],
    },
    "dipole_field": {"moments": [(0.1, 0.2, 1.0), (1.0, 0.0, 0.3)]},
    "polyline_field": {
        "segments_start": [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3)],
        "segments_end": [(1.0, 0.0, 0.0), (0.5, -0.4, 0.2)],
        "currents": [1.0, 3.0],
    },
    "sphere_field": {
        "diameters": [1.0, 2.0],
        "polarizations": [(0.1, 0.2, 1.0), (1.0, 0.0, 0.3)],
    },
    "tetrahedron_field": {
        "vertices": [[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]] * 2,
        "polarizations": [(0.1, 0.2, 1.0), (1.0, 0.0, 0.3)],
    },
    "triangle_charge_field": {
        "vertices": [[(0, 0, 0), (1, 0, 0), (0, 1, 0)]] * 2,
        "polarizations": [(0.1, 0.2, 1.0), (1.0, 0.0, 0.3)],
    },
    "triangle_current_field": {
        "vertices": [[(0, 0, 0), (1, 0, 0), (0, 1, 0)]] * 2,
        "current_densities": [(1.0, 2.0, 0.0), (-2.0, 1.0, 0.0)],
    },
}
OBSERVERS = np.array([(0.3, 2.1, 0.4), (-1.7, 0.6, 1.2)])


def test_jax_inputs_cover_func():
    assert set(JAX_INPUTS) == set(magpy.func.__all__) - {"cylinder_segment_field"}


STRENGTHS = ("polarizations", "moments", "currents", "current_densities")


@pytest.mark.filterwarnings("ignore:Skipping device Apple Paravirtual:UserWarning")
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True,
                reason="known limitation: the transversal polarization of a "
                "cylinder is computed as magnitude and direction, which have no "
                "derivative at 0",
            ),
        )
        if name == "cylinder_field"
        else name
        for name in JAX_INPUTS
    ],
)
def test_backend_jacobian_zero_strength(name, xp):
    """The field is linear in the strength of the source: its derivative with
    respect to the strength is the same at 0 as elsewhere."""
    if xp.__name__ == "array_api_strict":
        pytest.skip("array_api_strict has no automatic differentiation")
    inputs = dict(JAX_INPUTS[name])
    (key,) = set(inputs) & set(STRENGTHS)
    strength = np.asarray(inputs.pop(key), dtype=float)
    inputs = {k: xp.asarray(np.asarray(v, dtype=float)) for k, v in inputs.items()}

    def field(values):
        return getattr(magpy.func, name)(
            "B", xp.asarray(OBSERVERS), **inputs, **{key: values}
        )

    expected = _jacobian(xp, field, strength)
    np.testing.assert_allclose(
        _jacobian(xp, field, np.zeros_like(strength)),
        expected,
        rtol=1e-12,
        atol=1e-12 * np.abs(expected).max(),
    )


@pytest.mark.parametrize("name", JAX_INPUTS)
def test_jax_transformations(name):
    """The functional interface can be compiled and differentiated by the
    user: under jax.jit it gives the NumPy field, and the compiled gradient
    with respect to the observers is the finite difference of the field."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    func = getattr(magpy.func, name)
    inputs = {key: np.array(val, dtype=float) for key, val in JAX_INPUTS[name].items()}
    position = np.array((0.1, -0.2, 0.3))

    def field(observers, inputs):
        return func("B", observers, **inputs, positions=position)

    def norm(observers, inputs):
        return (field(observers, inputs) ** 2).sum()

    expected = field(OBSERVERS, inputs)
    arrays = {key: jax.numpy.asarray(val) for key, val in inputs.items()}
    observers = jax.numpy.asarray(OBSERVERS)
    np.testing.assert_allclose(
        jax.jit(field)(observers, arrays), expected, rtol=1e-10, atol=1e-20
    )

    # the observers are independent, so one step moves all of them at once
    slope = np.empty((2, 3))
    for axis, step in enumerate(1e-6 * np.eye(3)):
        ahead, behind = field(OBSERVERS + step, inputs), field(OBSERVERS - step, inputs)
        slope[:, axis] = ((ahead**2).sum(axis=1) - (behind**2).sum(axis=1)) / 2e-6
    for grad in (jax.grad(norm), jax.jit(jax.grad(norm))):
        np.testing.assert_allclose(
            grad(observers, arrays), slope, rtol=1e-5, atol=1e-9 * np.abs(slope).max()
        )


def test_jax_jit_above_chunk_rows(monkeypatch):
    """Inputs of more rows than a chunk are traced in one piece."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    monkeypatch.setattr("magpylib._src.fields.chunks.CHUNK_ROWS", 4)
    observers = np.random.default_rng(0).uniform(1, 2, (11, 3))

    def field(observers):
        return magpy.func.dipole_field("B", observers, (0.1, 0.2, 1.0))

    out = jax.jit(field)(jax.numpy.asarray(observers))
    np.testing.assert_allclose(out, field(observers), rtol=1e-12)


def test_backend_one_chunk(xp, monkeypatch):
    """Arrays of other libraries than NumPy are computed in one piece, also
    above the rows of a chunk."""
    monkeypatch.setattr("magpylib._src.fields.chunks.CHUNK_ROWS", 4)
    calls = []
    level1 = field_BHfunc._getBH_level1

    def spy(**kwargs):
        calls.append(kwargs["observers"].shape[0])
        return level1(**kwargs)

    monkeypatch.setattr(field_BHfunc, "_getBH_level1", spy)
    observers = np.random.default_rng(0).uniform(1, 2, (11, 3))
    out = magpy.func.dipole_field("B", xp.asarray(observers), (0.1, 0.2, 1.0))
    assert calls == [padded_size(11) if xp.__name__.startswith("jax") else 11]
    calls.clear()
    expected = magpy.func.dipole_field("B", observers, (0.1, 0.2, 1.0))
    assert sorted(calls) == [3, 4, 4]  # NumPy in chunks, on threads
    # rounding of the libraries apart
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-13)


def test_jax_jit_constant_inputs():
    """A jitted function without arguments, whose inputs are JAX arrays it
    closes over, gives the field: the inputs are padded, as they have values,
    and the result, which jax.jit traces, is cut back to the rows."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    n = 1000  # padded to 1024 rows
    observers = np.random.default_rng(0).uniform(1, 2, (n, 3))
    obs, moments = jax.numpy.asarray(observers), jax.numpy.ones((n, 3))
    out = jax.jit(lambda: magpy.func.dipole_field("B", obs, moments))()
    expected = magpy.func.dipole_field("B", observers, np.ones((n, 3)))
    np.testing.assert_allclose(out, expected, rtol=1e-12)

    # a core function with the instances along its second axis
    z = np.linspace(0.1, 1.0, n)
    inputs = [jax.numpy.asarray(val) for val in (z + 1, z, z, z)]
    out = jax.jit(lambda: magpy.core.current_circle_Hfield(*inputs))()
    expected = magpy.core.current_circle_Hfield(z + 1, z, z, z)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_backend_float32_elliptic(xp):
    """The iteration of the elliptic integrals converges in float32."""
    rng = np.random.default_rng(0)
    z0, r, z = rng.uniform(0.3, 2, (3, 37))
    expected = magpy.core.magnet_cylinder_axial_Bfield(z0, r, z)
    out = magpy.core.magnet_cylinder_axial_Bfield(
        *(xp.asarray(val, dtype=xp.float32) for val in (z0, r, z))
    )
    np.testing.assert_allclose(np.asarray(out), expected, atol=1e-6)


@pytest.mark.parametrize("scale", [1e-10, 1e-9, 1.0, 1e9])
@pytest.mark.filterwarnings("ignore:Field computation in:UserWarning")
def test_backend_float32_scale(xp, scale):
    """Sphere and dipole keep the precision of float32 from atoms to
    planets: no power of the distance underflows or overflows."""
    observers = np.array([(0.6, 0.7, 0.4)]) * scale
    moments = np.array([(1.0, 2.0, 3.0)]) * scale**3
    diameters = np.array([1.0]) * scale
    polarizations = np.array([(0.3, 0.2, 1.0)])

    def single(*arrays):
        return (xp.asarray(val, dtype=xp.float32) for val in arrays)

    out = magpy.func.dipole_field("B", *single(observers, moments))
    expected = magpy.func.dipole_field("B", observers, moments)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5)
    out = magpy.func.sphere_field("B", *single(observers, diameters, polarizations))
    expected = magpy.func.sphere_field("B", observers, diameters, polarizations)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-5)


def test_elliptic_iteration_ends():
    """Input that never converges gets NaN instead of an endless loop: NaN
    itself, and an observer on a current loop that is not caught as one."""
    b_z = magpy.core.magnet_cylinder_axial_Bfield(
        np.ones(3), np.array([0.5, 2.0, np.nan]), np.ones(3)
    )[2]
    np.testing.assert_array_equal(np.isnan(b_z), [False, False, True])
    with np.errstate(all="ignore"):
        h = magpy.func.circle_field("H", (1.0, 0.0, 1e-170), 2.0, 1.0)
    assert np.isnan(h).all()


def test_padded_size():
    """Row counts are rounded up to four sizes per power of two."""
    sizes = [padded_size(n) for n in (1, 2, 7, 8, 9, 10, 11, 17, 1000, 1025)]
    assert sizes == [1, 2, 7, 8, 10, 10, 12, 20, 1024, 1280]
    assert all(n <= padded_size(n) <= 1.25 * n for n in range(1, 5000))


@pytest.mark.parametrize("n", [1, 2, 9, 11, 33])
@pytest.mark.parametrize(
    "name", sorted(set(magpy.core.__all__) - {"magnet_cylinder_segment_Hfield"})
)
def test_jax_padded_rows(name, n, reference):
    """JAX computes with rows padded to a size it has compiled before, and
    returns the NumPy result for the rows that were given."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    prefix = f"core/{name}|in|"
    inputs = {
        key.removeprefix(prefix): val[:n]
        for key, val in reference.items()
        if key.startswith(prefix)
    }
    func = getattr(magpy.core, name)
    expected = func(**inputs)
    out = func(**{key: jax.numpy.asarray(val) for key, val in inputs.items()})
    assert isinstance(out, jax.Array)
    np.testing.assert_allclose(out, expected, rtol=1e-9, atol=1e-12)


# Rows that take a special branch of their kernel, next to a row that takes
# the general one: (function, inputs of the rows).
BRANCH_ROWS = {
    "cylinder_field": {
        "observers": [(0.3, 0.2, 0.4), (0.01, 0.0, 0.4), (2.0, 0.1, 0.3), (0, 0, 3.0)],
        "dimensions": [(1.0, 2.0)] * 4,
        "polarizations": [(0, 0, 1.0), (1.0, 0, 0), (0.3, 0.2, 1.0), (0, 0, 0)],
    },
    "circle_field": {
        "observers": [(0.3, 0.2, 0.4), (1.0, 0.0, 0.0), (0.0, 0.0, 0.5)],
        "diameters": [2.0, 2.0, 0.0],
        "currents": [1.0, 2.0, 3.0],
    },
    "dipole_field": {
        "observers": [(0.3, 0.2, 0.4), (0.0, 0.0, 0.0)],
        "moments": [(1.0, 2.0, 3.0), (1.0, 0.0, -3.0)],
    },
    "triangle_charge_field": {
        # the second observer lies on the extension of an edge
        "observers": [(0.3, 0.2, 0.4), (2.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        "vertices": [[(0, 0, 0), (1, 0, 0), (0, 1, 0)]] * 3,
        "polarizations": [(0.1, 0.2, 1.0)] * 3,
    },
    "triangle_current_field": {
        # in the plane of the triangle: beside it, and beside each edge
        "observers": [
            (0.3, 0.2, 0.4),
            (2.0, 3.0, 0.0),
            (2.0, 0.0, 0.0),
            (0.0, 2.0, 0.0),
            (-1.0, 2.0, 0.0),
        ],
        "vertices": [[(0, 0, 0), (1, 0, 0), (0, 1, 0)]] * 5,
        "current_densities": [(1.0, 2.0, 0.0)] * 5,
    },
}


@pytest.mark.parametrize("name", BRANCH_ROWS)
def test_branches_skipped_or_selected(name):
    """A branch of a kernel that no row needs is skipped, and one that some
    rows need is computed for all rows and selected. Both give the same
    field: every row alone, all rows together, and all rows under jax.jit,
    where nothing can be skipped."""
    func = getattr(magpy.func, name)
    inputs = {key: np.array(val, dtype=float) for key, val in BRANCH_ROWS[name].items()}
    with np.errstate(all="ignore"):
        together = func("B", **inputs)
        alone = [
            func("B", **{key: val[i : i + 1] for key, val in inputs.items()})
            for i in range(len(together))
        ]
    assert np.isfinite(together[0]).all()
    assert np.abs(together[0]).max() > 0
    np.testing.assert_allclose(together, alone, rtol=1e-12, atol=1e-20)

    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    arrays = {key: jax.numpy.asarray(val) for key, val in inputs.items()}
    compiled = jax.jit(lambda arrays: func("B", **arrays))(arrays)
    np.testing.assert_allclose(compiled, together, rtol=1e-10, atol=1e-20)


def test_cel_shared_iteration(xp):
    """Several integrals of one kc are computed in one call, below and above
    the size where NumPy switches from scalars to arrays."""
    for n in (3, 40):
        rng = np.random.default_rng(n)
        kc = rng.uniform(0.05, 2, n)
        p = np.stack((np.ones(n), rng.uniform(0.1, 3, n), rng.uniform(-3, 0, n)))
        c = rng.uniform(-1, 1, (3, n))
        s = rng.uniform(-1, 1, (3, n))
        expected = [_cel(kc, p[i], c[i], s[i]) for i in range(3)]
        np.testing.assert_allclose(_cel(kc, p, c, s), expected, rtol=1e-12)
        out = _cel(*(xp.asarray(val) for val in (kc, p, c, s)))
        np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-12)


def test_dot_cross(xp):
    """The products of 3-vectors that NumPy gets written out."""
    a, b = np.random.default_rng(0).uniform(-1, 1, (2, 5, 4, 3))
    np.testing.assert_allclose(dot(a, b), np.sum(a * b, axis=-1), rtol=1e-14)
    np.testing.assert_allclose(cross(a, b), np.cross(a, b), rtol=1e-14, atol=1e-16)
    out = dot(xp.asarray(a), xp.asarray(b)), cross(xp.asarray(a), xp.asarray(b))
    np.testing.assert_allclose(np.asarray(out[0]), dot(a, b), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(out[1]), cross(a, b), rtol=1e-14, atol=1e-16)


@pytest.mark.filterwarnings("ignore:`torch.jit.trace` is:FutureWarning")
def test_torch_trace_keeps_branches():
    """torch.jit.trace records the operations of its example input. A branch
    that this input does not need is still recorded, for other input."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch.jit, "trace"):
        pytest.skip("torch 2.16 removed torch.jit.trace")
    observers = torch.tensor([(0.3, 0.2, 0.4), (1.0, 2.0, 3.0)], dtype=torch.float64)
    moments = torch.tensor([(1.0, 0.0, -3.0)] * 2, dtype=torch.float64)
    traced = torch.jit.trace(magpy.core.dipole_Hfield, (observers, moments))
    at_origin = traced(torch.zeros_like(observers), moments)
    np.testing.assert_array_equal(at_origin, [(np.inf, 0.0, -np.inf)] * 2)


ROTATION = Rotation.from_rotvec([(0.1, 0.2, 0.3), (-0.5, 0.4, 0.0)])
POINTS = np.array([(1.0, 2.0, 3.0), (-2.0, 0.5, 1.5)])


def _rotated_field(observers):
    return magpy.func.cuboid_field(
        "B", observers, (1.0, 2.0, 3.0), (0.1, 0.2, 0.3), orientations=ROTATION
    )


# torch compiles its forward mode rules with the deprecated torch.jit.script,
# which it calls unsupported from Python 3.14 on
@pytest.mark.filterwarnings("ignore:`torch.jit.script` is:FutureWarning")
def test_backend_rotated_source(xp):
    """A rotated source gives the NumPy field and the Jacobian of the field,
    with SciPy's Rotation on the arrays of the library."""
    observers = xp.asarray(POINTS)
    expected = _rotated_field(POINTS)
    np.testing.assert_allclose(
        np.asarray(_rotated_field(observers)), expected, rtol=1e-12
    )

    if xp.__name__ == "array_api_strict":
        return
    jac = (
        xp.func.jacfwd if xp.__name__ == "torch" else pytest.importorskip("jax").jacrev
    )
    jacobian = np.asarray(jac(_rotated_field)(observers))  # shape (2, 3, 2, 3)
    for row, axis in np.ndindex(2, 3):
        step = np.zeros((2, 3))
        step[row, axis] = 1e-6
        slope = (_rotated_field(POINTS + step) - _rotated_field(POINTS - step)) / 2e-6
        np.testing.assert_allclose(jacobian[:, :, row, axis], slope, atol=1e-9)


@pytest.mark.filterwarnings("ignore:torch.asarray. unspecified requires_grad")
@pytest.mark.filterwarnings("ignore:Skipping device Apple Paravirtual:UserWarning")
@pytest.mark.filterwarnings("ignore:`torch.jit.script` is:FutureWarning")
def test_backend_gradient_orientation_identity(xp):
    """The field can be differentiated with respect to the orientation at the
    identity, where an unrotated source skips the rotation for NumPy."""
    if xp.__name__ == "array_api_strict":
        pytest.skip("array_api_strict has no automatic differentiation")

    # differentiated with respect to the quaternion: SciPy's from_rotvec has
    # a NaN derivative at the zero rotation vector with JAX
    def field_sum(quat, observer):
        return magpy.func.cuboid_field(
            "B",
            observer,
            (1.0, 1.0, 1.0),
            (0.1, 0.2, 1.0),
            orientations=Rotation.from_quat(quat),
        ).sum()

    identity = np.array([0.0, 0.0, 0.0, 1.0])
    observer = xp.asarray(POINTS[0])
    if xp.__name__ == "torch":
        quat = xp.asarray(identity).requires_grad_()
        (grad,) = xp.autograd.grad(field_sum(quat, observer), quat)
        # forward mode too, where torch's tensors do not require a gradient
        grads = [grad, xp.func.jacfwd(field_sum)(xp.asarray(identity), observer)]
    else:
        jax = pytest.importorskip("jax")
        # not jax.jacfwd, which fails in SciPy's Rotation.apply
        grads = [jax.grad(field_sum)(xp.asarray(identity), observer)]
    expected = [
        (field_sum(identity + d, POINTS[0]) - field_sum(identity - d, POINTS[0])) / 2e-6
        for d in 1e-6 * np.eye(4)
    ]
    for grad in grads:
        # absolute: finite differences of the field, about 0.1, with a step
        # of 1e-6 are good to about 1e-10
        np.testing.assert_allclose(np.asarray(grad), expected, atol=1e-9)


def test_jax_jacfwd_identity_quaternion():
    """An identity quaternion of JAX that is not differentiated skips the
    rotation, so that jax.jacfwd with respect to the observers works, which
    fails in SciPy's Rotation.apply."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    identity = Rotation.from_quat(jax.numpy.asarray([0.0, 0.0, 0.0, 1.0]))

    def field(observers):
        return magpy.func.cuboid_field(
            "B", observers, (1.0, 2.0, 3.0), (0.1, 0.2, 0.3), orientations=identity
        )

    expected = jax.jacfwd(
        lambda obs: magpy.func.cuboid_field("B", obs, (1.0, 2.0, 3.0), (0.1, 0.2, 0.3))
    )(jax.numpy.asarray(POINTS))
    jacobian = jax.jacfwd(field)(jax.numpy.asarray(POINTS))
    np.testing.assert_array_equal(np.asarray(jacobian), np.asarray(expected))


@pytest.mark.xfail(strict=True, reason="SciPy's Rotation.apply under jax.jacfwd")
def test_jax_jacfwd_rotated_source():
    """Known limit: jax.jacfwd fails in SciPy's Rotation.apply, seen with
    SciPy 1.17.1 and 1.18.1 (jacrev, grad, jvp and jit work). Unrotated
    sources are not affected."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    jax.jacfwd(_rotated_field)(jax.numpy.asarray(POINTS))


def test_backend_needs_scipy_array_api(xp, monkeypatch):
    """Without SciPy's switch, arrays of other libraries are refused."""
    monkeypatch.setattr("scipy._lib._array_api_override.SCIPY_ARRAY_API", False)
    with pytest.raises(RuntimeError, match="SCIPY_ARRAY_API=1"):
        magpy.func.dipole_field("B", xp.asarray(POINTS), (1.0, 0.0, 0.0))
    magpy.func.dipole_field("B", POINTS, (1.0, 0.0, 0.0))  # NumPy needs none


def test_scipy_array_api_flag_missing(monkeypatch):
    """Without SciPy's private flag the variable decides."""
    # None in sys.modules makes the import of the module raise ImportError
    monkeypatch.setitem(sys.modules, "scipy._lib._array_api_override", None)
    check_scipy_array_api_enabled()  # the variable is set, by conftest.py
    monkeypatch.delenv("SCIPY_ARRAY_API")
    with pytest.raises(RuntimeError, match="SCIPY_ARRAY_API=1"):
        check_scipy_array_api_enabled()


def test_scipy_array_api_set_after_import():
    """The variable set after SciPy was imported is not in SciPy: a rotated
    source of torch arrays is refused by Magpylib, with its message, not by
    SciPy with another."""
    pytest.importorskip("torch")
    code = """
import scipy.spatial.transform, os
os.environ["SCIPY_ARRAY_API"] = "1"
import torch, magpylib
try:
    magpylib.func.cuboid_field(
        "B",
        torch.ones((1, 3), dtype=torch.float64),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 1.0),
        orientations=scipy.spatial.transform.Rotation.from_rotvec((0.1, 0.0, 0.0)),
    )
except RuntimeError as err:
    print(err)
"""
    env = {key: val for key, val in os.environ.items() if key != "SCIPY_ARRAY_API"}
    # the magpylib under test, wherever this process imported it from
    path = [str(Path(magpy.__file__).parents[1]), os.environ.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(filter(None, path))
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert out.returncode == 0, out.stderr  # SciPy's error is not caught
    assert "set the environment variable SCIPY_ARRAY_API=1" in out.stdout
