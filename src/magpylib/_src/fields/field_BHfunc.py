"""Magnetic field computation functional interface"""

import sys
import warnings
from collections.abc import Callable

import numpy as np
from array_api_compat import (
    device,
    is_array_api_obj,
    is_jax_namespace,
    is_numpy_namespace,
    is_torch_namespace,
)
from scipy.spatial.transform import Rotation as R

from magpylib._src.array_api_utils import (
    array_namespace,
    cut_rows,
    input_namespace,
    pad_rows,
    some,
    xp_promote,
)
from magpylib._src.fields import chunks
from magpylib._src.fields.field_BH_circle import _BHJM_circle
from magpylib._src.fields.field_BH_cuboid import _BHJM_magnet_cuboid
from magpylib._src.fields.field_BH_current_sheet import _BHJM_current_sheet
from magpylib._src.fields.field_BH_cylinder import _BHJM_magnet_cylinder
from magpylib._src.fields.field_BH_cylinder_segment import _BHJM_cylinder_segment
from magpylib._src.fields.field_BH_dipole import _BHJM_dipole
from magpylib._src.fields.field_BH_polyline import _BHJM_current_polyline
from magpylib._src.fields.field_BH_sphere import _BHJM_magnet_sphere
from magpylib._src.fields.field_BH_tetrahedron import _BHJM_magnet_tetrahedron
from magpylib._src.fields.field_BH_triangle import _BHJM_triangle
from magpylib._src.utility import check_scipy_array_api_enabled, has_parameter

_IDENTITY = np.eye(3)
_UNIT_QUAT = np.array([0, 0, 0, 1.0])  # scalar last, as scipy


def circle_field(
    field,
    observers,
    diameters,
    currents,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of circular current loops for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` a loop lies in the
    ``z=0`` plane with its center at the origin. Positive current flows in the
    mathematically positive (counter-clockwise) direction.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    diameters : float | array-like, shape (i,)
        Loop diameters in units (m).
    currents : float | array-like, shape (i,)
        Electric currents in units (A).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Loop centers in units (m).
    orientations : None | Rotation, default None
        Loop orientations. If ``None``, the unit rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns (0, 0, 0) on the loop.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import circle_field
    >>> B = circle_field(
    ...     field='B',
    ...     observers=(0.2, 0.3, 0.1),
    ...     diameters=(1.0, 1.5),
    ...     currents=1.0
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[3.863e-07 5.795e-07 1.604e-06]
     [6.756e-08 1.013e-07 9.694e-07]]
    """
    params = {
        "observers": observers,
        "diameter": diameters,
        "current": currents,
        "position": positions,
        "orientation": orientations,
    }
    return _getBH_func(_BHJM_circle, field, params, squeeze)


def polyline_field(
    field,
    observers,
    segments_start,
    segments_end,
    currents,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of straight current segments for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` local and global
    coordinates coincide. Current flows in straight lines from segment start
    to end positions. The field is set to (0, 0, 0) on the segments.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    segments_start : array-like, shape (3,) or (i, 3)
        Segment start points in units (m).
    segments_end : array-like, shape (3,) or (i, 3)
        Segment end points in units (m).
    currents : float | array-like, shape (i,)
        Electric currents in units (A).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Local coordinate origin in units (m).
    orientations : None | Rotation, default None
        Local coordinate orientations. If ``None``, the unit rotation is
        applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Notes
    -----
    Returns (0, 0, 0) on the line segments.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import polyline_field
    >>> B = polyline_field(
    ...     field='B',
    ...     observers=(0.2, 0.3, 0.1),
    ...     segments_start=[(-0.5, -1.0, 0), (-1.0, -1.0, 0)],
    ...     segments_end=[(0.5, 1.0, 0), (1.0, 1.0, 0)],
    ...     currents=1e6
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 1.481 -0.741 -0.741]
     [ 0.939 -0.939  0.939]]
    """
    params = {
        "observers": observers,
        "segment_start": segments_start,
        "segment_end": segments_end,
        "current": currents,
        "position": positions,
        "orientation": orientations,
    }
    return _getBH_func(_BHJM_current_polyline, field, params, squeeze)


def cuboid_field(
    field,
    observers,
    dimensions,
    polarizations,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of cuboid magnets for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` the cuboid sides are
    parallel to the coordinate axes and the geometric center lies at the origin.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    dimensions : array-like, shape (3,) or (i, 3)
        Cuboid sides (a, b, c) in units (m).
    polarizations : array-like, shape (3,) or (i, 3)
        Magnetic polarization in units (T).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Cuboid centers in units (m).
    orientations : None | Rotation, default None
        Cuboid orientations. If ``None``, the unit rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns (0, 0, 0) on edges and corners.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import cuboid_field
    >>> B = cuboid_field(
    ...     field='B',
    ...     observers=(0.2, 1.3, 1.1),
    ...     dimensions=[(1.0, 1.0, 1.0), (2.0, 2.0, 2.0)],
    ...     polarizations=(0.0, 0.0, 1.0),
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 0.003  0.023  0.004]
     [ 0.017  0.206 -0.006]]
    """
    params = {
        "observers": observers,
        "dimension": dimensions,
        "polarization": polarizations,
        "position": positions,
        "orientation": orientations,
    }
    shapes = {"dimension": (3,)}
    return _getBH_func(_BHJM_magnet_cuboid, field, params, squeeze, shapes)


def cylinder_field(
    field,
    observers,
    dimensions,
    polarizations,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of solid cylinder magnets for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` the cylinder axis
    coincides with the global z-axis and the geometric center lies at the
    origin.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    dimensions : array-like, shape (2,) or (i, 2)
        Cylinder dimensions (diameter, height) in units (m).
    polarizations : array-like, shape (3,) or (i, 3)
        Magnetic polarization in units (T).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Cylinder centers in units (m).
    orientations : None | Rotation, default None
        Cylinder orientations. If ``None``, the unit rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns (0, 0, 0) on edges.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import cylinder_field
    >>> B = cylinder_field(
    ...     field='B',
    ...     observers=(0.2, 1.3, 1.1),
    ...     dimensions=[(1.0, 1.0), (2.0, 2.0)],
    ...     polarizations=(0.0, 0.0, 1.0),
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 0.003  0.018  0.002]
     [ 0.026  0.17  -0.006]]
    """
    params = {
        "observers": observers,
        "dimension": dimensions,
        "polarization": polarizations,
        "position": positions,
        "orientation": orientations,
    }
    shapes = {"dimension": (2,)}
    return _getBH_func(_BHJM_magnet_cylinder, field, params, squeeze, shapes)


def cylinder_segment_field(
    field,
    observers,
    dimensions,
    polarizations,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of cylinder-segment magnets for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` the segment's
    cylinder axis coincides with the global z-axis and the geometric center
    lies at the origin.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    dimensions : array-like, shape (5,) or (i, 5)
        Segment dimensions (r1, r2, h, φ1, φ2) where r1 < r2 are inner
        and outer radii in units (m), h is the height in units (m), and
        φ1 < φ2 are azimuth section angles in units (deg). The angles can
        start anywhere, up to one turn apart: (350, 370) and (-10, 10) are
        the same section across 0 (deg).
    polarizations : array-like, shape (3,) or (i, 3)
        Magnetic polarization in units (T).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Cylinder centers in units (m).
    orientations : None | Rotation, default None
        Magnet orientations. If ``None``, the unit rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns (0, 0, 0) on surface, edges, and corners.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import cylinder_segment_field
    >>> B = cylinder_segment_field(
    ...     field='B',
    ...     observers=(0.2, 0.3, 0.1),
    ...     dimensions=[(1.0, 2.0, 1.0, 45, 225), (1.0, 2.0, 1.0, 90, 270)],
    ...     polarizations=(0.0, 0.0, 1.0),
    ... )
    >>> with np.printoptions(precision=3):
    ...    print(B)
    [[ 0.006 -0.017 -0.122]
     [ 0.011 -0.004 -0.084]]
    """
    params = {
        "observers": observers,
        "dimension": dimensions,
        "polarization": polarizations,
        "position": positions,
        "orientation": orientations,
    }
    shapes = {"dimension": (5,)}
    # one row per observer: see CylinderSegment._kernel_rows_per_observer
    return _getBH_func(_BHJM_cylinder_segment, field, params, squeeze, shapes)


def sphere_field(
    field,
    observers,
    diameters,
    polarizations,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of sphere magnets for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` local and global
    coordinates coincide and the sphere center lies at the origin.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    diameters : float | array-like, shape (i,)
        Sphere diameters in units (m).
    polarizations : array-like, shape (3,) or (i, 3)
        Magnetic polarization in units (T).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Sphere centers in units (m).
    orientations : None | Rotation, default None
        Magnet orientations. If ``None``, the unit rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import sphere_field
    >>> B = sphere_field(
    ...     field='B',
    ...     observers=(1.2, 0.3, 0.1),
    ...     diameters=(1.0, 1.5),
    ...     polarizations=(0.0, 0.0, 1.0),
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 0.005  0.001 -0.021]
     [ 0.017  0.004 -0.072]]
    """
    params = {
        "observers": observers,
        "diameter": diameters,
        "polarization": polarizations,
        "position": positions,
        "orientation": orientations,
    }
    return _getBH_func(_BHJM_magnet_sphere, field, params, squeeze)


def tetrahedron_field(
    field,
    observers,
    vertices,
    polarizations,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of tetrahedron magnets for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` local and global
    coordinates coincide. The tetrahedron is defined by four vertices in the
    local coordinate system.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    vertices : array-like, shape (4, 3) or (i, 4, 3)
        Vertices of the tetrahedra in units (m).
    polarizations : array-like, shape (3,) or (i, 3)
        Magnetic polarization in units (T).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Position of local coordinate origin in units (m).
    orientations : None | Rotation, default None
        Orientation of local coordinates. If ``None``, the unit
        rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns (0, 0, 0) on corners.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import tetrahedron_field
    >>> B = tetrahedron_field(
    ...     field='B',
    ...     observers=(-.2, 0.3, 0.1),
    ...     vertices=[
    ...         ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)),
    ...         ((0, 0, 0), (2, 0, 0), (0, 2, 0), (0, 0, 2)),
    ...     ],
    ...     polarizations=(0.0, 0.0, 1.0),
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 0.065 -0.007 -0.075]
     [ 0.146  0.026 -0.09 ]]
    """
    params = {
        "observers": observers,
        "vertices": vertices,
        "polarization": polarizations,
        "position": positions,
        "orientation": orientations,
    }
    shapes = {"vertices": (4, 3)}
    return _getBH_func(
        _BHJM_magnet_tetrahedron, field, params, squeeze, shapes, kernel_rows=4
    )


def dipole_field(
    field,
    observers,
    moments,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of magnetic dipoles for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` local and global
    coordinates coincide and the dipole lies at the origin.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    moments : array-like, shape (3,) or (i, 3)
        Magnetic dipole moments in units (A m²).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Dipole positions in units (m).
    orientations : None | Rotation, default None
        Orientation of local coordinates. If ``None``, the unit
        rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns inf or nan at the dipole position.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import dipole_field
    >>> B = dipole_field(
    ...     field='B',
    ...     observers=(1.2, 0.3, 0.1),
    ...     moments=[(1e6, 0, 0), (0, 1e6, 0)]
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 0.094  0.037  0.012]
     [ 0.037 -0.043  0.003]]
    """
    params = {
        "observers": observers,
        "moment": moments,
        "position": positions,
        "orientation": orientations,
    }
    return _getBH_func(_BHJM_dipole, field, params, squeeze)


def triangle_charge_field(
    field,
    observers,
    vertices,
    polarizations,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of magnetically charged triangles for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` local and global
    coordinates coincide. Triangles are defined by three vertices in the
    local coordinates.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    vertices : array-like, shape (3, 3) or (i, 3, 3)
        Triangle vertices [(V1a, V1b, V1c), (V2a, V2b, V2c), ...] in
        units (m).
    polarizations : array-like, shape (3,) or (i, 3)
        Magnetic polarization in units (T).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Position of local coordinate origin in units (m).
    orientations : None | Rotation, default None
        Orientation of local coordinates. If ``None``, the unit
        rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns (0, 0, 0) on corners.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import triangle_charge_field
    >>> B = triangle_charge_field(
    ...     field='B',
    ...     observers=(1.2, 0.3, 0.1),
    ...     vertices=[
    ...         ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
    ...         ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
    ...         ],
    ...     polarizations=[0, 0, 1],
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 0.06   0.009  0.01 ]
     [ 0.11  -0.074  0.403]]
    """
    params = {
        "observers": observers,
        "vertices": vertices,
        "polarization": polarizations,
        "position": positions,
        "orientation": orientations,
    }
    shapes = {"vertices": (3, 3)}
    return _getBH_func(_BHJM_triangle, field, params, squeeze, shapes)


def triangle_current_field(
    field,
    observers,
    vertices,
    current_densities,
    positions=(0, 0, 0),
    orientations=None,
    squeeze=True,
):
    """Return B- or H-field of triangular current sheets for i instances.

    With ``positions=(0, 0, 0)`` and ``orientations=None`` local and global
    coordinates coincide. Triangles are defined by three vertices in the
    local coordinates.

    Parameters
    ----------
    field : {'B', 'H'}
        Select which field is returned.
    observers : array-like, shape (3,) or (i, 3)
        Points where the field is evaluated in units (m).
    vertices : array-like, shape (3, 3) or (i, 3, 3)
        Triangle vertices in units (m).
    current_densities : array-like, shape (3,) or (i, 3)
        Surface current densities in units (A/m²).
    positions : array-like, shape (3,) or (i, 3), default (0, 0, 0)
        Position of local coordinate origin in units (m).
    orientations : None | Rotation, default None
        Orientation of local coordinates. If ``None``, the unit
        rotation is applied.
    squeeze : bool, default True
        If ``True``, squeeze singleton axis when ``i=1``.

    Returns
    -------
    ndarray, shape (3,) or (i, 3)
        Field at the observer locations.

    Notes
    -----
    Returns (0, 0, 0) on a sheet.

    Examples
    --------
    >>> import numpy as np
    >>> from magpylib.func import triangle_current_field
    >>> B = triangle_current_field(
    ...     field='B',
    ...     observers=(1.2, 0.3, 0.1),
    ...     vertices=[
    ...         ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
    ...         ((0, 0, 0), (2, 0, 0), (0, 2, 0)),
    ...         ],
    ...     current_densities=(1e6, 1e6, 1e6),
    ... )
    >>> with np.printoptions(precision=3):
    ...     print(B)
    [[ 0.012 -0.012 -0.065]
     [ 0.506 -0.506 -0.231]]
    """
    params = {
        "observers": observers,
        "vertices": vertices,
        "current_densities": current_densities,
        "position": positions,
        "orientation": orientations,
    }
    shapes = {"vertices": (3, 3)}
    return _getBH_func(_BHJM_current_sheet, field, params, squeeze, shapes)


DIM = {
    "position": 2,
    "orientation": 2,
    "observers": 2,
    "diameter": 1,
    "current": 1,
    "segment_start": 2,
    "segment_end": 2,
    "polarization": 2,
    "dimension": 2,
    "moment": 2,
    "vertices": 3,
    "current_densities": 2,
}
SHAPE = {
    "position": (3,),
    "orientation": (4,),
    "observers": (3,),
    "diameter": (),
    "current": (),
    "segment_start": (3,),
    "segment_end": (3,),
    "polarization": (3,),
    "moment": (3,),
    "current_densities": (3,),
}


def _has_units(val):
    """True for a quantity of a units package, or a list of them, as np.array
    would silently drop its units. Tables can name a column "units", so they
    are not asked."""
    while isinstance(val, list | tuple) and val:
        val = val[0]
    if hasattr(val, "to_numpy"):
        return False
    return (
        getattr(val, "unit", None) is not None
        or getattr(val, "units", None) is not None
    )


def _getBH_func(field_func, field, params, squeeze, shapes=None, kernel_rows=1):
    """Functional interface for magnetic field computation

    field_func: callable
    field: {"B", "H"}
    params: dict
        contains all kwargs required for field_func() call
    squeeze: bool
    shapes: dict | None, default None
        extra shapes that are class specific (e.g. dimension can
        have multiple shapes).
    kernel_rows: int, default 1
        kernel rows field_func computes per input row (4 faces of a
        tetrahedron), which size the chunks the inputs are computed in.
    """
    # Check field input
    if field not in {"B", "H"}:
        msg = f"Input field must be one of {'B', 'H'}; instead received {field!r}."
        raise ValueError(msg)

    # Check orientation input
    if params["orientation"] is None:
        params["orientation"] = R.identity()
    if not isinstance(params["orientation"], R):
        msg = (
            "Input orientation must be a SciPy Rotation instance or None; "
            f"instead received type {type(params['orientation']).__name__}."
        )
        raise TypeError(msg)

    # Transform Rotation to Quat
    params["orientation"] = params["orientation"].as_quat()
    # unrotated sources, the common case, skip the rotation (#1089); compared
    # where the quaternions are, as they need not be NumPy arrays on the host.
    # Quaternions that may be differentiated are rotated, as the skipped
    # rotation would drop their derivative at the identity: those that JAX
    # traces, and all of torch, whose forward mode cannot be told apart
    quat = params["orientation"]
    if isinstance(quat, np.ndarray):
        unrotated = bool(np.all(quat == _UNIT_QUAT))
    else:
        qxp = array_namespace(quat)
        differentiated = is_torch_namespace(qxp) or (
            is_jax_namespace(qxp) and isinstance(quat, sys.modules["jax"].core.Tracer)
        )
        unit = qxp.asarray(_UNIT_QUAT, dtype=quat.dtype, device=device(quat))
        # rotated while JAX traces
        unrotated = not differentiated and not some(quat != unit)

    # Transform all inputs to arrays: lists and scalars to ndarray, and all
    # to the namespace of the arrays that are not NumPy, if there are any
    xp = input_namespace(*params.values())
    for key, val in params.items():
        if _has_units(val):
            msg = (
                f"Input {key} carries units (type {type(val).__name__}), which "
                "would be dropped; Magpylib takes plain values in SI units. "
                "Convert it first, e.g. with .to('m').magnitude for pint or "
                ".to_value('m') for astropy."
            )
            raise TypeError(msg)
        try:
            # NumPy scalars too, which count as arrays: below they would be
            # taken for arrays of the other library
            if not is_array_api_obj(val) or isinstance(val, np.generic):
                params[key] = np.array(val, dtype=float)
        except ValueError as err:
            msg = f"Input {key} must be array-like; instead received {val!r}."
            raise ValueError(msg) from err

    if not is_numpy_namespace(xp):
        check_scipy_array_api_enabled()  # for the Rotation of the orientation
        arrays = [val for val in params.values() if not isinstance(val, np.ndarray)]
        # arrays[0] twice, as xp_promote returns a tuple for two arrays or more
        dtype = xp_promote(arrays[0], *arrays, xp=xp)[0].dtype
        if dtype != xp.float64:
            msg = (
                f"Field computation in {dtype} instead of float64, as given by "
                f"the {xp.__name__} input arrays: expect a reduced precision."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
        for key, val in params.items():
            if isinstance(val, np.ndarray):
                params[key] = xp.asarray(val, dtype=dtype, device=device(arrays[0]))
            else:
                params[key] = xp.astype(val, dtype, copy=False)

    # Tile missing ndims, Find maxlength
    nmax = 1
    for key, val in params.items():
        if val.ndim < DIM[key]:
            params[key] = val[xp.newaxis, ...]
        if val.ndim > DIM[key]:
            msg = (
                f"Input {key} must have at most {DIM[key]} dimensions; "
                f"instead received ndim {val.ndim}."
            )
            raise ValueError(msg)
        # store maxlength
        n = params[key].shape[0]
        nmax = max(nmax, n)

    # Check if shapes are correct
    # include extra shapes
    SHAPES = SHAPE if shapes is None else SHAPE | shapes
    for key, val in params.items():
        if tuple(val.shape[1:]) != SHAPES[key]:
            msg = (
                f"Input {key} must have shape {SHAPES[key]} for ndim > 0; "
                f"instead received shape {tuple(val.shape[1:])}"
            )
            raise ValueError(msg)
        if val.shape[0] not in (1, nmax):
            msg = (
                f"Input {key} must have 1 or {nmax} instances; "
                f"instead received {val.shape[0]}."
            )
            raise ValueError(msg)

    # Compute in chunks of rows, each tiling single instances to its rows.
    # Other libraries than NumPy get one chunk, of any size: they run their
    # operations on threads of their own, or on a GPU, where the chunks on
    # threads only compete with them, and JAX cannot trace across threads.
    # JAX's rows are padded to a size that it has compiled before.
    step = max(1, chunks.CHUNK_ROWS // kernel_rows)
    if not is_numpy_namespace(xp):
        step = nmax
    starts = range(0, nmax, step)
    BH = [None] * len(starts)

    def compute(chunk):
        if is_jax_namespace(xp):
            kwargs = pad_rows(params, nmax, xp)
            if unrotated:
                kwargs["orientation"] = None
            out = _getBH_level1(field_func=field_func, field=field, **kwargs)
            BH[chunk] = cut_rows(out, nmax, xp)
            return
        # the array API standard has no slices past the end and wants an
        # index for every axis
        rows = slice(starts[chunk], min(starts[chunk] + step, nmax))
        n = rows.stop - rows.start
        kwargs = {
            key: val[rows, ...]
            if val.shape[0] == nmax
            else xp.tile(val, (n,) + (1,) * (val.ndim - 1))
            for key, val in params.items()
        }
        if unrotated:
            kwargs["orientation"] = None
        BH[chunk] = _getBH_level1(field_func=field_func, field=field, **kwargs)

    tasks = [(compute, chunk) for chunk in range(len(starts))]
    chunks.run_chunks(tasks, nmax * kernel_rows)
    BH = BH[0] if len(BH) == 1 else xp.concat(BH)

    if squeeze and nmax == 1:
        return BH[0, ...]
    return BH


def _unrotated(vectors):
    """``vectors`` rotated by the identity, without a Rotation (#1089): the
    identity's product gives what the rotation gives, -0.0 made 0.0 and an
    infinite component NaN in the others. That NaN warns on some platforms
    (0 * inf); scipy's rotation gives it silently."""
    identity = _IDENTITY
    if not isinstance(vectors, np.ndarray):
        xp = array_namespace(vectors)
        identity = xp.asarray(identity, dtype=vectors.dtype, device=device(vectors))
    with np.errstate(invalid="ignore"):
        return vectors @ identity


def _rotated(orientation, vectors, inverse=False):
    """``vectors`` rotated by an orientation: None for unrotated, a Rotation
    (field_BH), or unit quaternions in the namespace of the vectors."""
    if orientation is None:
        return _unrotated(vectors)
    if not isinstance(orientation, R):
        orientation = R.from_quat(orientation)
    # 0 * inf, as in _unrotated: array_api_strict warns about it
    with np.errstate(invalid="ignore"):
        return orientation.apply(vectors, inverse=inverse)


def _getBH_level1(
    *,
    field_func: Callable,
    field: str,
    position: np.ndarray,
    orientation: R | np.ndarray | None,
    observers: np.ndarray,
    **kwargs: dict,
) -> np.ndarray:
    """Vectorized field computation in the namespace of the inputs, of the
    functional interface and of getB and the like (field_BH)

    - applies spatial transformations global CS <-> source CS
    - selects the correct Bfield_XXX function from input

    Args
    ----
    orientation: None, Rotation, or array of shape (N, 4), unit quaternions
        (scalar-last)
    kwargs: dict of shape (N, x) input vectors that describes the computation.

    Returns
    -------
    field: ndarray, shape (N, 3)

    """

    pos_rel_rot = _rotated(orientation, observers - position, inverse=True)

    # filter arguments
    if not has_parameter(field_func, "in_out"):  # in_out passed only to magnets
        kwargs.pop("in_out", None)

    # compute field
    BH = field_func(field=field, observers=pos_rel_rot, **kwargs)

    # transform field back into global CS
    if BH is not None:  # catch non-implemented field_func a level above
        BH = _rotated(orientation, BH)

    return BH
