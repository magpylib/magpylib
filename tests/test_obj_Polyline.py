import numpy as np

import magpylib as magpy


def test_Polyline_basic1():
    """Basic Polyline class test"""
    src = magpy.current.Polyline(current=100, vertices=[(1, 1, -1), (1, 1, 1)])
    sens = magpy.Sensor()
    B = src.getB(sens)

    x = 5.77350269 * 1e-6
    Btest = np.array([x, -x, 0])

    np.testing.assert_allclose(B, Btest)


def test_Polyline_basic2():
    """Basic Polyline class test 2"""
    src = magpy.current.Polyline(current=-100, vertices=[(1, 1, -1), (1, 1, 1)])
    sens = magpy.Sensor()
    H = src.getH(sens)

    x = 5.77350269 / 4 / np.pi * 10
    Htest = np.array([-x, x, 0])

    np.testing.assert_allclose(H, Htest)


def test_Polyline_basic3():
    """Basic Polyline class test 3"""
    line1 = magpy.current.Polyline(current=100, vertices=[(1, 1, -1), (1, 1, 1)])
    line2 = magpy.current.Polyline(
        current=100, vertices=[(1, 1, -1), (1, 1, 1), (1, 1, -1), (1, 1, 1)]
    )
    sens = magpy.Sensor()
    B = magpy.getB([line1, line2], sens)

    x = 5.77350269 * 1e-6
    Btest = np.array([(x, -x, 0)] * 2)

    np.testing.assert_allclose(B, Btest)


def test_Polyline_repr():
    """Polyline repr test"""
    line = magpy.current.Polyline(current=100, vertices=[(1, 1, -1), (1, 1, 1)])
    assert repr(line)[:8] == "Polyline", "Polyline repr failed"


def test_Polyline_specials():
    """Polyline specials tests"""
    line = magpy.current.Polyline(current=100, vertices=[(0, 0, 0), (1, 1, 1)])
    b = line.getB([0, 0, 0])
    np.testing.assert_allclose(b, np.zeros(3))

    line = magpy.current.Polyline(current=100, vertices=[(0, 0, 0), (0, 0, 0)])
    b = line.getB([1, 2, 3])
    np.testing.assert_allclose(b, np.zeros(3))

    line = magpy.current.Polyline(current=0, vertices=[(1, 2, 3), (3, 2, 1)])
    b = line.getB([0, 0, 0])
    np.testing.assert_allclose(b, np.zeros(3))


def test_line_position_bug():
    """line positions were not properly computed in collections"""
    verts1 = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0)])
    verts2 = np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)])

    poso = [[(0, 0.99, 0.5), (0, 0.99, -0.5)]] * 3

    s1 = magpy.current.Polyline(1, verts1 + np.array((0, 0, 0.5)))
    s2 = magpy.current.Polyline(1, verts2 - np.array((0, 0, 0.5)))
    col = s1 + s2
    # B1 = col.getB([(0,.99,.5), (0,.99,-.5)])
    B1 = col.getB(poso)

    s1 = magpy.current.Polyline(1, verts1, position=(0, 0, 0.5))
    s2 = magpy.current.Polyline(1, verts2, position=(0, 0, -0.5))
    col = s1 + s2
    # B2 = col.getB([(0,.99,.5), (0,.99,-.5)])
    B2 = col.getB(poso)

    np.testing.assert_allclose(B1, B2)


def test_discontinous_line():
    """test discontinuous line"""

    line_1 = magpy.current.Polyline(
        current=1,
        vertices=[
            [0, 0, 0],
            [0, 0, 1],
        ],
    )
    line_2 = magpy.current.Polyline(
        current=1,
        vertices=[
            [1, 0, 0],
            [1, 0, 1],
        ],
    )
    line_12 = magpy.current.Polyline(
        current=1,
        vertices=[
            [None, None, None],
            *line_1.vertices.tolist(),
            [None, None, None],
            [None, None, None],
            *line_2.vertices.tolist(),
            [None, None, None],
        ],
    )

    B1 = magpy.getB((line_1, line_2), (0, 0, 0), sumup=True)
    B2 = line_12.getB((0, 0, 0))

    np.testing.assert_allclose(B1, B2)


def test_Polyline_centroid():
    """Test Polyline centroid - placeholder implementation returns position"""
    polyline = magpy.current.Polyline(
        vertices=[(0, 0, 0), (1, 0, 0), (2, 0, 0)], current=1, position=(8, 9, 10)
    )
    expected = (9, 9, 10)
    assert np.allclose(polyline.centroid, expected)


def test_polyline_beyond_segment_end_precision():
    """Observer beyond either segment end retains full precision (#1097)."""
    # Exact 60-digit reference Hz for segment (0,0,0)->(1,0,0), I=1 A,
    # observers (1+s, 1, 0) beyond end and (-s, 1, 0) beyond start.
    cases = [
        (10.0, 6.8119609391160515e-05),
        (100.0, 7.8387885753500916e-08),
        (1_000.0, 7.9458145226627711e-11),
        (10_000.0, 7.9565535323202584e-14),
        (1_000_000.0, 7.9577352179780133e-20),
        (1e12, 7.95774715458283e-38),
    ]
    for s, hz_ref in cases:
        for obs in ((1.0 + s, 1.0, 0.0), (-s, 1.0, 0.0)):
            H = magpy.func.polyline_field("H", obs, (0, 0, 0), (1, 0, 0), 1.0)
            np.testing.assert_allclose(H, (0.0, 0.0, hz_ref), rtol=1e-13, atol=0.0)

    # Reversed segment and negative current negate the field beyond the end
    H_fwd = magpy.func.polyline_field(
        "H", (10_001.0, 1.0, 0.0), (0, 0, 0), (1, 0, 0), 1.0
    )
    H_rev = magpy.func.polyline_field(
        "H", (10_001.0, 1.0, 0.0), (1, 0, 0), (0, 0, 0), 1.0
    )
    H_neg = magpy.func.polyline_field(
        "H", (10_001.0, 1.0, 0.0), (0, 0, 0), (1, 0, 0), -1.0
    )
    np.testing.assert_allclose(H_rev, -H_fwd, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(H_neg, -H_fwd, rtol=1e-13, atol=0.0)

    # Non-unit perpendicular distance d != 1 and tiny d beyond segment end
    H_d25 = magpy.func.polyline_field(
        "H", (10_001.0, 2.5, 0.0), (0, 0, 0), (1, 0, 0), 1.0
    )
    np.testing.assert_allclose(
        H_d25, (0.0, 0.0, 1.9891382264510908e-13), rtol=1e-13, atol=0.0
    )
    H_dtiny = magpy.func.polyline_field(
        "H", (10_001.0, 1e-8, 0.0), (0, 0, 0), (1, 0, 0), 1.0
    )
    np.testing.assert_allclose(
        H_dtiny, (0.0, 0.0, 7.956553651656628e-22), rtol=1e-13, atol=0.0
    )


def test_polyline_far_shifted_and_extreme_scales():
    """Shifted coordinates, tilted perpendiculars, and extreme scales stay accurate."""
    # Exact binary shift far from origin retains full precision
    shift = float(2**20)
    seg_len = 2.0**-10
    H_origin = magpy.func.polyline_field(
        "H", (0.5, seg_len, 0.0), (0.0, 0.0, 0.0), (seg_len, 0.0, 0.0), 1.0
    )
    H_shifted = magpy.func.polyline_field(
        "H",
        (shift + 0.5, seg_len, 0.0),
        (shift, 0.0, 0.0),
        (shift + seg_len, 0.0, 0.0),
        1.0,
    )
    np.testing.assert_allclose(H_shifted, H_origin, rtol=1e-13, atol=0.0)

    # Mixed batch combining on-line, between, beyond-end, and beyond-start observers
    obs_batch = np.array(
        [
            (0.5, 0.0, 0.0),
            (0.5, 1.0, 0.0),
            (10_001.0, 1.0, 0.0),
            (-10_000.0, 1.0, 0.0),
        ]
    )
    H_batch = magpy.func.polyline_field("H", obs_batch, (0, 0, 0), (1, 0, 0), 1.0)
    np.testing.assert_array_equal(H_batch[0], np.zeros(3))
    np.testing.assert_allclose(
        H_batch[1],
        (0.0, 0.0, 1.0 / (4.0 * np.pi * np.sqrt(1.25))),
        rtol=1e-13,
        atol=0.0,
    )
    np.testing.assert_allclose(
        H_batch[2], (0.0, 0.0, 7.9565535323202584e-14), rtol=1e-13, atol=0.0
    )
    np.testing.assert_allclose(H_batch[3], H_batch[2], rtol=1e-13, atol=0.0)

    # Extreme distance (1e100) and tilted far perpendicular observer without warnings
    H_1e100 = magpy.func.polyline_field(
        "H", (1e100, 1.0, 0.0), (0, 0, 0), (1, 0, 0), 1.0
    )
    np.testing.assert_allclose(
        H_1e100, (0.0, 0.0, 1.0 / (4.0 * np.pi * 1e300)), rtol=1e-13, atol=0.0
    )
    H_perp = magpy.func.polyline_field(
        "H", (-1e20, 1e20, 0.0), (-0.5, -0.5, 0.0), (0.5, 0.5, 0.0), 1.0
    )
    # Segment length sqrt(2), distance sqrt(2)*1e20 => |H| = L / (4*pi*R^2)
    hz_perp = np.sqrt(2.0) / (4.0 * np.pi * 2.0e40)
    np.testing.assert_allclose(H_perp, (0.0, 0.0, hz_perp), rtol=1e-13, atol=0.0)
