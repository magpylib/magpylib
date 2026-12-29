"""some utility functions"""

# pylint: disable=import-outside-toplevel
# pylint: disable=cyclic-import
# import numbers

import os
import reprlib
import sys
import warnings
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from functools import cache
from inspect import signature
from math import log10
from pathlib import Path

import numpy as np

from magpylib._src.array_api_utils import array_namespace, some
from magpylib._src.exceptions import MagpylibBadUserInput


def get_allowed_sources_msg():
    "Return allowed source message"

    srcs = list(get_registered_sources())
    return f"""Sources must be either
- one of type {srcs}
- Collection with at least one of the above
- 1D list of the above"""


ALLOWED_OBSERVER_MSG = """Observers must be either
- array-like positions of shape (N1, N2, ..., 3)
- Sensor object
- Collection with at least one Sensor
- 1D list of the above"""

ALLOWED_SENSORS_MSG = """Sensors must be either
- Sensor object
- Collection with at least one Sensor
- 1D list of the above"""


def wrong_obj_msg(*objs, allow="sources"):
    """return error message for wrong object type provided"""
    assert len(objs) <= 1, "only max one obj allowed"
    allowed = allow.split("+")
    obj = objs[0] if objs else None
    given = obj is not None and not (
        isinstance(obj, list | tuple | np.ndarray) and len(obj) == 0
    )
    msg = f"{'Bad' if given else 'No'} {'/'.join(allowed)} provided"
    if "sources" in allowed:
        msg += "\n" + get_allowed_sources_msg()
    if "observers" in allowed:
        msg += "\n" + ALLOWED_OBSERVER_MSG
    if "sensors" in allowed:
        msg += "\n" + ALLOWED_SENSORS_MSG
    if given:
        msg += f"\nreceived {reprlib.repr(obj)} of type {type(obj).__name__!r} instead."
    return msg


def format_star_input(inp):
    """
    *inputs are always wrapped in tuple. Formats *inputs of form "src", "src, src"
    but also "[src, src]" or ""(src, src") so that 1D lists/tuples come out.
    """
    if len(inp) == 1:
        return inp[0]
    return list(inp)


def format_obj_input(*objects: Sequence, allow="sources+sensors", warn=True) -> list:
    """tests and flattens potential input sources (sources, Collections, sequences)
    ### Args:
    - sources (sequence): input sources
    ### Returns:
    - list: flattened, ordered list of sources
    ### Info:
    - exits if invalid sources are given
    """
    from magpylib._src.obj_classes.class_BaseExcitations import BaseSource  # noqa: PLC0415
    from magpylib._src.obj_classes.class_Sensor import Sensor  # noqa: PLC0415

    obj_list = []
    flatten_collection = "collections" not in allow.split("+")
    for obj in objects:
        try:
            if isinstance(obj, BaseSource | Sensor):
                obj_list += [obj]
            elif flatten_collection or isinstance(obj, list | tuple):
                obj_list += format_obj_input(
                    *obj,
                    allow=allow,
                    warn=warn,
                )  # recursive flattening
            else:
                obj_list += [obj]
        except Exception as error:
            raise MagpylibBadUserInput(wrong_obj_msg(obj, allow=allow)) from error
    return filter_objects(obj_list, allow=allow, warn=False)


def format_src_inputs(sources) -> list:
    """
    - input: allow only bare src objects or 1D lists/tuple of src and col
    - out: sources, src_list
    ### Args:
    - sources
    ### Returns:
    - sources: ordered list of sources
    - src_list: ordered list of sources with flattened collections
    ### Info:
    - raises an error if sources format is bad
    """

    from magpylib._src.obj_classes.class_BaseExcitations import BaseSource  # noqa: PLC0415
    from magpylib._src.obj_classes.class_Collection import Collection  # noqa: PLC0415

    # store all sources here
    src_list = []

    # if bare source make into list
    if not isinstance(sources, list | tuple):
        sources = [sources]

    if not sources:
        raise MagpylibBadUserInput(wrong_obj_msg(allow="sources"))

    for src in sources:
        if isinstance(src, Collection):
            child_sources = format_obj_input(src, allow="sources")
            if not child_sources:
                raise MagpylibBadUserInput(wrong_obj_msg(src, allow="sources"))
            src_list += child_sources
        elif isinstance(src, BaseSource):
            src_list += [src]
        else:
            raise MagpylibBadUserInput(wrong_obj_msg(src, allow="sources"))
    return list(sources), src_list


def check_duplicates(obj_list: Sequence) -> list:
    """checks for and eliminates source duplicates in a list of sources
    ### Args:
    - obj_list (list): list with source objects
    ### Returns:
    - list: obj_list with duplicates removed
    """
    obj_list_new = []
    for src in obj_list:
        if src not in obj_list_new:
            obj_list_new += [src]

    if len(obj_list_new) != len(obj_list):
        warnings.warn(
            "Eliminating duplicate objects in input list.", UserWarning, stacklevel=2
        )

    return obj_list_new


def filter_objects(obj_list, allow="sources+sensors", warn=True):
    """
    return only allowed objects - e.g. no sensors. Throw a warning when something is eliminated.
    """
    from magpylib._src.obj_classes.class_BaseExcitations import BaseSource  # noqa: PLC0415
    from magpylib._src.obj_classes.class_Collection import Collection  # noqa: PLC0415
    from magpylib._src.obj_classes.class_Sensor import Sensor  # noqa: PLC0415

    # select wanted
    allowed_classes = ()
    if "sources" in allow.split("+"):
        allowed_classes += (BaseSource,)
    if "sensors" in allow.split("+"):
        allowed_classes += (Sensor,)
    if "collections" in allow.split("+"):
        allowed_classes += (Collection,)
    new_list = []
    for obj in obj_list:
        if isinstance(obj, allowed_classes):
            new_list += [obj]
        elif warn:
            msg = f"Cannot add {obj!r} to Collection; object type is not allowed."
            warnings.warn(msg, UserWarning, stacklevel=2)
    return new_list


_UNIT_PREFIX = {
    -24: "y",  # yocto
    -21: "z",  # zepto
    -18: "a",  # atto
    -15: "f",  # femto
    -12: "p",  # pico
    -9: "n",  # nano
    -6: "µ",  # micro
    -3: "m",  # milli
    0: "",
    3: "k",  # kilo
    6: "M",  # mega
    9: "G",  # giga
    12: "T",  # tera
    15: "P",  # peta
    18: "E",  # exa
    21: "Z",  # zetta
    24: "Y",  # yotta
}

_UNIT_PREFIX_REVERSED = {v: k for k, v in _UNIT_PREFIX.items()}
_DECI_CENTI = {"d": -1, "c": -2}

# Length units `get_unit_factor(..., target_unit="m")` accepts, deci and centi
# included -- it enables them by default.
LENGTH_UNITS = tuple(f"{p}m" for p in (*_UNIT_PREFIX_REVERSED, *_DECI_CENTI))


@cache
def get_unit_factor(unit_input, *, target_unit, deci_centi=True):
    """return unit factor based on input and target unit"""
    if unit_input is None or unit_input == target_unit:
        return 1
    pref, suff, factor_power = "", "", None
    prefs = _UNIT_PREFIX_REVERSED
    if deci_centi:
        prefs = {**_UNIT_PREFIX_REVERSED, **_DECI_CENTI}
    unit_input_str = str(unit_input)
    if unit_input_str:
        if len(unit_input_str) >= 2:
            pref, *suff = unit_input_str
            suff = "".join(suff)
        if suff == target_unit:
            factor_power = prefs.get(pref)

    if factor_power is None or len(unit_input_str) > 2:
        valid_inputs = [f"{k}{target_unit}" for k in prefs]
        msg = (
            f"Input unit_input must be one of {valid_inputs}; "
            f"instead received {unit_input!r}."
        )
        raise ValueError(msg)
    return 1 / (10**factor_power)


def unit_prefix(number, unit="", precision=3, char_between="", as_tuple=False) -> str:
    """
    displays a number with given unit and precision and uses unit prefixes for the exponents from
    yotta (y) to Yocto (Y). If the exponent is smaller or bigger, falls back to scientific notation.
    Parameters
    ----------
    number : int, float
        can be any number
    unit : str, optional
        unit symbol can be any string, by default ""
    precision : int, optional
        gives the number of significant digits, by default 3
    char_between : str, optional
        character to insert between number of prefix. Can be " " or any string, if a space is wanted
        before the unit symbol , by default ""
    as_tuple: bool, optional
        if``True``returns (new_number_str, char_between, prefix, unit) tuple
        else returns the joined string
    Returns
    -------
    str or tuple
        returns formatted number as string or tuple
    """
    digits = int(log10(abs(number))) // 3 * 3 if number != 0 else 0
    prefix = _UNIT_PREFIX.get(digits, "")

    if prefix == "":
        digits = 0
    new_number_str = f"{number / 10**digits:.{precision}g}"
    res = (new_number_str, char_between, prefix, unit)
    if as_tuple:
        return res
    return "".join(f"{v}" for v in res)


def add_iteration_suffix(name):
    """
    adds iteration suffix. If name already ends with an integer it will continue iteration
    examples:
        'col' -> 'col_01'
        'col' -> 'col_01'
        'col1' -> 'col2'
        'col_02' -> 'col_03'
    """
    # pylint: disable=import-outside-toplevel
    import re  # noqa: PLC0415

    m = re.search(r"\d+$", name)
    n = "00"
    endstr = None
    midchar = "_" if name[-1] != "_" else ""
    if m is not None:
        midchar = ""
        n = m.group()
        endstr = -len(n)
    return f"{name[:endstr]}{midchar}{int(n) + 1:0{len(n)}}"


def cart_to_cyl_coordinates(observer):
    """
    cartesian observer positions to x, y, z and the distance r from the z-axis
    observer: array, shape (n, 3)

    On the axis r is 0 with a derivative of 0 instead of the undefined one of
    the root, so that automatic differentiation stays finite there. First
    derivatives of a field that is smooth on the axis are then correct, second
    derivatives across the axis are not.
    """
    xp = array_namespace(observer)
    x, y, z = xp.unstack(observer, axis=-1)
    r2 = x**2 + y**2
    on_axis = r2 == 0
    if not some(on_axis):
        return x, y, z, xp.sqrt(r2)
    r = xp.where(on_axis, 0.0, xp.sqrt(xp.where(on_axis, 1.0, r2)))
    return x, y, z, r


def radial_field_to_cart(x, y, r, Br, slope, r_min=0.0):
    """
    transform the radial component Br of an axisymmetric field to Bx, By

    Br is odd in r, so that Br / r is smooth. For r <= r_min it is ``slope()``,
    the limit of Br / r on the axis, which keeps the derivatives of Bx and By
    with respect to x and y on the axis, and next to it where Br has lost
    its digits. ``slope`` is a function, called only if an observer is there.
    """
    xp = array_namespace(r, Br)
    near_axis = r <= r_min
    if not some(near_axis):
        Br_r = Br / r
    else:
        Br_r = xp.where(near_axis, slope(), Br / xp.where(near_axis, 1.0, r))
    return Br_r * x, Br_r * y


def rec_obj_remover(parent, child):
    """remove known child from parent collection"""
    # pylint: disable=protected-access
    from magpylib._src.obj_classes.class_Collection import Collection  # noqa: PLC0415

    for obj in parent:
        if obj == child:
            parent._children.remove(child)
            parent._update_src_and_sens()
            return True
        if isinstance(obj, Collection) and rec_obj_remover(obj, child):
            break
    return None


def get_subclasses(cls, recursive=False):
    """Return a dictionary of subclasses by name,"""
    sub_cls = {}
    for class_ in cls.__subclasses__():
        sub_cls[class_.__name__] = class_
        if recursive:
            sub_cls.update(get_subclasses(class_, recursive=recursive))
    return sub_cls


def get_registered_sources():
    """Return all registered sources"""
    # pylint: disable=import-outside-toplevel
    from magpylib._src.obj_classes.class_BaseExcitations import (  # noqa: PLC0415
        BaseCurrent,
        BaseMagnet,
        BaseSource,
    )

    return {
        k: v
        for k, v in get_subclasses(BaseSource, recursive=True).items()
        if v not in (BaseCurrent, BaseMagnet, BaseSource)
    }


def is_notebook() -> bool:  # pragma: no cover
    """Check if execution is within a IPython environment"""
    # pylint: disable=import-outside-toplevel
    try:
        # ipython 9.17 hands out get_ipython through a module __getattr__, so
        # pylint no longer finds the name by reading the module
        # pylint: disable-next=no-name-in-module
        from IPython import get_ipython  # noqa: PLC0415

        shell = get_ipython().__class__.__name__
    except (ImportError, NameError):
        return False  # standard Python interpreter, or no IPython installed
    return shell == "ZMQInteractiveShell"  # True only for Jupyter notebook or qtconsole


def open_animation(filepath, embed=True):
    """Display a gif or mp4 file in the notebook, or open it in the system viewer.

    Return True when a viewer outside the notebook got the file: it reads it
    after this call returns, so the file must stay.
    """
    # pylint: disable=import-outside-toplevel
    if is_notebook():
        if str(filepath).lower().endswith(".gif"):
            from IPython.display import Image as IPyImage  # noqa: PLC0415
            from IPython.display import display  # noqa: PLC0415

            display(IPyImage(data=filepath, embed=embed))
        elif str(filepath).lower().endswith(".mp4"):
            from IPython.display import Video, display  # noqa: PLC0415

            display(Video(data=filepath, embed=embed))
        else:  # pragma: no cover
            msg = "Filetype not supported, only 'mp4 or 'gif' allowed."
            raise TypeError(msg)
        return False
    import webbrowser  # noqa: PLC0415

    path = Path(filepath).absolute()
    # the openers want a string, a Path raises on macOS and Linux; Windows
    # takes the path itself, as it can misread non-ASCII escapes in a file URL
    url = str(path) if sys.platform == "win32" else path.as_uri()
    if not webbrowser.open(url):
        msg = f"No viewer could open the animation, it is saved at {path}"
        warnings.warn(msg, UserWarning, stacklevel=2)
    return True


def has_parameter(func: Callable, param_name: str) -> bool:
    """Check if input function has a specific parameter"""
    # only Magpylib's own field functions are cached: they live for the whole
    # session, while a cached user callable would keep its source alive
    if (getattr(func, "__module__", None) or "").startswith("magpylib."):
        return param_name in _own_parameter_names(func)
    return param_name in signature(func, follow_wrapped=False).parameters


@cache
def _own_parameter_names(func: Callable) -> frozenset:
    """Parameter names of a Magpylib field function"""
    return frozenset(signature(func, follow_wrapped=False).parameters)


def merge_dicts_with_conflict_check(objs, *, target, identifiers, unique_fields):
    """
    Merge dictionaries ensuring unique identifier fields don't lead to conflict.

    Parameters
    ----------
    objs : list of dicts
        List of dictionaries to be merged based on identifier fields.
    target : str
        The key in the dictionaries whose values are lists to be merged.
    identifiers : list of str
        Keys used to identify a unique dictionary.
    unique_fields : list of str
        Additional keys that must not conflict across merged dictionaries.

    Returns
    -------
    dict of dicts
        Merged dictionaries with combined `target` lists, ensuring no conflicts
        in `unique_fields`.

    Raises
    ------
    ValueError
        If a conflict is detected in `unique_fields` for any `identifiers`.

    Notes
    -----
    `objs` should be a list of dictionaries. Identifiers determine uniqueness,
    and merging is done by extending the lists in the `target` key. If any of
    the `unique_fields` conflict with previously tracked identifiers, a
    `ValueError` is raised detailing the conflict.

    """
    merged_dict = {}
    tracker = {}
    for obj in objs:
        key_dict = {k: obj[k] for k in identifiers}
        key = tuple(key_dict.values())
        tracker_previous = tracker.get(key)
        tracker_actual = tuple(obj[field] for field in unique_fields)
        if key in tracker and tracker_previous != tracker_actual:
            diff = [
                f"{f!r} first got {a!r} then {t!r}"
                for f, a, t in zip(
                    unique_fields, tracker_actual, tracker_previous, strict=False
                )
                if a != t
            ]
            msg = f"Conflicting parameters detected for {key_dict}: {', '.join(diff)}."
            raise ValueError(msg)
        tracker[key] = tracker_actual

        if key not in merged_dict:
            merged_dict[key] = obj
        else:
            merged_dict[key][target] = list(
                dict.fromkeys([*merged_dict[key][target], *obj[target]])
            )
    return merged_dict


@contextmanager
def style_temp_edit(*objs, styles_temp=None):
    """Temporarily replace object styles for the duration of a render.

    When a temporary style is provided for an object, rendering reads and
    mutates that temporary style, so the original ``_style`` instance is
    untouched and gets restored as-is - preserving its identity (and any
    change observers bound to it, e.g. a GUI). When no temporary style is
    provided, rendering mutates the object's own style in place, so a snapshot
    copy is restored instead.
    """
    # pylint: disable=protected-access
    styles_temp = {} if styles_temp is None else styles_temp
    orig_styles = {}
    try:
        for obj in objs:
            style_temp = styles_temp.get(obj, None)
            orig = getattr(obj, "_style", None)
            if style_temp is not None:
                orig_styles[obj] = orig  # untouched during render; restore instance
                obj._style = style_temp
            elif orig is not None:
                orig_styles[obj] = orig.copy()  # mutated in place; restore snapshot
        yield
    finally:
        for obj, orig in orig_styles.items():
            obj._style = orig


def is_array_like(inp):
    """Return boolean on whether input is an array, list or tuple"""
    return isinstance(inp, list | tuple | np.ndarray)


def check_scipy_array_api_enabled():
    """Raise if SciPy does not take the arrays of other libraries than NumPy"""
    # SciPy reads the variable once, when it is imported, and takes any value:
    # set later, it is in the environment but not in SciPy. SciPy's own flag
    # is private; where it is missing, the variable is read instead.
    try:
        from scipy._lib._array_api_override import (  # noqa: PLC0415  # pylint: disable=import-outside-toplevel
            SCIPY_ARRAY_API as enabled,
        )
    except ImportError:
        enabled = os.environ.get("SCIPY_ARRAY_API")
    if not enabled:
        msg = (
            "Input arrays of other libraries than NumPy need the array API "
            "support of SciPy: set the environment variable SCIPY_ARRAY_API=1 "
            "before SciPy is imported."
        )
        raise RuntimeError(msg)
