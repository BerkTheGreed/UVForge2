"""Package-wide constants.

Kept in its own tiny module so every sub-module can import the package
name (needed for preferences lookup) without circular imports.  Installed
as an extension the package name is ``bl_ext.<repo>.uv_forge``, loaded
from a plain folder, as the tests do, it is just ``uv_forge``.
"""

PACKAGE = __package__ or "uv_forge"
NAME = "UV Forge"
VERSION = (2, 2, 0)
VERSION_STR = ".".join(str(v) for v in VERSION)
