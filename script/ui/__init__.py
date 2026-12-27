from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_API", "pyqt5")

from PyQt5 import QtCore


# The bundled Qt 5 runtime can decode non-ASCII virtualenv paths incorrectly.
# Configure just this process, before constructing QApplication.
_plugins = Path(QtCore.__file__).parent / "Qt5" / "plugins"
if (_plugins / "platforms").is_dir():
    QtCore.QCoreApplication.addLibraryPath(str(_plugins))
