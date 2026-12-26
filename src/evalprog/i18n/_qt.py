"""Wrappers around Qt and matplotlib for the German interface (see __init__.py)."""

from __future__ import annotations

import inspect

from PySide6 import QtCore, QtGui, QtWidgets

from . import SHOWN, SRC, _tr_exact, language, tr

PROP = "_i18n_"


def _strings(args, kw):
    """Translate every str / list-of-str argument (for calls where all texts are visible)."""
    def one(a):
        if isinstance(a, str):
            return tr(a)
        if isinstance(a, (list, tuple)) and a and all(isinstance(x, str) for x in a):
            return [tr(x) for x in a]
        return a
    return [one(a) for a in args], {k: one(v) for k, v in kw.items()}


def _remember(obj, key: str, src: str, shown: str):
    if isinstance(obj, QtCore.QObject):
        obj.setProperty(PROP + key, [src, shown] if src != shown else None)


def _original(obj, key: str, shown: str) -> str:
    pair = obj.property(PROP + key)
    return pair[0] if pair and pair[1] == shown else shown


def _setter(cls, name: str, key: str):
    orig = getattr(cls, name)

    def f(self, text, *a, **kw):
        shown = tr(text)
        orig(self, shown, *a, **kw)
        if isinstance(text, str):
            _remember(self, key, text, shown)
    setattr(cls, name, f)


def _getter(cls, name: str, key: str):
    orig = getattr(cls, name)

    def f(self):
        return _original(self, key, orig(self))
    setattr(cls, name, f)


def _init(cls, key: str = "text"):
    """Constructor: the first str argument is the visible text."""
    orig = cls.__init__

    def f(self, *args, **kw):
        args = list(args)
        src = shown = None
        for i, a in enumerate(args):
            if isinstance(a, str):
                src, shown = a, tr(a)
                args[i] = shown
                break
        for k in ("text", "title"):
            if isinstance(kw.get(k), str):
                src, shown = kw[k], tr(kw[k])
                kw[k] = shown
        orig(self, *args, **kw)
        if src is not None:
            _remember(self, key, src, shown)
            if isinstance(self, QtWidgets.QMenu):       # its entry in the menu bar
                _remember(self.menuAction(), "text", src, shown)
    cls.__init__ = f


def _all_args(cls, name: str, static: bool = False):
    orig = getattr(cls, name)

    def f(*args, **kw):
        args, kw = _strings(args, kw)
        return orig(*args, **kw)
    setattr(cls, name, staticmethod(f) if static else f)


def _creator(cls, name: str):
    orig = getattr(cls, name)

    def f(self, *args, **kw):
        src = next((a for a in args if isinstance(a, str)), None)
        args, kw = _strings(args, kw)
        new = orig(self, *args, **kw)
        if src is not None and isinstance(new, QtCore.QObject):
            shown = tr(src)
            if isinstance(new, QtWidgets.QMenu):
                _remember(new, "title", src, shown)
                _remember(new.menuAction(), "text", src, shown)
            else:
                _remember(new, "text", src, shown)
        return new
    setattr(cls, name, f)


# ------------------------------------------------------------------ plain widgets

def _widgets():
    w = QtWidgets
    for cls in (w.QLabel, w.QPushButton, w.QCheckBox, w.QRadioButton, w.QToolButton):
        _init(cls)
    _init(w.QGroupBox, "title")
    _init(w.QMenu, "title")
    _init(QtGui.QAction)
    for cls in (w.QLabel, w.QAbstractButton, QtGui.QAction):
        _setter(cls, "setText", "text")
        _getter(cls, "text", "text")
    for cls in (w.QGroupBox, w.QMenu):
        _setter(cls, "setTitle", "title")
        _getter(cls, "title", "title")
    for name, getter, key in (("setToolTip", "toolTip", "tip"), ("setWindowTitle", "windowTitle", "window")):
        _setter(w.QWidget, name, key)
        _getter(w.QWidget, getter, key)
    _setter(QtGui.QAction, "setToolTip", "tip")
    _setter(QtGui.QAction, "setStatusTip", "status")
    for cls, name in ((w.QLineEdit, "setPlaceholderText"), (w.QPlainTextEdit, "setPlaceholderText"),
                      (w.QTextEdit, "setPlaceholderText"), (w.QComboBox, "setPlaceholderText"),
                      (w.QAbstractSpinBox, "setSpecialValueText"), (w.QPlainTextEdit, "appendPlainText")):
        if hasattr(cls, name):
            _all_args(cls, name)
    # methods that create an action / menu / button: remember the original on the new object
    for cls, names in ((w.QWidget, ("addAction",)), (w.QMenu, ("addAction", "addMenu", "addSection")),
                       (w.QMenuBar, ("addMenu", "addAction")), (w.QToolBar, ("addAction",)),
                       (w.QDialogButtonBox, ("addButton",)), (w.QMessageBox, ("addButton",))):
        for name in names:
            _creator(cls, name)
    for cls, names in ((w.QStatusBar, ("showMessage",)), (w.QMessageBox, ("setText", "setInformativeText")),
                       (w.QProgressDialog, ("setLabelText", "setCancelButtonText")),
                       (QtGui.QPainter, ("drawText",))):
        for name in names:
            _all_args(cls, name)

    for cls in (w.QMessageBox, w.QProgressDialog):
        orig = cls.__init__

        def init(self, *args, _orig=orig, **kw):
            args, kw = _strings(args, kw)
            _orig(self, *args, **kw)
        cls.__init__ = init
    for name in ("information", "warning", "critical", "question", "about"):
        _all_args(w.QMessageBox, name, static=True)

    add_row = w.QFormLayout.addRow

    def addRow(self, *args):
        if len(args) == 2 and isinstance(args[0], str):
            shown = tr(args[0])
            add_row(self, shown, args[1])
            label = self.labelForField(args[1])
            if label is not None:
                _remember(label, "text", args[0], shown)
        else:
            add_row(self, *[tr(a) if isinstance(a, str) else a for a in args])
    w.QFormLayout.addRow = addRow

    # dialogs: only title and label, never paths or file filters
    for name in ("getOpenFileName", "getOpenFileNames", "getSaveFileName", "getExistingDirectory"):
        orig = getattr(w.QFileDialog, name)

        def dialog(parent=None, caption="", *a, _orig=orig, **kw):
            return _orig(parent, tr(caption), *a, **kw)
        setattr(w.QFileDialog, name, staticmethod(dialog))
    for name in ("getText", "getInt", "getDouble", "getMultiLineText"):
        orig = getattr(w.QInputDialog, name)

        def ask(parent, title, label, *a, _orig=orig, **kw):
            return _orig(parent, tr(title), tr(label), *a, **kw)
        setattr(w.QInputDialog, name, staticmethod(ask))
    get_item = w.QInputDialog.getItem

    def getItem(parent, title, label, items, *a, **kw):
        items = list(items)
        shown = [_tr_exact(x) for x in items]
        text, ok = get_item(parent, tr(title), tr(label), shown, *a, **kw)
        return (items[shown.index(text)] if text in shown else text), ok
    w.QInputDialog.getItem = staticmethod(getItem)


# ------------------------------------------------------------------ tabs

def _tabs():
    cls = QtWidgets.QTabWidget
    add, insert, set_text, get_text = cls.addTab, cls.insertTab, cls.setTabText, cls.tabText

    def addTab(self, page, *args):
        src = next((a for a in args if isinstance(a, str)), None)
        args = [tr(a) if isinstance(a, str) else a for a in args]
        if src is not None:
            _remember(page, "tab", src, tr(src))
        return add(self, page, *args)

    def insertTab(self, index, page, *args):
        src = next((a for a in args if isinstance(a, str)), None)
        args = [tr(a) if isinstance(a, str) else a for a in args]
        if src is not None:
            _remember(page, "tab", src, tr(src))
        return insert(self, index, page, *args)

    def setTabText(self, index, text):
        page = self.widget(index)
        if page is not None:
            _remember(page, "tab", text, tr(text))
        set_text(self, index, tr(text))

    def tabText(self, index):
        shown, page = get_text(self, index), self.widget(index)
        return shown if page is None else _original(page, "tab", shown)

    cls.addTab, cls.insertTab, cls.setTabText, cls.tabText = addTab, insertTab, setTabText, tabText
    _all_args(cls, "setTabToolTip")


# ------------------------------------------------------------------ combo boxes

def _combo_source(cb, shown: str) -> str:
    """English original of a shown entry of this combo box."""
    for i in range(cb.count()):
        if cb.itemData(i, SHOWN) == shown:
            return cb.itemData(i, SRC)
    return getattr(cb, "_i18n_rev", {}).get(shown, shown)


class _SourceSignal:
    """currentTextChanged / textActivated, delivering the English original."""

    def __init__(self, cls, name):
        self.signal = cls.__dict__[name]

    def __get__(self, obj, owner=None):
        if obj is None:
            return self.signal
        return _Bound(obj, self.signal.__get__(obj, owner))


def _positional(slot) -> int:
    try:
        params = inspect.signature(slot).parameters.values()
    except (TypeError, ValueError):
        return 1
    n = 0
    for p in params:
        if p.kind == p.VAR_POSITIONAL:
            return 1
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            n += 1
    return min(n, 1)


class _Bound:
    def __init__(self, combo, signal):
        self.combo, self.signal = combo, signal

    def connect(self, slot, *a):
        combo, n = self.combo, _positional(slot)

        def forward(text, _slot=slot):
            if n:
                _slot(_combo_source(combo, text))
            else:
                _slot()
        return self.signal.connect(forward, *a)

    def emit(self, *args):
        self.signal.emit(*args)

    def disconnect(self, *args):
        return self.signal.disconnect()


def _combos():
    cls = QtWidgets.QComboBox
    add, insert, set_item, item_text = cls.addItem, cls.insertItem, cls.setItemText, cls.itemText
    current, find, set_current = cls.currentText, cls.findText, cls.setCurrentText

    def prepare(cb, src):
        shown = tr(src)
        if shown != src:
            if not hasattr(cb, "_i18n_rev"):
                cb._i18n_rev = {}
            cb._i18n_rev[shown] = src
        return shown

    def mark(cb, i, src, shown):
        if src != shown:
            cb.setItemData(i, src, SRC)
            cb.setItemData(i, shown, SHOWN)

    def put(cb, index, args):
        args = list(args)
        k = next((i for i, a in enumerate(args) if isinstance(a, str)), None)
        src = shown = None
        if k is not None:
            src = args[k]
            shown = args[k] = prepare(cb, src)
        if index is None:
            index = cb.count()
            add(cb, *args)
        else:
            index = min(max(index, 0), cb.count())
            insert(cb, index, *args)
        if src is not None:
            mark(cb, index, src, shown)

    def addItem(self, *args):
        put(self, None, args)

    def insertItem(self, index, *args):
        put(self, index, args)

    def addItems(self, texts):
        for t in texts:
            put(self, None, [t])

    def insertItems(self, index, texts):
        for k, t in enumerate(texts):
            put(self, index + k, [t])

    def setItemText(self, i, text):
        shown = prepare(self, text)
        set_item(self, i, shown)
        self.setItemData(i, text if shown != text else None, SRC)
        self.setItemData(i, shown if shown != text else None, SHOWN)

    def itemText(self, i):
        shown = item_text(self, i)
        return self.itemData(i, SRC) if self.itemData(i, SHOWN) == shown else shown

    def currentText(self):
        shown = current(self)
        i = self.currentIndex()
        if i >= 0 and self.itemData(i, SHOWN) == shown:
            return self.itemData(i, SRC)
        return _combo_source(self, shown)

    def findText(self, text, *a):
        for i in range(self.count()):
            if self.itemData(i, SRC) == text:
                return i
        return find(self, text, *a)

    def setCurrentText(self, text):
        i = findText(self, text)
        if i >= 0:
            self.setCurrentIndex(i)
        else:
            set_current(self, text)

    for f in (addItem, insertItem, addItems, insertItems, setItemText, itemText, currentText, findText,
              setCurrentText):
        setattr(cls, f.__name__, f)
    for name in ("currentTextChanged", "textActivated"):
        setattr(cls, name, _SourceSignal(cls, name))


# ------------------------------------------------------------------ list / table / tree entries

def _items():
    w = QtWidgets
    for cls in (w.QListWidgetItem, w.QTableWidgetItem):
        orig_init, set_text, get_text = cls.__init__, cls.setText, cls.text

        def init(self, *args, _orig=orig_init):
            args = list(args)
            k = next((i for i, a in enumerate(args) if isinstance(a, str)), None)
            src = args[k] if k is not None else None
            if src is not None:
                args[k] = _tr_exact(src)
            _orig(self, *args)
            if src is not None and args[k] != src:
                self.setData(SRC, src)
                self.setData(SHOWN, args[k])

        def setText(self, text, _set=set_text):
            shown = _tr_exact(text)
            _set(self, shown)
            if shown != text:
                self.setData(SRC, text)
                self.setData(SHOWN, shown)

        def text(self, _get=get_text):
            shown = _get(self)
            return self.data(SRC) if self.data(SHOWN) == shown else shown

        cls.__init__, cls.setText, cls.text = init, setText, text

    lw = w.QListWidget
    add, add_many, insert = lw.addItem, lw.addItems, lw.insertItem

    def addItem(self, item):
        add(self, w.QListWidgetItem(item) if isinstance(item, str) else item)

    def addItems(self, texts):
        for t in texts:
            addItem(self, t)

    def insertItem(self, row, item):
        insert(self, row, w.QListWidgetItem(item) if isinstance(item, str) else item)
    lw.addItem, lw.addItems, lw.insertItem = addItem, addItems, insertItem

    table = w.QTableWidget
    h_labels, v_labels = table.setHorizontalHeaderLabels, table.setVerticalHeaderLabels

    def header(setter, item_setter):
        def f(self, labels):
            labels = list(labels)
            setter(self, labels)
            for i, src in enumerate(labels):
                if _tr_exact(str(src)) != str(src):
                    item_setter(self, i, w.QTableWidgetItem(str(src)))
        return f
    table.setHorizontalHeaderLabels = header(h_labels, table.setHorizontalHeaderItem)
    table.setVerticalHeaderLabels = header(v_labels, table.setVerticalHeaderItem)

    tree = w.QTreeWidgetItem
    tree_init, tree_set, tree_text = tree.__init__, tree.setText, tree.text

    def init(self, *args):
        args = list(args)
        k = next((i for i, a in enumerate(args) if isinstance(a, (list, tuple))), None)
        src = list(args[k]) if k is not None else []
        if k is not None:
            args[k] = [_tr_exact(str(x)) for x in src]
        tree_init(self, *args)
        for col, s in enumerate(src):
            if args[k][col] != s:
                self.setData(col, SRC, s)
                self.setData(col, SHOWN, args[k][col])

    def setText(self, col, text):
        shown = _tr_exact(text)
        tree_set(self, col, shown)
        if shown != text:
            self.setData(col, SRC, text)
            self.setData(col, SHOWN, shown)

    def text(self, col):
        shown = tree_text(self, col)
        return self.data(col, SRC) if self.data(col, SHOWN) == shown else shown
    tree.__init__, tree.setText, tree.text = init, setText, text

    for name in ("setHeaderLabels", "setHeaderLabel"):
        _all_args(w.QTreeWidget, name)


# ------------------------------------------------------------------ plots

def _plots():
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, FigureBase
    from mpl_toolkits.mplot3d.axes3d import Axes3D

    for cls, names in ((Axes, ("set_xlabel", "set_ylabel", "set_title")),
                       (Axes3D, ("set_xlabel", "set_ylabel", "set_zlabel", "set_title")),
                       (FigureBase, ("suptitle", "supxlabel", "supylabel"))):
        for name in names:
            orig = getattr(cls, name)

            def f(self, label, *a, _orig=orig, **kw):
                return _orig(self, tr(label), *a, **kw)
            setattr(cls, name, f)


def _qt_own_texts():
    """Qt's standard buttons (OK, Cancel, Yes, ...)."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    translator = QtCore.QTranslator(app)
    path = QtCore.QLibraryInfo.path(QtCore.QLibraryInfo.TranslationsPath)
    if translator.load("qtbase_de", path):
        app.installTranslator(translator)


def patch():
    if language() == "de":
        _qt_own_texts()
    _widgets()
    _tabs()
    _combos()
    _items()
    _plots()
