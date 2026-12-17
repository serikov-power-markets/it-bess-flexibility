"""itbess: batteries, EVs and data centres in the Italian power system."""
__version__ = "0.1.0"
import warnings as _w
import linopy as _lp
_w.filterwarnings("ignore", category=_lp.LinopySemanticsWarning)   # the shifted state of charge relies on the legacy treatment of absent slots (version pinned)
_w.filterwarnings("ignore", category=FutureWarning, module="linopy|pypsa")
