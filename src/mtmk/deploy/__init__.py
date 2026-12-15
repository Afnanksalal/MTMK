"""On-device bundle export and single-window reference inference."""

from .runtime import DeployRuntime, LabelCatalog, WindowBuffer


def export_gates(fold: int = 0, seed: int = 0):
    from .export import export_gates as export

    return export(fold, seed)


__all__ = ["DeployRuntime", "LabelCatalog", "WindowBuffer", "export_gates"]
