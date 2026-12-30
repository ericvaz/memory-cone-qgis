def classFactory(iface):
    from .plugin import MemoryConePlugin
    return MemoryConePlugin(iface)
