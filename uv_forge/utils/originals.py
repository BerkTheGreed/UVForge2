"""Hidden, untouched copies of the objects whose mesh a tool replaces. They lie in a collection that is excluded from
the view layer: not drawn, not rendered, not exported."""

import bpy

COLLECTION = "UV Forge Originals"
OF = "uvforge_original_of"


def keep(context, obj):
    """Puts a copy of an object there"""
    scene = context.scene
    coll = bpy.data.collections.get(COLLECTION) or bpy.data.collections.new(COLLECTION)
    if coll not in scene.collection.children_recursive:
        scene.collection.children.link(coll)
    copy = obj.copy()
    copy.data = obj.data.copy()
    copy.name = obj.name + "_original"
    copy.data.name = obj.data.name + "_original"
    copy[OF] = obj.name
    coll.objects.link(copy)
    layer = _layer(context.view_layer.layer_collection, coll)
    if layer is not None:
        layer.exclude = True
    return copy


def _layer(layer, coll):
    if layer.collection == coll:
        return layer
    return next(filter(None, (_layer(child, coll) for child in layer.children)), None)


def of(obj):
    """The copies kept of an object, the last one at the end"""
    coll = bpy.data.collections.get(COLLECTION)
    return [] if coll is None else [o for o in coll.objects if o.get(OF) == obj.name]


def restore(context, obj):
    """Puts the last copy back in the place of the object"""
    copy = of(obj)[-1]
    coll = bpy.data.collections[COLLECTION]
    name, mesh = obj.name, obj.data
    for c in obj.users_collection:
        c.objects.link(copy)
    coll.objects.unlink(copy)
    for child in obj.children:
        child.parent = copy
    copy.matrix_world = obj.matrix_world.copy()
    bpy.data.objects.remove(obj)
    mesh_name = mesh.name
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)
    copy.name, copy.data.name = name, mesh_name
    del copy[OF]
    copy.select_set(True)
    context.view_layer.objects.active = copy
    if not coll.objects:
        bpy.data.collections.remove(coll)
    return copy
