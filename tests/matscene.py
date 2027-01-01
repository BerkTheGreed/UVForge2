"""A test object with every kind of material Combine Materials must keep:
tiled image texture, procedural, metal, glass, emission, alpha cut-out,
bump, a node group and a Mix Shader - nine parts joined into one mesh."""

import bpy


def _mat(name):
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    return mat, tree, tree.nodes["Principled BSDF"]


def _image(name, kind='COLOR_GRID', size=256):
    img = bpy.data.images.new(name, size, size)
    img.generated_type = kind
    return img


def materials():
    mats = {}
    m, t, p = _mat("Wood")
    tex = t.nodes.new("ShaderNodeTexImage")
    tex.image = _image("T_Wood")
    t.links.new(tex.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = 0.6
    mats["Wood"] = m

    m, t, p = _mat("Paint")
    noise = t.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    ramp = t.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.05, 0.2, 0.8, 1.0)
    ramp.color_ramp.elements[1].color = (0.9, 0.85, 0.2, 1.0)
    t.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    t.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    t.links.new(noise.outputs["Fac"], p.inputs["Roughness"])
    mats["Paint"] = m

    m, t, p = _mat("Gold")
    p.inputs["Base Color"].default_value = (1.0, 0.77, 0.34, 1.0)
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = 0.25
    mats["Gold"] = m

    m, t, p = _mat("Glass")
    p.inputs["Base Color"].default_value = (0.85, 1.0, 0.92, 1.0)
    p.inputs["Roughness"].default_value = 0.05
    trans = p.inputs.get("Transmission Weight") or p.inputs.get("Transmission")
    trans.default_value = 1.0
    mats["Glass"] = m

    m, t, p = _mat("Neon")
    p.inputs["Base Color"].default_value = (0.05, 0.05, 0.05, 1.0)
    (p.inputs.get("Emission Color") or p.inputs.get("Emission")).default_value = (1.0, 0.1, 0.05, 1.0)
    p.inputs["Emission Strength"].default_value = 6.0
    mats["Neon"] = m

    m, t, p = _mat("Leaf")
    p.inputs["Base Color"].default_value = (0.1, 0.55, 0.1, 1.0)
    chk = t.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 4.0
    coord = t.nodes.new("ShaderNodeTexCoord")
    t.links.new(coord.outputs["UV"], chk.inputs["Vector"])
    chk.inputs["Color1"].default_value = (1.0, 1.0, 1.0, 1.0)
    chk.inputs["Color2"].default_value = (0.0, 0.0, 0.0, 1.0)
    t.links.new(chk.outputs["Fac"], p.inputs["Alpha"])
    if hasattr(m, "blend_method"):
        m.blend_method = 'HASHED'
    mats["Leaf"] = m

    m, t, p = _mat("Bumpy")
    p.inputs["Base Color"].default_value = (0.4, 0.45, 0.55, 1.0)
    noise = t.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 12.0
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.8
    bump.inputs["Distance"].default_value = 0.2     # Blender 5 defaults to 1 mm (barely visible)
    t.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    t.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    mats["Bumpy"] = m

    grp = bpy.data.node_groups.new("PBR Group", "ShaderNodeTree")
    grp.interface.new_socket("BSDF", in_out='OUTPUT', socket_type='NodeSocketShader')
    grp.interface.new_socket("Tint", in_out='INPUT', socket_type='NodeSocketColor')
    gin = grp.nodes.new("NodeGroupInput")
    gout = grp.nodes.new("NodeGroupOutput")
    gp = grp.nodes.new("ShaderNodeBsdfPrincipled")
    gtex = grp.nodes.new("ShaderNodeTexImage")
    gtex.image = _image("T_Grid", 'UV_GRID')
    mix = grp.nodes.new("ShaderNodeMix")
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1.0
    grp.links.new(gtex.outputs["Color"], [s for s in mix.inputs if s.identifier == 'A_Color'][0])
    grp.links.new(gin.outputs[0], [s for s in mix.inputs if s.identifier == 'B_Color'][0])
    grp.links.new([s for s in mix.outputs if s.identifier == 'Result_Color'][0], gp.inputs["Base Color"])
    gp.inputs["Roughness"].default_value = 0.35
    grp.links.new(gp.outputs[0], gout.inputs[0])
    m, t, p = _mat("Grouped")
    gnode = t.nodes.new("ShaderNodeGroup")
    gnode.node_tree = grp
    gnode.inputs[0].default_value = (1.0, 0.6, 0.6, 1.0)
    out = t.get_output_node('ALL') if hasattr(t, "get_output_node") else t.nodes["Material Output"]
    t.links.new(gnode.outputs[0], out.inputs["Surface"])
    mats["Grouped"] = m

    m, t, p = _mat("Mixed")
    t.nodes.remove(p)
    diff = t.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (0.8, 0.1, 0.1, 1.0)
    glossy = t.nodes.new("ShaderNodeBsdfGlossy" if hasattr(bpy.types, "ShaderNodeBsdfGlossy")
                         else "ShaderNodeBsdfAnisotropic")
    glossy.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1.0)
    glossy.inputs["Roughness"].default_value = 0.2
    grad = t.nodes.new("ShaderNodeTexGradient")
    mixs = t.nodes.new("ShaderNodeMixShader")
    t.links.new(grad.outputs["Fac"], mixs.inputs[0])
    t.links.new(diff.outputs[0], mixs.inputs[1])
    t.links.new(glossy.outputs[0], mixs.inputs[2])
    out = t.nodes["Material Output"]
    t.links.new(mixs.outputs[0], out.inputs["Surface"])
    mats["Mixed"] = m
    return mats


def build(name="Props"):
    """Nine primitives in a 3 x 3 grid, one material each, joined."""
    mats = materials()
    parts = (
        ("Wood", lambda: bpy.ops.mesh.primitive_cube_add(size=1.4)),
        ("Paint", lambda: bpy.ops.mesh.primitive_uv_sphere_add(radius=0.8, segments=32, ring_count=16)),
        ("Gold", lambda: bpy.ops.mesh.primitive_cylinder_add(radius=0.6, depth=1.4, vertices=32)),
        ("Glass", lambda: bpy.ops.mesh.primitive_cube_add(size=1.2)),
        ("Neon", lambda: bpy.ops.mesh.primitive_torus_add(major_radius=0.6, minor_radius=0.2)),
        ("Leaf", lambda: bpy.ops.mesh.primitive_plane_add(size=1.5)),
        ("Bumpy", lambda: bpy.ops.mesh.primitive_monkey_add(size=1.4)),
        ("Grouped", lambda: bpy.ops.mesh.primitive_cone_add(radius1=0.7, depth=1.4, vertices=24)),
        ("Mixed", lambda: bpy.ops.mesh.primitive_ico_sphere_add(radius=0.75, subdivisions=3)),
    )
    objs = []
    for i, (mat_name, add) in enumerate(parts):
        add()
        obj = bpy.context.active_object
        obj.location = ((i % 3) * 2.0 - 2.0, 0.0, (i // 3) * 2.0)
        if mat_name == "Leaf":
            obj.rotation_euler = (1.5708, 0.0, 0.0)
        if mat_name == "Wood":
            # a tiling texture: UVs run 0..2
            uv = obj.data.uv_layers.active.data
            for loop in uv:
                loop.uv = (loop.uv[0] * 2.0, loop.uv[1] * 2.0)
        obj.data.materials.append(mats[mat_name])
        objs.append(obj)
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    for obj in objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.shade_smooth()
    return obj


def stage(obj):
    """Camera, sun and a soft white world for render comparisons."""
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -9.5, 2.4)
    cam.rotation_euler = (1.5708, 0.0, 0.0)
    cam_data.lens = 32
    scene.camera = cam
    sun_data = bpy.data.lights.new("Sun", 'SUN')
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Sun", sun_data)
    sun.rotation_euler = (0.8, 0.2, 0.5)
    scene.collection.objects.link(sun)
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.6, 0.62, 0.65, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    return cam
