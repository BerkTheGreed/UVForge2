"""Reading materials, channel by channel.

A material's look is baked into atlas textures by rebuilding, for each
channel (base colour, roughness, metallic, alpha, emission, occlusion), a
*private copy* of the material whose surface is a plain Emission shader
carrying that channel.  The copy follows the shader graph the way Cycles
mixes closures:

* Principled BSDF (and Diffuse, Glossy, Metallic, Glass, Emission,
  Transparent ... shaders) hand over their inputs;
* a Mix Shader becomes a colour mix driven by the same - still live -
  factor; an Add Shader keeps the strongest opinion per channel;
* node groups are copied privately and get an extra output carrying the
  channel, so nested groups work too.

Everything feeding those inputs (image textures on any UV map,
procedurals, vertex colours, maths) is left untouched, which is why the
bake reproduces it exactly.  Original materials are never modified.
"""

import bpy

GLASS_ALPHA = 0.2          # opacity given to glass / full transmission
LUMA = (0.2126, 0.7152, 0.0722)

DEFAULTS = {
    'base_color': (0.0, 0.0, 0.0, 1.0),
    'roughness': 0.5,
    'metallic': 0.0,
    'alpha': 1.0,
    'emission': (0.0, 0.0, 0.0, 1.0),
    'ao': 1.0,
}

# What a closure says about a channel: an input name, a constant, or
# (colour input, strength input) for emission.  A missing entry means: no
# opinion on base colour / roughness / metallic, opaque, no emission.
_SIMPLE = {
    'BSDF_DIFFUSE': {'base_color': 'Color', 'roughness': 1.0, 'metallic': 0.0},
    'BSDF_GLOSSY': {'base_color': 'Color', 'roughness': 'Roughness', 'metallic': 1.0},
    'BSDF_ANISOTROPIC': {'base_color': 'Color', 'roughness': 'Roughness', 'metallic': 1.0},
    'BSDF_METALLIC': {'base_color': 'Base Color', 'roughness': 'Roughness', 'metallic': 1.0},
    'BSDF_GLASS': {'base_color': 'Color', 'roughness': 'Roughness', 'metallic': 0.0, 'alpha': GLASS_ALPHA},
    'BSDF_REFRACTION': {'base_color': 'Color', 'roughness': 'Roughness', 'metallic': 0.0,
                        'alpha': GLASS_ALPHA},
    'BSDF_TRANSLUCENT': {'base_color': 'Color', 'roughness': 1.0, 'metallic': 0.0},
    'SUBSURFACE_SCATTERING': {'base_color': 'Color', 'roughness': 1.0, 'metallic': 0.0},
    'BSDF_SHEEN': {'base_color': 'Color', 'roughness': 1.0, 'metallic': 0.0},
    'BSDF_VELVET': {'base_color': 'Color', 'roughness': 1.0, 'metallic': 0.0},
    'BSDF_TOON': {'base_color': 'Color', 'roughness': 0.5, 'metallic': 0.0},
    'BSDF_HAIR': {'base_color': 'Color', 'roughness': 0.5, 'metallic': 0.0},
    'BSDF_HAIR_PRINCIPLED': {'base_color': 'Color', 'roughness': 'Roughness', 'metallic': 0.0},
    'EEVEE_SPECULAR': {'base_color': 'Base Color', 'roughness': 'Roughness', 'metallic': 0.0,
                       'emission': ('Emissive Color', None)},
    'EMISSION': {'emission': ('Color', 'Strength')},
    'BSDF_TRANSPARENT': {'alpha': 0.0},
    'HOLDOUT': {'alpha': 0.0},
    'BSDF_RAY_PORTAL': {'alpha': 0.0},
}
_BLACK = (0.0, 0.0, 0.0, 1.0)
_EMPTY = {'base_color': None, 'roughness': None, 'metallic': None,
          'alpha': ('c', 1.0), 'emission': ('c', _BLACK)}
_TRANSPARENT = ('BSDF_TRANSPARENT', 'HOLDOUT', 'BSDF_RAY_PORTAL')


# ---------------------------------------------------------------------------
# Graph helpers (read only)
# ---------------------------------------------------------------------------

def output_node(tree):
    """The material output Cycles renders."""
    if tree is None:
        return None
    node = None
    try:
        node = tree.get_output_node('CYCLES')
    except Exception:
        node = None
    if node is None:
        outs = [n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL']
        node = next((n for n in outs if n.is_active_output), outs[0] if outs else None)
    return node


def group_output(tree):
    outs = [n for n in tree.nodes if n.type == 'GROUP_OUTPUT']
    return next((n for n in outs if n.is_active_output), outs[0] if outs else None)


def by_identifier(sockets, identifier):
    for s in sockets:
        if s.identifier == identifier:
            return s
    return None


def _inp(node, *names):
    for name in names:
        s = node.inputs.get(name)
        if s is not None:
            return s
    return None


def source(socket):
    """Output socket feeding ``socket`` - reroutes and muted nodes are
    stepped through - or None when nothing (valid) is plugged in."""
    for _ in range(64):
        if socket is None or not socket.is_linked:
            return None
        link = socket.links[0]
        if getattr(link, "is_muted", False) or not link.is_valid:
            return None
        node = link.from_node
        out = link.from_socket
        if node.type == 'REROUTE':
            socket = node.inputs[0]
            continue
        if node.mute:
            socket = next((il.from_socket for il in node.internal_links if il.to_socket == out), None)
            continue
        return out
    return None


def uses_nodes(material):
    return material is not None and material.node_tree is not None


def _const(socket):
    v = socket.default_value
    if isinstance(v, (bool, int, float)):
        return float(v)
    t = tuple(float(x) for x in v)
    if len(t) == 3:
        t += (1.0,)
    return t


def _as_float(v):
    if isinstance(v, tuple):
        return LUMA[0] * v[0] + LUMA[1] * v[1] + LUMA[2] * v[2]
    return float(v)


def _as_color(v):
    if isinstance(v, tuple):
        return tuple(v[:4]) if len(v) >= 4 else tuple(v) + (1.0,) * (4 - len(v))
    v = float(v)
    return (v, v, v, 1.0)


def _fold(op, x, y):
    if not isinstance(x, tuple) and not isinstance(y, tuple):
        return op(float(x), float(y))
    a, b = _as_color(x), _as_color(y)
    return (op(a[0], b[0]), op(a[1], b[1]), op(a[2], b[2]), 1.0)


# ---------------------------------------------------------------------------
# Looks (read only: panel display and slot grouping)
# ---------------------------------------------------------------------------

class Look:
    """What a material looks like, in the terms an atlas cares about."""
    __slots__ = ("kind", "emits", "strength", "normal", "textured")

    def __init__(self):
        self.kind = 'OPAQUE'        # OPAQUE / MASKED (cut-out) / TRANSLUCENT (glass)
        self.emits = False
        self.strength = 1.0         # largest emission strength
        self.normal = False         # has normal / bump detail
        self.textured = False       # uses image textures


def _closures(socket, live=False, depth=0):
    """(closure node, behind a texture-driven mix) for every closure that
    reaches ``socket`` through Mix / Add shaders and node groups."""
    src = source(socket)
    if src is None or depth > 8:
        return
    node = src.node
    if node.type == 'MIX_SHADER':
        live2 = live or source(node.inputs[0]) is not None
        yield from _closures(node.inputs[1], live2, depth + 1)
        yield from _closures(node.inputs[2], live2, depth + 1)
    elif node.type == 'ADD_SHADER':
        yield from _closures(node.inputs[0], live, depth + 1)
        yield from _closures(node.inputs[1], live, depth + 1)
    elif node.type == 'GROUP':
        inner = node.node_tree
        gout = group_output(inner) if inner is not None else None
        if gout is not None:
            yield from _closures(by_identifier(gout.inputs, src.identifier), live, depth + 1)
    else:
        yield node, live


def _normal_detail(src, depth=0):
    if src is None or depth > 8:
        return False
    node = src.node
    if node.type == 'NORMAL_MAP':
        return source(node.inputs.get('Color')) is not None
    if node.type == 'BUMP':
        return (source(node.inputs.get('Height')) is not None or
                _normal_detail(source(node.inputs.get('Normal')), depth + 1))
    if node.type in ('NEW_GEOMETRY', 'TEX_COORD') and src.name == 'Normal':
        return False
    return True


def _lit(color, strength):
    """Does a colour/strength pair give off light?"""
    if strength is not None and source(strength) is None and float(strength.default_value) <= 0.0:
        return False
    if color is None:
        return False
    if source(color) is not None:
        return True
    return max(tuple(color.default_value)[:3]) > 1e-4


def describe(material):
    """Read-only summary of ``material`` (cheap enough for panel drawing)."""
    look = Look()
    if not uses_nodes(material):
        return look
    tree = material.node_tree
    out = output_node(tree)
    if out is None:
        return look
    look.textured = any(n.type == 'TEX_IMAGE' and n.image is not None for n in tree.nodes)
    translucent = masked = False
    for node, live in _closures(out.inputs.get('Surface')):
        kind = node.type
        if kind in _TRANSPARENT:
            if live:
                masked = True
            else:
                translucent = True
        elif kind in ('BSDF_GLASS', 'BSDF_REFRACTION'):
            translucent = True
        elif kind == 'BSDF_PRINCIPLED':
            alpha = node.inputs.get('Alpha')
            if alpha is not None:
                if source(alpha) is not None:
                    masked = True
                elif float(alpha.default_value) < 0.98:
                    translucent = True
            trans = _inp(node, 'Transmission Weight', 'Transmission')
            if trans is not None and (source(trans) is not None or float(trans.default_value) > 0.3):
                translucent = True
        if kind in ('BSDF_PRINCIPLED', 'EMISSION'):
            color = _inp(node, 'Emission Color', 'Emission') if kind == 'BSDF_PRINCIPLED' else node.inputs.get('Color')
            strength = node.inputs.get('Emission Strength' if kind == 'BSDF_PRINCIPLED' else 'Strength')
            if _lit(color, strength):
                look.emits = True
                if strength is not None and source(strength) is None:
                    look.strength = max(look.strength, float(strength.default_value))
        for name in ('Normal', 'Coat Normal'):
            s = node.inputs.get(name)
            if s is not None and _normal_detail(source(s)):
                look.normal = True
    disp = out.inputs.get('Displacement')
    if disp is not None and source(disp) is not None:
        look.normal = True
    look.kind = 'TRANSLUCENT' if translucent else ('MASKED' if masked else 'OPAQUE')
    return look


def images_of(material, depth=0, seen=None):
    """Every image a material's node tree (and its node groups) uses."""
    out = set()
    seen = set() if seen is None else seen
    tree = material.node_tree if depth == 0 else material
    if tree is None or depth > 8 or tree.as_pointer() in seen:
        return out
    seen.add(tree.as_pointer())
    for node in tree.nodes:
        if node.type == 'TEX_IMAGE' and node.image is not None:
            out.add(node.image)
        elif node.type == 'GROUP' and node.node_tree is not None:
            out |= images_of(node.node_tree, depth + 1, seen)
    return out


def missing_images(materials):
    """Image files the materials point at that are not there (they render
    pink - the bake would copy that)."""
    import os
    missing = set()
    for mat in materials:
        if not uses_nodes(mat):
            continue
        for img in images_of(mat):
            if img.source not in {'FILE', 'SEQUENCE', 'TILED', 'MOVIE'} or img.packed_file is not None:
                continue
            path = bpy.path.abspath(img.filepath, library=img.library)
            if img.source == 'TILED':
                continue        # UDIM paths hold a <UDIM> token
            if not os.path.exists(path):
                missing.add(img.name)
    return sorted(missing)


# ---------------------------------------------------------------------------
# Channel networks (on private copies)
# ---------------------------------------------------------------------------

class _Graph:
    """Adds channel nodes to one node tree (a material copy or a group copy).

    Values are ``None`` (no opinion), ``('c', constant)`` or
    ``('s', output_socket)``; constants are folded so plain materials end
    up as a single colour."""

    def __init__(self, tree, owner):
        self.tree = tree
        self.owner = owner
        xs = [n.location.x for n in tree.nodes]
        self.x = (max(xs) if xs else 0.0) + 400.0
        self.y = 0.0

    def new(self, kind):
        node = self.tree.nodes.new(kind)
        node.location = (self.x, self.y)
        self.y -= 240.0
        return node

    def value(self, socket):
        if socket is None:
            return None
        src = source(socket)
        if src is not None:
            return ('s', src)
        if not hasattr(socket, "default_value"):
            return None
        return ('c', _const(socket))

    def feed(self, socket, val):
        if val is None or socket is None:
            return
        if val[0] == 's':
            self.tree.links.new(val[1], socket)
            return
        v = val[1]
        if socket.type == 'RGBA':
            socket.default_value = _as_color(v)
        elif socket.type == 'VALUE':
            socket.default_value = _as_float(v)
        elif socket.type == 'VECTOR':
            socket.default_value = _as_color(v)[:3]

    # -- combining -------------------------------------------------------------
    def _mix_node(self, mode, fac, a, b):
        node = self.new('ShaderNodeMix')
        node.data_type = 'RGBA'
        node.blend_type = mode
        node.clamp_factor = True
        node.clamp_result = False
        self.feed(by_identifier(node.inputs, 'Factor_Float'), fac)
        self.feed(by_identifier(node.inputs, 'A_Color'), a)
        self.feed(by_identifier(node.inputs, 'B_Color'), b)
        return ('s', by_identifier(node.outputs, 'Result_Color'))

    def mix(self, fac, a, b):
        if a is None:
            return b
        if b is None:
            return a
        if fac is None:
            fac = ('c', 0.5)
        if a[0] == 'c' and b[0] == 'c' and _as_color(a[1]) == _as_color(b[1]):
            return a                    # whatever the factor: both sides agree
        if fac[0] == 'c':
            f = min(max(_as_float(fac[1]), 0.0), 1.0)
            if f <= 1e-6:
                return a
            if f >= 1.0 - 1e-6:
                return b
            if a[0] == 'c' and b[0] == 'c':
                return ('c', _fold(lambda x, y: x + (y - x) * f, a[1], b[1]))
        return self._mix_node('MIX', fac, a, b)

    def combine2(self, mode, a, b):
        """ADD / MULTIPLY / DARKEN (min) / LIGHTEN (max) of two values."""
        if a is None:
            return b
        if b is None:
            return a
        ops = {'ADD': lambda x, y: x + y, 'MULTIPLY': lambda x, y: x * y, 'DARKEN': min, 'LIGHTEN': max}
        if a[0] == 'c' and b[0] == 'c':
            return ('c', _fold(ops[mode], a[1], b[1]))
        if mode in ('MULTIPLY', 'ADD'):
            neutral = 1.0 if mode == 'MULTIPLY' else 0.0
            for p, q in ((a, b), (b, a)):
                if p[0] == 'c' and all(abs(c - neutral) < 1e-6 for c in _as_color(p[1])[:3]):
                    return q
                if mode == 'MULTIPLY' and p[0] == 'c' and max(_as_color(p[1])[:3]) <= 1e-6:
                    return ('c', _BLACK if isinstance(p[1], tuple) else 0.0)
        return self._mix_node(mode, ('c', 1.0), a, b)

    def rgb(self, r, g, b):
        """Three grey values packed into one colour (ORM)."""
        vals = (r, g, b)
        if all(v[0] == 'c' for v in vals):
            return ('c', tuple(_as_float(v[1]) for v in vals) + (1.0,))
        node = self.new('ShaderNodeCombineColor')
        node.mode = 'RGB'
        for sock, v in zip(node.inputs, vals):
            self.feed(sock, v)
        return ('s', node.outputs[0])

    def emission(self, color, strength):
        if color is None:
            return ('c', _BLACK)
        if strength is None:
            return color
        return self.combine2('MULTIPLY', color, strength)

    # -- closures -----------------------------------------------------------
    def closure(self, out, ch, depth=0):
        """Channel ``ch`` of the closure leaving output socket ``out``."""
        node = out.node
        kind = node.type
        if kind == 'MIX_SHADER':
            a = self.closure_input(node.inputs[1], ch, depth)
            b = self.closure_input(node.inputs[2], ch, depth)
            return self.mix(self.value(node.inputs[0]), a, b)
        if kind == 'ADD_SHADER':
            a = self.closure_input(node.inputs[0], ch, depth)
            b = self.closure_input(node.inputs[1], ch, depth)
            if ch == 'emission':
                return self.combine2('ADD', a, b)
            if ch == 'alpha':
                return self.combine2('LIGHTEN', a, b)
            if ch in ('roughness', 'metallic'):
                return self.combine2('DARKEN', a, b)
            return a if a is not None else b
        if kind == 'GROUP':
            return self.group(node, out, ch, depth)
        if kind == 'BSDF_PRINCIPLED':
            return self.principled(node, ch)
        return self.simple(node, ch)

    def closure_input(self, socket, ch, depth):
        src = source(socket)
        if src is None:
            return _EMPTY.get(ch)
        return self.closure(src, ch, depth + 1)

    def principled(self, node, ch):
        if ch == 'base_color':
            return self.value(node.inputs.get('Base Color'))
        if ch == 'roughness':
            return self.value(node.inputs.get('Roughness'))
        if ch == 'metallic':
            return self.value(node.inputs.get('Metallic'))
        if ch == 'alpha':
            alpha = self.value(node.inputs.get('Alpha')) or ('c', 1.0)
            trans = self.value(_inp(node, 'Transmission Weight', 'Transmission'))
            if trans is None or (trans[0] == 'c' and _as_float(trans[1]) <= 1e-4):
                return alpha
            return self.combine2('MULTIPLY', alpha, self.mix(trans, ('c', 1.0), ('c', GLASS_ALPHA)))
        if ch == 'emission':
            return self.emission(self.value(_inp(node, 'Emission Color', 'Emission')),
                                 self.value(node.inputs.get('Emission Strength')))
        return None

    def simple(self, node, ch):
        spec = _SIMPLE.get(node.type)
        if spec is None:
            # unknown closure: borrow its colour / roughness inputs
            spec = {}
            for key, names in (('base_color', ('Color', 'Base Color')), ('roughness', ('Roughness',))):
                s = _inp(node, *names)
                if s is not None:
                    spec[key] = s.name
        entry = spec.get(ch)
        if entry is None:
            return _EMPTY.get(ch)
        if ch == 'emission':
            cname, sname = entry
            return self.emission(self.value(_inp(node, cname)),
                                 self.value(_inp(node, sname)) if sname else None)
        if isinstance(entry, str):
            return self.value(_inp(node, entry))
        return ('c', entry)

    def group(self, node, out, ch, depth):
        inner = node.node_tree
        if inner is None or depth > 8:
            return _EMPTY.get(ch)
        gout = group_output(inner)
        if gout is None or source(by_identifier(gout.inputs, out.identifier)) is None:
            return _EMPTY.get(ch)
        copy = self.owner.group_copy(node)
        src = source(by_identifier(group_output(copy).inputs, out.identifier))
        if src is None:
            return _EMPTY.get(ch)
        val = _Graph(copy, self.owner).closure(src, ch, depth + 1)
        if val is None or val[0] == 'c':
            return val
        # a value made inside the group leaves it through a new output
        item = copy.interface.new_socket(name="UVF " + ch, in_out='OUTPUT', socket_type='NodeSocketColor')
        target = by_identifier(group_output(copy).inputs, item.identifier)
        outer = by_identifier(node.outputs, item.identifier)
        if target is None or outer is None:
            return _EMPTY.get(ch)
        copy.links.new(val[1], target)
        return ('s', outer)


class Converter:
    """Channel emission networks on a private copy of a material."""

    def __init__(self, material):
        self.material = material
        self.tree = material.node_tree
        self.groups = []            # node group copies, removed with the material
        self._copies = {}
        self.graph = _Graph(self.tree, self)
        self.output = output_node(self.tree)

    def group_copy(self, node):
        key = node.as_pointer()
        copy = self._copies.get(key)
        if copy is None:
            copy = node.node_tree.copy()
            copy.name = "UVF_tmp_" + node.node_tree.name
            node.node_tree = copy
            self._copies[key] = copy
            self.groups.append(copy)
        return copy

    def channel(self, ch):
        """Value of channel ``ch`` for the whole material (None = no opinion)."""
        if ch == 'ao':
            return self._occlusion()
        if self.output is None:
            return _EMPTY.get(ch)
        src = source(self.output.inputs.get('Surface'))
        if src is None:
            return _EMPTY.get(ch)
        return self.graph.closure(src, ch)

    def channel_or_default(self, ch):
        val = self.channel(ch)
        return val if val is not None else ('c', DEFAULTS[ch])

    def _occlusion(self):
        """Ambient occlusion a glTF import keeps in its settings group."""
        for node in self.tree.nodes:
            if node.type == 'GROUP' and node.node_tree is not None:
                name = node.node_tree.name.lower()
                if name.startswith(("gltf settings", "gltf material output")):
                    val = self.graph.value(node.inputs.get('Occlusion'))
                    if val is not None and val[0] == 's':
                        return val
        return ('c', 1.0)

    def emit(self, val, default, strength=1.0):
        """Make the surface a plain emission of ``val``."""
        tree = self.tree
        if self.output is None:
            self.output = tree.nodes.new('ShaderNodeOutputMaterial')
            self.output.is_active_output = True
        em = self.graph.new('ShaderNodeEmission')
        self.graph.feed(em.inputs['Color'], val if val is not None else ('c', default))
        em.inputs['Strength'].default_value = strength
        for name in ('Surface', 'Volume'):
            sock = self.output.inputs.get(name)
            if sock is not None:
                for link in list(sock.links):
                    tree.links.remove(link)
        tree.links.new(em.outputs[0], self.output.inputs['Surface'])

    def free(self):
        for group in self.groups:
            try:
                bpy.data.node_groups.remove(group)
            except (ReferenceError, RuntimeError):
                pass
        self.groups = []


def is_const(val, target, tol=1e-3):
    """True when ``val`` is the constant ``target`` (or has no opinion)."""
    if val is None:
        return True
    if val[0] != 'c':
        return False
    if isinstance(target, tuple) or isinstance(val[1], tuple):
        a, b = _as_color(val[1]), _as_color(target)
        return all(abs(a[i] - b[i]) <= tol for i in range(3))
    return abs(float(val[1]) - float(target)) <= tol


# ---------------------------------------------------------------------------
# Private copies
# ---------------------------------------------------------------------------

def default_material(name):
    """What Cycles shows on faces without a material: plain light grey."""
    mat = bpy.data.materials.new(name)
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is not None:
        bsdf.inputs['Base Color'].default_value = (0.8, 0.8, 0.8, 1.0)
        bsdf.inputs['Roughness'].default_value = 0.5
    return mat


def bake_copy(material, name):
    """A private, bake-ready copy of ``material`` (never the original)."""
    copy = material.copy()
    copy.name = name
    for owner in (copy, getattr(copy, "cycles", None)):
        if owner is not None and hasattr(owner, "displacement_method"):
            try:
                owner.displacement_method = 'BUMP'
            except (TypeError, AttributeError):
                pass
    return copy


def add_target(material, image):
    """Image node the bake writes into (the active node of the copy)."""
    tree = material.node_tree
    node = tree.nodes.new('ShaderNodeTexImage')
    node.name = "UVF Bake Target"
    node.image = image
    xs = [n.location.x for n in tree.nodes]
    node.location = (min(xs) - 400.0 if xs else 0.0, 400.0)
    for n in tree.nodes:
        n.select = False
    node.select = True
    tree.nodes.active = node
    return node
