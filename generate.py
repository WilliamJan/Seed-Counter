import bpy
import bmesh
import random
import os
import sys
from pathlib import Path
import re
import tempfile
from collections import defaultdict
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

from shapely.geometry import Polygon, MultiPoint, box
from shapely.ops import unary_union

import numpy as np


MIN_SEEDS = 0
MAX_SEEDS = 100
AREA_WIDTH = 5.2
AREA_LENGTH = 2.8

SPLIT = { "train" : 0.7, "test" : 0.1, "valid" : 0.2}
#SPLIT = { "train" : 1.0, "test" : 0.0, "valid" : 0.0}

TEMPLATE_PREFIX = "seed"
NUM_TEMPLATES = 5
RANDOM_Z_ROTATION = True
RANDOM_SEED = None

FILE_PREFIX = "seeds_"
CLASS_ID = 0
CONTINUE_NUMBERING = True
KEEP_LAST_RUN = False

CAMERA_HEIGHT = 3.0
RENDER_RES = (1024, 1024)

DEFAULT_DIR = Path(__file__).resolve().parent / "blender_dataset"

MIN_VISIBLE = 0.40      # every seed must be at least 60% visible
MAX_RETRIES = 100       # stops an endless loop if the settings are too strict

def polygon_area(pts):
    area = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def chain_loops(edges):
    adj = defaultdict(list)
    for eid, (a, b) in enumerate(edges):
        adj[a].append(eid)
        adj[b].append(eid)
    used = set()
    loops = []
    for eid, (a, b) in enumerate(edges):
        if eid in used:
            continue
        used.add(eid)
        loop = [a, b]
        cur = b
        while True:
            nxt = None
            for e2 in adj[cur]:
                if e2 not in used:
                    nxt = e2
                    break
            if nxt is None:
                break
            used.add(nxt)
            p, q = edges[nxt]
            other = q if p == cur else p
            if other == loop[0]:
                break
            loop.append(other)
            cur = other
        loops.append(loop)
    return loops

def get_dataset_dirs(folder):
    if DATASET_DIR.startswith("//") and not bpy.data.filepath:
        root = os.path.join(tempfile.gettempdir(), "seed_dataset")
        print("Blend file is unsaved, writing dataset to:", root)
    else:
        root = bpy.path.abspath(DATASET_DIR)
    img_dir = os.path.join(root, folder, "images")
    lbl_dir = os.path.join(root, folder, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    return img_dir, lbl_dir


def next_free_index(img_dir):
    if not CONTINUE_NUMBERING:
        return 1
    pattern = re.compile(re.escape(FILE_PREFIX) + r"(\d+)\.")
    highest = 0
    for name in os.listdir(img_dir):
        m = pattern.match(name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


# ---------- scene setup ----------

def get_templates():
    templates = []
    for i in range(1, NUM_TEMPLATES + 1):
        name = f"{TEMPLATE_PREFIX}{i}"
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != 'MESH':
            raise RuntimeError(f"Couldn't find a mesh object named '{name}'")
        templates.append(obj)
    return templates


def ensure_camera():
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("SeedCam")
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = max(AREA_WIDTH, AREA_LENGTH) * 1.05
    cam = bpy.data.objects.new("SeedCam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0, 0, CAMERA_HEIGHT)
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = RENDER_RES


# ---------- seed generation ----------

def world_bvh(obj):
    """Returns a world-space BVHTree of the object, including active modifiers."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    bm.from_object(obj, depsgraph)
    bm.transform(obj.matrix_world)
    
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree
"""
def add_difference_modifier(objects):
    # Filter to ensure only valid mesh objects are processed
    meshes = [obj for obj in objects if obj and obj.type == 'MESH']
    
    for target in meshes:
        for cutter in meshes:
            if target == cutter:
                continue
            
            # Rebuild target tree each time in case a previous cut removed the overlapping region
            target_tree = world_bvh(target)
            cutter_tree = world_bvh(cutter)
            
            if target_tree.overlap(cutter_tree):
                mod = target.modifiers.new(name=f"Diff_{cutter.name}", type='BOOLEAN')
                mod.operation = 'DIFFERENCE'
                mod.object = cutter
                
                # Apply the modifier using context override (works in Blender 3.2+ and 4.x+)
                with bpy.context.temp_override(object=target):
                    bpy.ops.object.modifier_apply(modifier=mod.name)
"""

def world_z_size(obj):
    """Returns the object's height along the world Z axis."""
    matrix = obj.matrix_world
    z_values = [(matrix @ v.co).z for v in obj.data.vertices]
    return max(z_values) - min(z_values) if z_values else 0.0


def add_difference_modifier(objects):
    """Applies a Difference modifier on overlap, only if the cutter is taller on Z than the target."""
    # Filter to ensure only valid mesh objects are processed
    meshes = [obj for obj in objects if obj and obj.type == 'MESH']
    
    for target in meshes:
        for cutter in meshes:
            if target == cutter:
                continue
            
            # Only cut if the other object is bigger on the Z axis
            # (measured each time, since a previous cut may have changed the target's height)
            if world_z_size(cutter) <= world_z_size(target):
                continue
            
            # Rebuild target tree each time in case a previous cut removed the overlapping region
            target_tree = world_bvh(target)
            cutter_tree = world_bvh(cutter)
            
            if target_tree.overlap(cutter_tree):
                mod = target.modifiers.new(name=f"Diff_{cutter.name}", type='BOOLEAN')
                mod.operation = 'DIFFERENCE'
                mod.object = cutter
                
                # Apply the modifier using context override (works in Blender 3.2+ and 4.x+)
                with bpy.context.temp_override(object=target):
                    bpy.ops.object.modifier_apply(modifier=mod.name)


def scatter(templates, count, collection):
    """Create `count` copies at random spots. Index 0 = seed #1."""
    seeds = []
    for n in range(count):
        src = random.choice(templates)
        obj = src.copy()
        obj.data = src.data.copy()          # own mesh so we can edit it
        obj.name = f"run_seed_{n + 1:03d}"
        obj.modifiers.clear()
        obj.hide_render = False
        obj.hide_viewport = False
        collection.objects.link(obj)
        obj.location.x = random.uniform(-AREA_WIDTH / 2, AREA_WIDTH / 2)
        obj.location.y = random.uniform(-AREA_LENGTH / 2, AREA_LENGTH / 2)
        # keep the template's own Z so seeds sit where you modeled them

        # add 0-0.004 m of height, then lower by half of the amount added
        z_values = [v.co.z for v in obj.data.vertices]
        height = (max(z_values) - min(z_values)) * abs(obj.scale.z) if z_values else 0.0
        if height > 0:
            extra = random.uniform(0.0, 0.004)
            obj.scale.z *= (height + extra) / height
            obj.location.z -= extra / 2

        if RANDOM_Z_ROTATION:
            obj.rotation_euler = (src.rotation_euler.x, src.rotation_euler.y,
                                  random.uniform(0, 6.283185))
        seeds.append(obj)
    bpy.context.view_layer.update()
    return seeds

def scatter_bs(templates, count, collection):
    """Create `count` copies at random spots. Index 0 = seed #1."""
    bs = []
    for n in range(count):
        src = random.choice(templates)
        obj = src.copy()
        obj.data = src.data.copy()          # own mesh so we can edit it
        obj.name = f"run_seed_{n + 1:03d}"
        obj.modifiers.clear()
        obj.hide_render = False
        obj.hide_viewport = False
        collection.objects.link(obj)
        obj.location.x = random.uniform(-AREA_WIDTH / 2, AREA_WIDTH / 2)
        obj.location.y = random.uniform(-AREA_LENGTH / 2, AREA_LENGTH / 2)
        # keep the template's own Z so seeds sit where you modeled them
        if RANDOM_Z_ROTATION:
            obj.rotation_euler = (src.rotation_euler.x, src.rotation_euler.y,
                                  random.uniform(0, 6.283185))
        bs.append(obj)
    bpy.context.view_layer.update()
    return bs

def mesh_volume(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    vol = bm.calc_volume(signed=False) if bm.faces else 0.0
    bm.free()
    return vol


def apply_modifiers(seeds):
    """Applies every seed's booleans. Returns [(name, n_booleans, fraction_of_volume_removed)]."""
    report = []
    # highest number first, so lower seeds (the cutters) stay untouched until last
    for obj in reversed(seeds):
        if not obj.modifiers:
            continue
        n_mods = len(obj.modifiers)
        vol_before = mesh_volume(obj.data)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        new_mesh = bpy.data.meshes.new_from_object(obj.evaluated_get(deps))
        old_mesh = obj.data
        obj.modifiers.clear()
        obj.data = new_mesh
        bpy.data.meshes.remove(old_mesh)
        vol_after = mesh_volume(new_mesh)
        removed = 0.0 if vol_before <= 0 else 1.0 - vol_after / vol_before
        report.append((obj.name, n_mods, removed))
    return report


def cut_above_z(seeds, z_cut):
    for obj in seeds:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        mw = obj.matrix_world
        doomed = [v for v in bm.verts if (mw @ v.co).z > z_cut]
        if doomed:
            bmesh.ops.delete(bm, geom=doomed, context='VERTS')
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()


def seed_stats(obj):
    """Vertex/edge/face counts and world Z range, for the debug log."""
    me = obj.data
    zs = [(obj.matrix_world @ v.co).z for v in me.vertices]
    z = f"z {min(zs):.3f}..{max(zs):.3f}" if zs else "no vertices"
    return f"{len(me.vertices)}v/{len(me.edges)}e/{len(me.polygons)}f, {z}"


def cleanup(seeds, collection):
    for obj in seeds:
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    if not collection.objects:
        bpy.data.collections.remove(collection)


# ---------- YOLO segmentation labels ----------

def silhouette_edges(bm, mw, cam):
    """Fallback for seeds that are still closed solids (nothing was above Z_CUT):
    edges between a camera-facing face and a back-facing face."""
    nmat = mw.to_3x3().inverted_safe().transposed()
    cam_pos = cam.matrix_world.translation
    ortho = cam.data.type == 'ORTHO'
    to_cam = cam.matrix_world.to_quaternion() @ Vector((0, 0, 1))
    front = {}
    for f in bm.faces:
        n = nmat @ f.normal
        v = to_cam if ortho else (cam_pos - mw @ f.calc_center_median())
        front[f.index] = n.dot(v) > 0
    return [(e.verts[0].index, e.verts[1].index) for e in bm.edges
            if sum(1 for f in e.link_faces if front[f.index]) == 1]


def seed_outline_shapely(obj, scene, cam, clamp=True):
    """Project mesh faces into a 2D concave outline using Shapely."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    bm = bmesh.new()
    bm.from_object(obj, depsgraph)
    bm.transform(obj.matrix_world)

    if not bm.verts:
        bm.free()
        return None

    bmesh.ops.triangulate(bm, faces=bm.faces[:])

    vert_2d = {}
    for v in bm.verts:
        ndc = world_to_camera_view(scene, cam, v.co)
        if ndc.z > 0:
            x, y = ndc.x, 1.0 - ndc.y
            if clamp:
                x = max(0.0, min(1.0, x))
                y = max(0.0, min(1.0, y))
            vert_2d[v.index] = (x, y)

    # Convert every projected triangle into a valid 2D Shapely Polygon
    polys = []
    for f in bm.faces:
        if all(v.index in vert_2d for v in f.verts):
            poly = Polygon([vert_2d[v.index] for v in f.verts])
            if poly.is_valid and poly.area > 1e-12:
                polys.append(poly)

    bm.free()

    if not polys:
        return None

    # Merge all 2D triangles into a single exact concave silhouette
    merged = unary_union(polys)

    # If Boolean cuts split the mesh into disconnected pieces, pick the largest
    if merged.geom_type == "MultiPolygon":
        merged = max(merged.geoms, key=lambda g: g.area)

    if merged.is_empty or merged.geom_type != "Polygon":
        return None

    # Extract exterior coordinates (excluding the duplicate closing point)
    outline = list(merged.exterior.coords)[:-1]
    return outline if len(outline) >= 3 else None

def seed_outline(obj, scene, cam):
    """Project mesh vertices into normalized 2D camera coordinates."""

    depsgraph = bpy.context.evaluated_depsgraph_get()
    bm = bmesh.new()
    bm.from_object(obj, depsgraph)
    bm.transform(obj.matrix_world)

    if not bm.verts:
        bm.free()
        return None

    projected = []

    for v in bm.verts:
        ndc = world_to_camera_view(scene, cam, v.co)

        # Skip vertices behind the camera
        if ndc.z <= 0:
            continue

        x = max(0.0, min(1.0, ndc.x))
        y = max(0.0, min(1.0, 1.0 - ndc.y))

        projected.append((x, y))

    bm.free()

    if len(projected) < 3:
        return None

    # Remove duplicate points
    projected = sorted(set(projected))

    # Build a 2D convex hull (monotonic chain)
    def cross(o, a, b):
        return ((a[0] - o[0]) * (b[1] - o[1])
                - (a[1] - o[1]) * (b[0] - o[0]))

    lower = []
    for p in projected:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(projected):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]

    return hull if len(hull) >= 3 else None

def get_seed_visibility(obj, scene, cam, depsgraph):
    """Returns the fraction (0.0 to 1.0) of a seed's vertices directly visible to the camera."""
    if not obj or obj.type != 'MESH':
        return 0.0

    bm = bmesh.new()
    bm.from_object(obj, depsgraph)
    bm.transform(obj.matrix_world)

    total_verts = len(bm.verts)
    if total_verts == 0:
        bm.free()
        return 0.0

    cam_origin = cam.matrix_world.translation
    visible_count = 0

    for v in bm.verts:
        co_ndc = world_to_camera_view(scene, cam, v.co)

        # Skip vertices outside the camera's 2D view or behind the lens
        if not (co_ndc.z > 0 and 0.0 <= co_ndc.x <= 1.0 and 0.0 <= co_ndc.y <= 1.0):
            continue

        direction = v.co - cam_origin
        dist_to_vert = direction.length
        direction.normalize()

        # Cast ray from camera toward the vertex
        hit, hit_loc, _, _, hit_obj, _ = scene.ray_cast(
            depsgraph, cam_origin, direction, distance=dist_to_vert + 0.01
        )

        # Count as visible if the ray hits this exact seed (within a tiny surface tolerance)
        if hit and hit_obj == obj and (hit_loc - v.co).length < 0.005:
            visible_count += 1

    bm.free()
    return visible_count / total_verts

def write_labels(seeds, scene, path, min_visibility=0.0):
    cam = scene.camera
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    lines = []
    #for obj in seeds:
    #    if get_seed_visibility(obj, scene, cam, depsgraph) < 0.2:
    #        continue

    for obj in seeds:

        outline = seed_outline_shapely(obj, scene, cam)
        if outline is None:
            continue

        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in outline)
        lines.append(f"{CLASS_ID} {coords}")

    with open(path, "w") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)

def world_z_size(obj):
    """Returns the object's height along the world Z axis."""
    z_values = [(obj.matrix_world @ v.co).z for v in obj.data.vertices]
    return max(z_values) - min(z_values) if z_values else 0.0


def seed_footprint(obj, scene):
    """Outline of the whole seed as seen by the camera."""
    points = []
    for v in obj.data.vertices:
        p = world_to_camera_view(scene, scene.camera, obj.matrix_world @ v.co)
        if p.z > 0:
            points.append((p.x, p.y))
    return MultiPoint(points).convex_hull


def all_seeds_visible(seeds, scene, min_visible):
    """False if any seed is too covered or too far out of frame."""
    frame = box(0, 0, 1, 1)
    items = []
    for s in seeds:
        outline = seed_outline_shapely(s, scene, scene.camera, clamp=False)
        if outline is None:
            return False
        items.append((Polygon(outline), world_z_size(s)))

    for i, (shape, height) in enumerate(items):
        covers = [other for j, (other, other_height) in enumerate(items)
                  if j != i and other_height > height and other.intersects(shape)]

        visible = shape.intersection(frame)
        if covers:
            visible = visible.difference(unary_union(covers))

        if visible.area / shape.area < min_visible:
            return False
    return True

def setup_stains(bg):
    """Adds stain nodes to the background's material. Safe to call more than once."""
    nt = bg.active_material.node_tree
    nodes, links = nt.nodes, nt.links
    if "StainMix" in nodes:
        return

    bsdf = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    base = bsdf.inputs["Base Color"]

    pos = nodes.new("ShaderNodeNewGeometry")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.name = "StainNoise"
    noise.noise_dimensions = '4D'
    mask = nodes.new("ShaderNodeMapRange")
    mask.name = "StainMask"
    mix = nodes.new("ShaderNodeMix")
    mix.name = "StainMix"
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'

    links.new(pos.outputs["Position"], noise.inputs["Vector"])
    links.new(noise.outputs[0], mask.inputs["Value"])
    links.new(mask.outputs["Result"], mix.inputs[0])

    # keep the existing paper color or texture underneath
    if base.is_linked:
        links.new(base.links[0].from_socket, mix.inputs[6])
    else:
        mix.inputs[6].default_value = base.default_value
    links.new(mix.outputs[2], base)


def randomize_stains(bg):
    nodes = bg.active_material.node_tree.nodes
    noise, mask, mix = nodes["StainNoise"], nodes["StainMask"], nodes["StainMix"]

    noise.inputs["W"].default_value = random.uniform(0, 1000)      # new pattern
    noise.inputs["Scale"].default_value = random.uniform(8, 50)    # higher = smaller
    noise.inputs["Detail"].default_value = random.uniform(2, 6)

    start = random.uniform(0.55, 0.68)                             # higher = fewer stains
    mask.inputs["From Min"].default_value = start
    mask.inputs["From Max"].default_value = start + random.uniform(0.02, 0.10)   # edge softness

    # about 30% of images stay clean
    strength = 0.0 if random.random() < 0.3 else random.uniform(0.2, 0.7)
    mask.inputs["To Max"].default_value = strength

    mix.inputs[7].default_value = random.choice([
        (0.35, 0.22, 0.10, 1),    # brown
        (0.60, 0.45, 0.18, 1),    # yellowish
        (0.25, 0.25, 0.25, 1),    # gray smudge
    ])

def create_dataset(folder):
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)
    #bg = bpy.data.objects["Plane"]
    #setup_stains(bg)
    templates = get_templates()
    for t in templates:
        t.hide_render = True        # originals shouldn't show up in the pics
    ensure_camera()
    img_dir, lbl_dir = get_dataset_dirs(folder)
    scene = bpy.context.scene
    scene.render.image_settings.file_format = 'PNG'
    index = next_free_index(img_dir)

    target = round(NUM_PICS * SPLIT.get(folder))
    made = 0
    retries = 0
    count = random.randint(MIN_SEEDS, MAX_SEEDS)

    while made < target:
        collection = bpy.data.collections.new(f"SeedRun_{made + 1}")
        scene.collection.children.link(collection)
        
        bpy.data.objects["Light"].data.energy = random.uniform(500, 1700)
        t = random.random()
        bpy.data.objects["Light"].data.color = (1.0, 0.8388 + t * (0.8963 - 0.8388), 0.5776 + t * (0.8228 - 0.5776))
        #randomize_stains(bg)
    
        seeds = scatter(templates, count, collection)
        bs = scatter_bs([bpy.data.objects.get("bs1"), bpy.data.objects.get("bs2")], 20, collection)
        bpy.data.objects.get("bs1").hide_render = True
        bpy.data.objects.get("bs2").hide_render = True
        bpy.context.view_layer.update()

        if not all_seeds_visible(seeds, scene, MIN_VISIBLE):
            cleanup(seeds, collection)
            cleanup(bs, collection)
            retries += 1
            if retries >= MAX_RETRIES:
                raise RuntimeError(
                    f"{MAX_RETRIES} failed tries with {count} seeds. "
                    "Lower MIN_VISIBLE or MAX_SEEDS, or enlarge the scatter area.")
            continue

        add_difference_modifier(seeds)
        #cut_above_z(seeds, Z_CUT)

        name = f"{FILE_PREFIX}{index:04d}"

        write_labels(seeds, scene, os.path.join(lbl_dir, name + ".txt"))
        scene.render.filepath = os.path.join(img_dir, name + ".png")
        bpy.ops.render.render(write_still=True)

        index += 1
        made += 1
        retries = 0
        cleanup(seeds, collection)
        cleanup(bs, collection)
        count = random.randint(MIN_SEEDS, MAX_SEEDS)

    print(f"Done.\n  images: {img_dir}\n  labels: {lbl_dir}")


def main():
    global DATASET_DIR, NUM_PICS
    
    if "--" in sys.argv:
        args = sys.argv[sys.argv.index("--") + 1:]
    else:
        args = []

    if "--out" in args:
        DATASET_DIR = str(Path(args[args.index("--out") + 1]).resolve())
    else:
        DATASET_DIR = str(DEFAULT_DIR)

    if "--amount" in args:
        NUM_PICS = int(args[args.index("--amount") + 1])
    else:
        NUM_PICS = 200

    create_dataset("train")
    create_dataset("test")
    create_dataset("valid")

if __name__ == "__main__":
    main()