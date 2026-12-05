"""Offline renderer for single Anno 117 islands (OpenGL 4.3 via moderngl, headless).

Draws an oblique perspective view like the in-game camera from the real island data:
  * terrain mesh from the render height map (0.5 tile spacing)
  * the game's material diffuse textures (graphics_library.rda), blended per pixel from the
    6-layer material maps (layer 0 at the bottom, lerp-over, height-texture modulated)
  * grit (BC5 GritMap2, red = grass on rock) using the material set's grit texture
  * sea at 0 m with depth colour, river ribbons from the river Bezier curves (w = full width)
  * props (trees, bushes, rocks, cliffs, waterfalls, sandbanks) as shapes fitted into the bounding
    boxes from their .cfg files, with the instance rotation and scale
  * sun light with shadow map

    python render_island.py og:roman_island_extralarge_04 out.png --view overview
    python render_island.py sv:1.6 out.png --at 250 300 --dist 120
"""
import argparse
import os
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

import annoscene

ROOT = Path(__file__).resolve().parent
TEX = ROOT/'work/render-tex'
PROPS = ROOT/'work/render-props'
MATSET = ROOT/'work/game-extract/data/base/graphics/library/environment/material_sets/roman_materialset_02.xml'
TS = 1024                        # texture array resolution
# GUI: volcanic DLC islands (VS / VM / K) carry roman_materialset_02_volcanic - their material IDs index THAT set; the
# Latium atlas painted them in Latium colours.  atlas-volcanic.npz = same layout (rgba, rep, sharp, grit), built by R4a.
VOLCANIC_ATLAS = ROOT/'work/r4a/atlas-volcanic.npz'


# ---------------------------------------------------------------- material textures
def material_table():
    text = MATSET.read_text(encoding='utf-8', errors='replace')
    out = {}
    for m in re.finditer(r'<Material><ID>(\d+)</>.*?<FileName>(.*?)</>.*?<Repetition>(.*?)</>.*?<AlphaSharpness>(.*?)</>', text, re.S):
        out[int(m.group(1))] = (m.group(2), float(m.group(3)), float(m.group(4)))
    grit = re.search(r'<GritDiffuseTexture>(.*?)</>', text).group(1)
    return out, grit


def _dds(path_psd):
    p = TEX/re.sub(r'\.(psd|png)$', '_0.dds', path_psd.replace('\\', '/'))
    return Image.open(p) if p.exists() else None


def is_volcanic(material_set):
    """True for the volcanic DLC material set (Terrain/MaterialSetFileName of the island)."""
    return 'volcanic' in str(material_set or '').lower()


def atlas(volcanic=False):
    if volcanic:                     # volcanic material set (VS / VM / K): own atlas, never the Latium textures
        z = np.load(VOLCANIC_ATLAS)
        return z['rgba'], z['rep'], z['sharp'], z['grit']
    cache = TEX/'atlas.npz'
    table, grit = material_table()
    if cache.exists():
        z = np.load(cache)
        return z['rgba'], z['rep'], z['sharp'], z['grit']
    rgba = np.zeros((32, TS, TS, 4), np.uint8)
    rgba[..., 0] = 255; rgba[..., 2] = 255; rgba[..., 3] = 128      # unknown ids show magenta
    rep = np.full(32, 4., np.float32); sharp = np.ones(32, np.float32)
    for mid, (xml, r, s) in table.items():
        t = (TEX/xml).read_text(encoding='utf-8', errors='replace')
        diff = re.search(r'<DiffuseFileName>(.*?)</', t).group(1)
        hm = re.search(r'<HeightFileName>(.*?)</', t)
        d = _dds(diff).convert('RGB').resize((TS, TS), Image.Resampling.LANCZOS)
        hgt = _dds(hm.group(1)) if hm else None
        if hgt is None:       # e.g. grass_01_f_dark: use the family height map
            hgt = _dds(str(Path(diff).parent.parent/(Path(diff).parent.parent.name+'_height.psd')).replace('\\', '/'))
        hgt = hgt.convert('L').resize((TS, TS), Image.Resampling.BILINEAR) if hgt else Image.new('L', (TS, TS), 128)
        rgba[mid, ..., :3] = np.asarray(d); rgba[mid, ..., 3] = np.asarray(hgt)
        rep[mid], sharp[mid] = r, s
    g = np.asarray(_dds(grit).convert('RGB').resize((TS, TS), Image.Resampling.LANCZOS))
    np.savez(cache, rgba=rgba, rep=rep, sharp=sharp, grit=g)
    return rgba, rep, sharp, g


# ---------------------------------------------------------------- props
KINDS = ('tree', 'bush', 'rock', 'cliff', 'water', 'sand', 'dead')
COLOR = {'laurus': (.16, .27, .09), 'maritime_pine': (.14, .25, .10), 'cypress': (.09, .19, .07),
         'stonepine': (.18, .30, .11), 'bush': (.20, .30, .11), 'dead': (.33, .27, .20),
         'rock': (.66, .62, .55), 'cliff': (.70, .66, .58), 'water': (.92, .95, .97), 'sand': (.78, .70, .54)}


@lru_cache(None)
def prop_bounds(name):
    p = PROPS/name
    if not p.exists():
        return None
    t = p.read_text(encoding='utf-8', errors='replace')[:3000]
    g = lambda k: float(re.search(rf'<{k}>([-\d.eE]+)<', t).group(1))
    try:
        return np.array([g('Center.x'), g('Center.y'), g('Center.z')]), np.array([g('Extent.x'), g('Extent.y'), g('Extent.z')])
    except AttributeError:
        return None


def classify(name):
    n = name.lower()
    if '/effects/water/' in n:
        return 'water', COLOR['water']
    if 'sandbank' in n:
        return 'sand', COLOR['sand']
    if '/trees/' in n:
        if 'dead' in n:
            return 'dead', COLOR['dead']
        for k in ('laurus', 'maritime_pine', 'cypress', 'stonepine'):
            if k in n:
                return 'tree', COLOR[k]
        return 'tree', COLOR['laurus']
    if '/bushes/' in n:
        return 'bush', COLOR['bush']
    if 'roman_cliff' in n:
        return 'cliff', COLOR['cliff']
    if '/rocks/' in n:
        return 'rock', COLOR['rock']
    return None, None


def quat_mat(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def prop_instances(props):
    """Per kind: list of (4x4 model matrix of the fitted unit shape, rgb)."""
    out = {k: [] for k in KINDS}
    rng = np.random.default_rng(1)
    for name, pos, rot, scale in props:
        kind, col = classify(name)
        b = prop_bounds(name)
        if kind is None or b is None:
            continue
        c, e = b
        e = np.maximum(np.abs(e), .15)
        if kind in ('tree', 'bush'):
            c = c+np.array([0, e[1]*.22, 0]); e = e*np.array([.95, .78, .95])
        if kind == 'sand':
            e = e*np.array([1, .3, 1])
        R = quat_mat(rot)
        M = np.eye(4)
        M[:3, :3] = R@np.diag(scale)@np.diag(e)
        M[:3, 3] = np.array(pos)+R@(np.array(scale)*c)
        jitter = 1+.08*rng.standard_normal()
        out[kind].append((M, np.clip(np.array(col)*jitter, 0, 1)))
    return out


def icosphere(sub=2, rough=0.):
    t = (1+5**.5)/2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float)/np.linalg.norm(p) for p in v]
    for _ in range(sub):
        cache, nf = {}, []
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = v[a]+v[b]; v.append(m/np.linalg.norm(m)); cache[k] = len(v)-1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    v = np.array(v)
    if rough:
        rng = np.random.default_rng(3)
        k = rng.standard_normal((6, 3))
        v = v*(1+rough*np.tanh(np.sin(v@k.T*2.3).sum(1)/2))[:, None]
        v = np.clip(v, -1, 1)
    tri = v[np.array(f).ravel()]
    # flat normals
    a, b, c = tri[0::3], tri[1::3], tri[2::3]
    n = np.cross(b-a, c-a); n /= np.linalg.norm(n, axis=1, keepdims=True)+1e-9
    nrm = np.repeat(n, 3, 0)
    return np.hstack([tri, nrm]).astype('f4')


# ---------------------------------------------------------------- river ribbons
def river_mesh(rivers, steps=12):
    verts = []
    for r in rivers:
        p, i, o, w = r['p'], r['i'], r['o'], r['w']
        if len(p) < 2 or len(w) != len(p):
            continue
        if len(i) != len(p) or len(o) != len(p):
            i = o = np.zeros_like(p)
        pts, ws = [], []
        for k in range(len(p)-1):
            P0, P1, P2, P3 = p[k], p[k]+o[k], p[k+1]+i[k+1], p[k+1]
            for t in np.linspace(0, 1, steps, endpoint=False):
                u = 1-t
                pts.append(u**3*P0+3*u*u*t*P1+3*u*t*t*P2+t**3*P3)
                ws.append(w[k]*u+w[k+1]*t)
        pts.append(p[-1]); ws.append(w[-1])
        pts, ws = np.array(pts), np.array(ws)
        d = np.gradient(pts[:, [0, 2]], axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)+1e-9
        nrm = np.column_stack([-d[:, 1], d[:, 0]])
        slope = np.abs(np.gradient(pts[:, 1]))/(np.linalg.norm(np.gradient(pts[:, [0, 2]], axis=0), axis=1)+1e-6)
        L = pts.copy(); Rr = pts.copy()
        L[:, [0, 2]] -= nrm*ws[:, None]/2; Rr[:, [0, 2]] += nrm*ws[:, None]/2
        for k in range(len(pts)-1):
            for a, b, c in ((L[k], Rr[k], L[k+1]), (Rr[k], Rr[k+1], L[k+1])):
                for q in (a, b, c):
                    verts.append([*q, slope[k]])
    return np.array(verts, 'f4') if verts else np.zeros((0, 4), 'f4')


# ---------------------------------------------------------------- shaders
TERRAIN_VS = '''
#version 430
in ivec2 ij;
uniform sampler2D heightTex;
uniform mat4 mvp;
out vec3 wpos;
void main(){
  float y = texelFetch(heightTex, ij, 0).r;
  wpos = vec3(ij.x*0.5, y, ij.y*0.5);
  gl_Position = mvp*vec4(wpos, 1.0);
}'''

TERRAIN_FS = '''
#version 430
in vec3 wpos;
out vec4 frag;
uniform usampler2D alphaTex;
uniform usampler2D idTex;
uniform sampler2DArray mats;
uniform sampler2D gritTex;
uniform sampler2D gritDiff;
uniform sampler2D heightTex;
uniform sampler2DShadow shadowTex;
uniform float rep[32];
uniform float sharp[32];
uniform float texPerTile;
uniform int matSide;
uniform vec3 sunDir;
uniform mat4 lightMVP;
uniform float hsz;
uniform int useGrit;
uniform int mode;
vec3 lin(vec3 c){ return pow(c, vec3(2.2)); }
vec4 blendTexel(uint aw, uint iw, vec2 xz, vec2 gx, vec2 gy){
  vec3 c = vec3(0.0); float rk = 0.0;
  for(int k=0;k<6;k++){
    uint m = (iw >> (5*k)) & 31u;
    float a = float((aw >> (5*k)) & 31u)/31.0;
    float r = rep[m];
    vec4 t = textureGrad(mats, vec3(xz/r, float(m)), gx/r, gy/r);
    float tb = clamp(a + (t.a-0.5)*min(a, 1.0-a)*2.0*(0.5+sharp[m]), 0.0, 1.0);
    c = mix(c, t.rgb, tb);
    float isRock = (m==2u||m==14u||m==15u||m==4u||m==10u||m==9u) ? 1.0 : 0.0;
    rk = mix(rk, isRock, tb);
  }
  return vec4(c, rk);
}
float H(vec2 xz){ return texture(heightTex, (xz*2.0+0.5)/hsz).r; }
void main(){
  vec2 xz = wpos.xz;
  vec2 gx = dFdx(xz), gy = dFdy(xz);
  vec2 tc = xz*texPerTile-0.5;
  vec2 b = floor(tc); vec2 f = tc-b;
  vec4 col[4];
  for(int c=0;c<4;c++){
    ivec2 p = clamp(ivec2(b)+ivec2(c&1, c>>1), ivec2(0), ivec2(matSide-1));
    uint aw = texelFetch(alphaTex, p, 0).r;
    uint iw = texelFetch(idTex, p/2, 0).r;
    col[c] = blendTexel(aw, iw, xz, gx, gy);
  }
  vec4 ac = mix(mix(col[0], col[1], f.x), mix(col[2], col[3], f.x), f.y);
  vec3 albedo = ac.rgb;
  float e = 0.5;
  vec3 n = normalize(vec3(H(xz-vec2(e,0))-H(xz+vec2(e,0)), 2.0*e, H(xz-vec2(0,e))-H(xz+vec2(0,e))));
  if(useGrit==1){
    // grit = erosion detail: rock showing through soft ground, grass growing on rock
    float g = texture(gritTex, xz/hsz*2.0).r;
    vec4 rt = textureGrad(mats, vec3(xz/6.0, 2.0), gx/6.0, gy/6.0);
    vec4 gt = textureGrad(gritDiff, xz/4.0, gx/4.0, gy/4.0);
    vec3 gc = mix(rt.rgb*vec3(0.92, 0.95, 1.0), gt.rgb, ac.a);
    float gh = mix(rt.a, gt.a, ac.a);
    float gb = smoothstep(0.26, 0.40, g + (gh-0.5)*0.12);
    albedo = mix(albedo, gc, gb);
  }
  if(mode==1){ frag = vec4(albedo, 1.0); return; }
  vec4 ls = lightMVP*vec4(wpos, 1.0); ls.xyz = ls.xyz/ls.w*0.5+0.5;
  float sh = 0.0;
  for(int dx=-1;dx<=1;dx++) for(int dy=-1;dy<=1;dy++)
    sh += texture(shadowTex, vec3(ls.xy+vec2(dx,dy)/4096.0, ls.z-0.0015));
  sh /= 9.0;
  if(any(lessThan(ls.xy, vec2(0.0))) || any(greaterThan(ls.xy, vec2(1.0)))) sh = 1.0;
  float ndl = max(dot(n, sunDir), 0.0);
  vec3 light = vec3(1.0, 0.96, 0.88)*2.1*ndl*sh + vec3(0.55, 0.62, 0.75)*(0.55+0.45*n.y);
  vec3 c = lin(albedo)*light;
  c = c/(1.0+c*0.35);
  frag = vec4(pow(c, vec3(1.0/2.2)), 1.0);
}'''

# T1 (boden_t1): the game weighs the six layer alphas (share = alpha / sum, height-texture modulated) - measured on
# the OG level 0, which is continuous across id-cell borders only in that model.  V1_BLEND=lerp = the old lerp-over.
if os.environ.get('V1_BLEND', 'weights') != 'lerp':
    TERRAIN_FS = TERRAIN_FS.replace("""    float tb = clamp(a + (t.a-0.5)*min(a, 1.0-a)*2.0*(0.5+sharp[m]), 0.0, 1.0);
    c = mix(c, t.rgb, tb);
    float isRock = (m==2u||m==14u||m==15u||m==4u||m==10u||m==9u) ? 1.0 : 0.0;
    rk = mix(rk, isRock, tb);
  }
  return vec4(c, rk);""", """    float isRock = (m==2u||m==14u||m==15u||m==4u||m==10u||m==9u) ? 1.0 : 0.0;
    float w = a*clamp(1.0 + (t.a-0.5)*2.0*(0.5+sharp[m]), 0.05, 2.0);
    c += w*t.rgb; rk += w*isRock; ws += w;
  }
  return vec4(c, rk)/max(ws, 1e-4);""").replace(
        "vec3 c = vec3(0.0); float rk = 0.0;", "vec3 c = vec3(0.0); float rk = 0.0; float ws = 0.0;", 1)


DEPTH_VS = '''
#version 430
in ivec2 ij;
uniform sampler2D heightTex;
uniform mat4 mvp;
void main(){ gl_Position = mvp*vec4(ij.x*0.5, texelFetch(heightTex, ij, 0).r, ij.y*0.5, 1.0); }'''

DEPTH_FS = '''
#version 430
void main(){}'''

WATER_VS = '''
#version 430
in vec2 xz;
uniform mat4 mvp;
out vec2 wxz;
void main(){ wxz = xz; gl_Position = mvp*vec4(xz.x, 0.0, xz.y, 1.0); }'''

WATER_FS = '''
#version 430
in vec2 wxz;
out vec4 frag;
uniform sampler2D heightTex;
uniform float hsz;
void main(){
  vec2 uv = (wxz*2.0+0.5)/hsz;
  float h = texture(heightTex, uv).r;
  if(any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) h = -14.0;   // open sea beyond the map
  float d = -h;
  if(d <= 0.0) discard;
  vec3 shallow = vec3(0.35, 0.66, 0.66), mid = vec3(0.10, 0.42, 0.55), deep = vec3(0.06, 0.20, 0.36);
  vec3 c = mix(shallow, mid, clamp(d/2.5, 0.0, 1.0));
  c = mix(c, deep, clamp((d-2.5)/9.0, 0.0, 1.0));
  float a = clamp(0.35+d*0.22, 0.35, 0.93);
  float foam = 1.0-smoothstep(0.0, 0.18, d);
  c = mix(c, vec3(0.92), foam*0.55);
  frag = vec4(c, max(a, foam*0.6));
}'''

RIVER_VS = '''
#version 430
in vec3 pos;
in float slope;
uniform mat4 mvp;
out vec3 wpos; out float sl;
void main(){ wpos = pos; sl = slope; gl_Position = mvp*vec4(pos+vec3(0,0.03,0), 1.0); }'''

RIVER_FS = '''
#version 430
in vec3 wpos; in float sl;
out vec4 frag;
uniform sampler2D heightTex;
uniform float hsz;
void main(){
  float h = texture(heightTex, (wpos.xz*2.0+0.5)/hsz).r;
  float d = wpos.y-h;
  vec3 c = mix(vec3(0.50, 0.66, 0.66), vec3(0.24, 0.43, 0.48), clamp(d/1.2, 0.0, 1.0));
  float foam = smoothstep(0.25, 0.9, sl);
  c = mix(c, vec3(0.93, 0.95, 0.96), foam);
  frag = vec4(c, clamp(0.55+d*0.4, 0.55, 0.92));
}'''

PROP_VS = '''
#version 430
in vec3 pos; in vec3 nrm;
in vec4 m0; in vec4 m1; in vec4 m2; in vec4 m3; in vec3 col;
uniform mat4 mvp;
out vec3 n; out vec3 c; out vec3 wpos;
void main(){
  mat4 M = mat4(m0, m1, m2, m3);
  vec4 w = M*vec4(pos, 1.0);
  wpos = w.xyz;
  n = normalize(transpose(inverse(mat3(M)))*nrm);
  c = col;
  gl_Position = mvp*w;
}'''

PROP_FS = '''
#version 430
in vec3 n; in vec3 c; in vec3 wpos;
out vec4 frag;
uniform vec3 sunDir;
uniform mat4 lightMVP;
uniform sampler2DShadow shadowTex;
uniform float alpha;
uniform int texmode;
uniform sampler2DArray mats;
void main(){
  vec4 ls = lightMVP*vec4(wpos, 1.0); ls.xyz = ls.xyz/ls.w*0.5+0.5;
  float sh = texture(shadowTex, vec3(ls.xy, ls.z-0.003));
  if(any(lessThan(ls.xy, vec2(0.0))) || any(greaterThan(ls.xy, vec2(1.0)))) sh = 1.0;
  vec3 nn = normalize(n);
  float ndl = max(dot(nn, sunDir), 0.0);
  vec3 light = vec3(1.0, 0.96, 0.88)*2.0*ndl*sh + vec3(0.55, 0.62, 0.75)*(0.55+0.45*nn.y);
  vec3 base = c;
  if(texmode==1){
    vec3 w = abs(nn); w = w/(w.x+w.y+w.z);
    vec3 p = wpos/7.0;
    base = (texture(mats, vec3(p.zy, 14.0)).rgb*w.x + texture(mats, vec3(p.xz, 14.0)).rgb*w.y + texture(mats, vec3(p.xy, 14.0)).rgb*w.z)*0.95;
  }
  vec3 col = pow(base, vec3(2.2))*light;
  col = col/(1.0+col*0.35);
  frag = vec4(pow(col, vec3(1.0/2.2)), alpha);
}'''

PROP_DEPTH_VS = '''
#version 430
in vec3 pos;
in vec4 m0; in vec4 m1; in vec4 m2; in vec4 m3;
uniform mat4 mvp;
void main(){ gl_Position = mvp*(mat4(m0, m1, m2, m3)*vec4(pos, 1.0)); }'''


# ---------------------------------------------------------------- matrices
def perspective(fov, aspect, near, far):
    f = 1/math.tan(math.radians(fov)/2)
    return np.array([[f/aspect, 0, 0, 0], [0, f, 0, 0], [0, 0, (far+near)/(near-far), 2*far*near/(near-far)], [0, 0, -1, 0]])


def ortho(l, r, b, t, n, f):
    return np.array([[2/(r-l), 0, 0, -(r+l)/(r-l)], [0, 2/(t-b), 0, -(t+b)/(t-b)], [0, 0, -2/(f-n), -(f+n)/(f-n)], [0, 0, 0, 1]])


def look_at(eye, target, up=(0, 1, 0)):
    f = np.array(target, float)-eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3]@eye
    return M


def gl(m):
    return np.ascontiguousarray(m.T, dtype='f4').tobytes()


# ---------------------------------------------------------------- renderer
class Renderer:
    def __init__(self, scene, size=(1600, 1000), ss=2, volcanic=None):
        import moderngl
        if volcanic is None:         # GUI: from the island's own material set (volcanic DLC islands VS / VM / K)
            volcanic = is_volcanic(getattr(scene, 'material_set', ''))
        self.volcanic = bool(volcanic)
        self.mgl = moderngl
        self.s = scene
        self.size = size
        self.ss = ss
        ctx = self.ctx = moderngl.create_standalone_context(require=430)
        h = scene.h
        self.hsz = h.shape[0]
        self.height_tex = ctx.texture(h.shape[::-1], 1, np.ascontiguousarray(h, 'f4').tobytes(), dtype='f4')
        self.height_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.height_tex.repeat_x = self.height_tex.repeat_y = False
        a = np.ascontiguousarray(scene.alpha, '<u4'); i = np.ascontiguousarray(scene.ids, '<u4')
        self.alpha_tex = ctx.texture(a.shape[::-1], 1, a.tobytes(), dtype='u4')
        self.id_tex = ctx.texture(i.shape[::-1], 1, i.tobytes(), dtype='u4')
        for t in (self.alpha_tex, self.id_tex):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)
        rgba, rep, sharp, grit = atlas(self.volcanic)
        self.rep, self.sharp = rep, sharp
        self.mats = ctx.texture_array((TS, TS, 32), 4, rgba.tobytes())
        self.mats.build_mipmaps(); self.mats.anisotropy = 8
        self.mats.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        gd = np.dstack([grit, rgba[1, ..., 3]])
        self.grit_diff = ctx.texture((TS, TS), 4, np.ascontiguousarray(gd).tobytes())
        self.grit_diff.build_mipmaps(); self.grit_diff.anisotropy = 8
        g = np.ascontiguousarray(scene.grit[..., 0])
        self.grit_tex = ctx.texture(g.shape[::-1], 1, g.tobytes())
        self.grit_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        # terrain grid
        n = h.shape[0]
        jj, ii = np.mgrid[:n, :n]
        ij = np.column_stack([ii.ravel(), jj.ravel()]).astype('i4')
        q = (np.arange(n-1)[:, None]*n+np.arange(n-1)[None, :]).ravel()
        idx = np.column_stack([q, q+1, q+n, q+1, q+n+1, q+n]).astype('u4').ravel()
        self.grid_vbo = ctx.buffer(ij.tobytes()); self.grid_ibo = ctx.buffer(idx.tobytes())
        self.terrain = ctx.program(vertex_shader=TERRAIN_VS, fragment_shader=TERRAIN_FS)
        self.depth = ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS)
        self.water = ctx.program(vertex_shader=WATER_VS, fragment_shader=WATER_FS)
        self.river = ctx.program(vertex_shader=RIVER_VS, fragment_shader=RIVER_FS)
        self.prop = ctx.program(vertex_shader=PROP_VS, fragment_shader=PROP_FS)
        self.prop_depth = ctx.program(vertex_shader=PROP_DEPTH_VS, fragment_shader=DEPTH_FS)
        self.t_vao = ctx.vertex_array(self.terrain, [(self.grid_vbo, '2i', 'ij')], self.grid_ibo)
        self.d_vao = ctx.vertex_array(self.depth, [(self.grid_vbo, '2i', 'ij')], self.grid_ibo)
        W = scene.n
        sea = np.array([[-400, -400], [W+400, -400], [-400, W+400], [W+400, -400], [W+400, W+400], [-400, W+400]], 'f4')
        self.w_vao = ctx.vertex_array(self.water, [(ctx.buffer(sea.tobytes()), '2f', 'xz')])
        rv = river_mesh(scene.rivers)
        self.r_vao = ctx.vertex_array(self.river, [(ctx.buffer(rv.tobytes()), '3f 1f', 'pos', 'slope')]) if len(rv) else None
        shapes = {'tree': icosphere(2, .18), 'bush': icosphere(1, .2), 'rock': icosphere(1, .35),
                  'cliff': icosphere(2, .3), 'water': icosphere(1), 'sand': icosphere(1), 'dead': icosphere(0, .3)}
        self.props = []
        for kind, items in prop_instances(scene.props).items():
            if not items:
                continue
            inst = np.array([np.r_[M.T.ravel(), c] for M, c in items], 'f4')
            mesh = ctx.buffer(shapes[kind].tobytes()); ib = ctx.buffer(inst.tobytes())
            vao = ctx.vertex_array(self.prop, [(mesh, '3f 3f', 'pos', 'nrm'),
                                               (ib, '4f 4f 4f 4f 3f/i', 'm0', 'm1', 'm2', 'm3', 'col')])
            dvao = ctx.vertex_array(self.prop_depth, [(mesh, '3f 12x', 'pos'), (ib, '4f 4f 4f 4f 12x/i', 'm0', 'm1', 'm2', 'm3')])
            self.props.append((kind, vao, dvao, len(inst)))
        self.shadow_tex = ctx.depth_texture((4096, 4096))
        self.shadow_tex.compare_func = '<='
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        W2, H2 = size[0]*ss, size[1]*ss
        self.fbo = ctx.framebuffer(color_attachments=[ctx.texture((W2, H2), 4)], depth_attachment=ctx.depth_texture((W2, H2)))

    def render(self, at, dist, yaw=45., pitch=52., fov=32., sun=(-.55, .62, -.55), mode=0, grit=True, props=True,
               mirror=True):
        mgl, ctx, s = self.mgl, self.ctx, self.s
        tx, tz = at
        ty = float(s.h[int(np.clip(tz*2, 0, s.h.shape[0]-1)), int(np.clip(tx*2, 0, s.h.shape[1]-1))])
        ty = max(ty, 0.)
        target = np.array([tx, ty, tz])
        yr, pr = math.radians(yaw), math.radians(pitch)
        eye = target+dist*np.array([-math.sin(yr)*math.cos(pr), math.sin(pr), -math.cos(yr)*math.cos(pr)])
        W2, H2 = self.size[0]*self.ss, self.size[1]*self.ss
        P = perspective(fov, W2/H2, max(1., dist*.05), dist*6)
        if mirror:       # the game is left-handed
            P = np.diag([-1., 1, 1, 1])@P
        mvp = P@look_at(eye, target)
        sd = np.array(sun, float); sd /= np.linalg.norm(sd)
        span = dist*1.6+60
        L = ortho(-span, span, -span, span, 1, 2000)@look_at(target+sd*800, target)
        # shadow pass
        self.shadow_fbo.use(); self.shadow_fbo.clear(depth=1.)
        ctx.enable(mgl.DEPTH_TEST); ctx.disable(mgl.CULL_FACE); ctx.disable(mgl.BLEND)
        self.height_tex.use(0)
        self.depth['heightTex'] = 0; self.depth['mvp'].write(gl(L))
        self.d_vao.render()
        if props:
            self.prop_depth['mvp'].write(gl(L))
            for kind, vao, dvao, cnt in self.props:
                if kind not in ('water', 'sand'):
                    dvao.render(instances=cnt)
        # main pass
        self.fbo.use(); self.fbo.clear(.55, .68, .80, 1., depth=1.)
        self.height_tex.use(0); self.alpha_tex.use(1); self.id_tex.use(2); self.mats.use(3)
        self.grit_tex.use(4); self.grit_diff.use(5); self.shadow_tex.use(6)
        T = self.terrain
        for k, v in (('heightTex', 0), ('alphaTex', 1), ('idTex', 2), ('mats', 3), ('gritTex', 4), ('gritDiff', 5), ('shadowTex', 6)):
            T[k] = v
        T['rep'].write(self.rep.astype('f4').tobytes()); T['sharp'].write(self.sharp.astype('f4').tobytes())
        T['texPerTile'] = s.alpha.shape[0]/s.n; T['matSide'] = s.alpha.shape[0]
        T['sunDir'] = tuple(sd); T['lightMVP'].write(gl(L)); T['mvp'].write(gl(mvp)); T['hsz'] = float(self.hsz)
        T['useGrit'] = int(grit); T['mode'] = mode
        self.t_vao.render()
        if props:
            self.prop['mvp'].write(gl(mvp)); self.prop['sunDir'] = tuple(sd); self.prop['lightMVP'].write(gl(L))
            self.prop['shadowTex'] = 6; self.prop['alpha'] = 1.; self.prop['mats'] = 3
            for kind, vao, dvao, cnt in self.props:
                if kind not in ('water',):
                    self.prop['texmode'] = int(kind in ('rock', 'cliff'))
                    vao.render(instances=cnt)
        ctx.enable(mgl.BLEND); ctx.blend_func = mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA
        ctx.depth_mask = False
        self.water['heightTex'] = 0; self.water['hsz'] = float(self.hsz); self.water['mvp'].write(gl(mvp))
        self.w_vao.render()
        if self.r_vao is not None:
            self.river['heightTex'] = 0; self.river['hsz'] = float(self.hsz); self.river['mvp'].write(gl(mvp))
            self.r_vao.render()
        if props:
            self.prop['alpha'] = .55; self.prop['texmode'] = 0
            for kind, vao, dvao, cnt in self.props:
                if kind == 'water':
                    vao.render(instances=cnt)
        ctx.depth_mask = True; ctx.disable(mgl.BLEND)
        for fn in getattr(self, 'post_passes', ()):     # V1: extra overlay passes (blick_v1.py)
            fn(mvp)
        raw = self.fbo.read(components=3)
        img = Image.frombytes('RGB', (W2, H2), raw).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return img.resize(self.size, Image.Resampling.LANCZOS)

    def topdown(self, px_per_tile=2, grit=True):
        """Unlit albedo map (orthographic, north up as in the map image) for material checks."""
        mgl, ctx, s = self.mgl, self.ctx, self.s
        n = s.n; W = n*px_per_tile
        fbo = ctx.framebuffer(color_attachments=[ctx.texture((W, W), 4)], depth_attachment=ctx.depth_texture((W, W)))
        fbo.use(); fbo.clear(0, 0, 0, 1, depth=1.)
        ctx.enable(mgl.DEPTH_TEST)
        mvp = ortho(0, n, 0, n, -500, 500)@np.array([[1., 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        T = self.terrain
        self.height_tex.use(0); self.alpha_tex.use(1); self.id_tex.use(2); self.mats.use(3); self.grit_tex.use(4); self.grit_diff.use(5)
        for k, v in (('heightTex', 0), ('alphaTex', 1), ('idTex', 2), ('mats', 3), ('gritTex', 4), ('gritDiff', 5)):
            T[k] = v
        T['rep'].write(self.rep.astype('f4').tobytes()); T['sharp'].write(self.sharp.astype('f4').tobytes())
        T['texPerTile'] = s.alpha.shape[0]/s.n; T['matSide'] = s.alpha.shape[0]
        T['mvp'].write(gl(mvp)); T['hsz'] = float(self.hsz); T['useGrit'] = int(grit); T['mode'] = 1
        self.t_vao.render()
        img = Image.frombytes('RGB', (W, W), fbo.read(components=3))
        fbo.release()
        return img          # row 0 = z 0 (flip for the north-up map image)


VIEWS = {
    'overview': dict(dist=720, pitch=58, fov=34),
}


def albedo_lut(volcanic=False):
    """(32, 3) mean albedo per material ID of the island's material set (Latium or volcanic atlas)."""
    rgba = atlas(volcanic)[0]
    return rgba[..., :3].reshape(32, -1, 3).mean(1).astype(np.float32)


def preview(a7m, out_png, size=640, level=1, north_up=True):
    """GUI preview of an exported island without OpenGL: material albedo of the island's OWN material set (volcanic
    islands in the volcanic colours) blended over the six layers, hill-shaded, sea by depth.  size 0 = 2 px per tile;
    north_up=False keeps row 0 = z 0 like build/final-preview.png (the GUI flips it).  Returns dict(png, material_set, volcanic)."""
    from scipy.ndimage import zoom
    s = annoscene.exported(a7m, level)
    volc = is_volcanic(s.material_set)
    lut = albedo_lut(volc)
    a, i = s.alpha.astype(np.uint32), s.ids.astype(np.uint32)
    if i.shape != a.shape:
        f = a.shape[0]//i.shape[0]
        i = i.repeat(f, 0).repeat(f, 1)
    col = np.zeros(a.shape+(3,), np.float32)
    for layer in range(6):
        al = ((a >> (5*layer)) & 31).astype(np.float32)[..., None]/31
        col = col*(1-al)+lut[(i >> (5*layer)) & 31]*al
    col = np.clip(col*1.45, 0, 255)                 # atlas means are dark (unlit textures)
    h = zoom(s.h, a.shape[0]/s.h.shape[0], order=1)[:a.shape[0], :a.shape[0]]
    gz, gx = np.gradient(h, s.n/a.shape[0])
    shade = np.clip(.8+.35*(-gx-gz)/np.sqrt(1+gx**2+gz**2), .3, 1.3)
    col = col*shade[..., None]
    deep = np.clip(-h/12, 0, 1)[..., None]
    col = np.where(h[..., None] < 0, col*.35*(1-deep)+np.array([30, 70, 110], np.float32)*(.65+.35*deep), col)
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8))
    if north_up:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    size = size or 2*s.n
    if img.size[0] != size:
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.save(out_png)
    return dict(png=str(out_png), material_set=s.material_set, volcanic=volc)


def load(spec, level=0):
    kind, _, name = spec.partition(':')
    if kind == 'og':
        return annoscene.og(name, level)
    if kind == 'sv':
        return annoscene.sinus(name, level)
    return annoscene.exported(spec, level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scene'); ap.add_argument('out')
    ap.add_argument('--at', nargs=2, type=float); ap.add_argument('--dist', type=float, default=160)
    ap.add_argument('--yaw', type=float, default=45); ap.add_argument('--pitch', type=float, default=52)
    ap.add_argument('--fov', type=float, default=32); ap.add_argument('--level', default='0')
    ap.add_argument('--noprops', action='store_true'); ap.add_argument('--nogrit', action='store_true')
    ap.add_argument('--view')
    ap.add_argument('--preview', action='store_true', help='numpy top-down preview (no OpenGL), own material set')
    a = ap.parse_args()
    if a.preview:
        print(preview(a.scene, a.out))
        return
    lvl = a.level if a.level == 'embedded' else int(a.level)
    s = load(a.scene, lvl)
    r = Renderer(s)
    kw = dict(dist=a.dist, yaw=a.yaw, pitch=a.pitch, fov=a.fov)
    if a.view:
        kw.update(VIEWS[a.view])
    at = a.at or (s.n/2, s.n/2)
    r.render(at, grit=not a.nogrit, props=not a.noprops, **kw).save(a.out)


if __name__ == '__main__':
    main()
