/**
 * GLSL ES 3.00 for the N-body ensemble.
 * One texel per body. Grid y grows upward, so image row 0 is the top.
 * Param indices: N, mass_mu, mass_sigma, r, vel_mag_mu, vel_mag_sigma, spin.
 * The hash matches js/nbody.js: (seed, body, stream), not the pixel.
 * Float conversion of the hash does not.
 * Loop bounds and the parent array use BODY_CAP, written here as __CAP__.
 */
import { BODY_CAP } from "./nbody.js";

export const fullscreenVert = `#version 300 es
precision highp float;
void main() {
  vec2 verts[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  gl_Position = vec4(verts[gl_VertexID], 0.0, 1.0);
}
`;

const prelude = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform float uFixed0;
uniform float uFixed1;
uniform float uFixed2;
uniform float uFixed3;
uniform float uFixed4;
uniform float uFixed5;
uniform float uFixed6;
uniform int uAxisX;
uniform int uAxisY;
uniform float uMinX;
uniform float uMaxX;
uniform float uMinY;
uniform float uMaxY;
uniform int uCount;
uniform int uSlots;
uniform uint uSeed;
uniform float uSoftening;

const float DENSITY = 40.0;
const float PI = 3.141592653589793;
const float SENTINEL = 1.0e20;

int parent[__CAP__];

int findRoot(int x) {
  for (int hop = 0; hop < __CAP__; hop++) {
    int p = parent[x];
    if (p == x) return x;
    int g = parent[p];
    parent[x] = g;
    x = g;
  }
  return x;
}

float fixedAt(int id) {
  if (id == 0) return uFixed0;
  if (id == 1) return uFixed1;
  if (id == 2) return uFixed2;
  if (id == 3) return uFixed3;
  if (id == 4) return uFixed4;
  if (id == 5) return uFixed5;
  return uFixed6;
}

float paramAt(int id, float fragX, float sysY) {
  float n = float(uCount);
  if (id == uAxisX) return mix(uMinX, uMaxX, fragX / n);
  if (id == uAxisY) return mix(uMinY, uMaxY, sysY / n);
  return fixedAt(id);
}

int quantizeN(float v) {
  int n = int(floor(v + 0.5));
  if (n < 2) n = 2;
  if (n > __CAP__) n = __CAP__;
  return n;
}

uint mix32(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

uint hashU(uint body, uint stream) {
  uint x = uSeed;
  x ^= (body + 1u) * 0xc2b2ae35u;
  x ^= (stream + 1u) * 0x27d4eb2fu;
  return mix32(x);
}

float rand01(uint body, uint stream) {
  return (float(hashU(body, stream)) + 0.5) / 4294967296.0;
}

float gauss(uint body, uint stream) {
  float u1 = rand01(body, stream);
  float u2 = rand01(body, stream + 1u);
  if (u1 < 1.0e-12) u1 = 1.0e-12;
  return sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
}

float sampleNonneg(float mu, float sigma, uint body, uint stream0) {
  if (!(sigma > 0.0)) return max(mu, 0.0);
  for (int t = 0; t < 16; t++) {
    float value = mu + sigma * gauss(body, stream0 + uint(t) * 2u);
    if (value >= 0.0) return value;
  }
  return 0.0;
}

vec3 sphereDir(float u, float v) {
  float z = 2.0 * u - 1.0;
  float phi = 2.0 * PI * v;
  float rxy = sqrt(max(0.0, 1.0 - z * z));
  return vec3(rxy * cos(phi), rxy * sin(phi), z);
}

float bodyRadius(float mass) {
  if (mass <= 0.0) return 0.0;
  return pow((3.0 * mass) / (4.0 * PI * DENSITY), 1.0 / 3.0);
}

struct BodyCoord {
  int ix;
  int b;
  int jGpu;
  int count;
  float sysY;
};

BodyCoord locateBody() {
  BodyCoord c;
  c.ix = int(gl_FragCoord.x - 0.5);
  int iy = int(gl_FragCoord.y - 0.5);
  c.jGpu = iy / uSlots;
  c.b = iy - c.jGpu * uSlots;
  c.sysY = float(c.jGpu) + 0.5;
  c.count = quantizeN(paramAt(0, gl_FragCoord.x, c.sysY));
  return c;
}
`;

const resetSrc = `${prelude}
layout(location = 0) out vec4 outPos;
layout(location = 1) out vec4 outVel;

void main() {
  BodyCoord c = locateBody();
  if (c.b >= c.count) {
    outPos = vec4(0.0);
    outVel = vec4(0.0);
    return;
  }
  uint b = uint(c.b);
  float radius = max(0.0, paramAt(3, gl_FragCoord.x, c.sysY));
  float spin = paramAt(6, gl_FragCoord.x, c.sysY);
  vec3 dir = sphereDir(rand01(b, 0u), rand01(b, 1u));
  float rad = radius * pow(rand01(b, 2u), 1.0 / 3.0);
  vec3 p = dir * rad;
  float mass = sampleNonneg(paramAt(1, gl_FragCoord.x, c.sysY), max(0.0, paramAt(2, gl_FragCoord.x, c.sysY)), b, 10u);
  float speed = sampleNonneg(paramAt(4, gl_FragCoord.x, c.sysY), max(0.0, paramAt(5, gl_FragCoord.x, c.sysY)), b, 50u);
  vec3 vd = sphereDir(rand01(b, 90u), rand01(b, 91u));
  vec3 v = vd * speed + vec3(-p.y, p.x, 0.0) * spin;
  outPos = vec4(p, mass);
  outVel = vec4(v, 0.0);
}
`;

const driftSrc = `${prelude}
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform sampler2D uAcc;
uniform sampler2D uStep;
uniform float uDt;
uniform int uAdaptive;
layout(location = 0) out vec4 outPos;
layout(location = 1) out vec4 outVel;

void main() {
  ivec2 t = ivec2(gl_FragCoord.xy);
  float h = uDt;
  if (uAdaptive == 1) {
    int y = int(gl_FragCoord.y - 0.5);
    int jGpu = y / uSlots;
    h = texelFetch(uStep, ivec2(t.x, jGpu), 0).g;
  }
  vec4 p = texelFetch(uPos, t, 0);
  vec3 vmid = texelFetch(uVel, t, 0).xyz + texelFetch(uAcc, t, 0).xyz * (h * 0.5);
  outPos = vec4(p.xyz + vmid * h, p.w);
  outVel = vec4(vmid, 0.0);
}
`;

const kickSrc = `${prelude}
uniform sampler2D uVel;
uniform sampler2D uAcc;
uniform sampler2D uStep;
uniform float uDt;
uniform int uAdaptive;
layout(location = 0) out vec4 outVel;

void main() {
  ivec2 t = ivec2(gl_FragCoord.xy);
  float h = uDt;
  if (uAdaptive == 1) {
    int y = int(gl_FragCoord.y - 0.5);
    int jGpu = y / uSlots;
    h = texelFetch(uStep, ivec2(t.x, jGpu), 0).g;
  }
  vec3 vmid = texelFetch(uVel, t, 0).xyz;
  vec3 a = texelFetch(uAcc, t, 0).xyz;
  outVel = vec4(vmid + a * (h * 0.5), 0.0);
}
`;

const stepSrc = `${prelude}
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform sampler2D uStep;
uniform float uDt;
uniform int uContinue;
uniform int uForceFinish;
uniform int uBudgetLeft;
layout(location = 0) out vec4 outStep;

float pairLimit(vec3 dr, vec3 dv, float mi, float mj, float eps2) {
  float d2 = dot(dr, dr) + eps2;
  float d = sqrt(d2);
  if (!(mi > 0.0) || !(mj > 0.0) || !(d > 0.0)) return SENTINEL;
  float mass = mi + mj;
  float tDyn = sqrt((d2 * d) / mass);
  float tCross = SENTINEL;
  float closing = -dot(dr, dv);
  if (closing > 0.0) tCross = (d * d) / closing;
  return min(tDyn, tCross);
}

void main() {
  int ix = int(gl_FragCoord.x - 0.5);
  int jGpu = int(gl_FragCoord.y - 0.5);
  float sysY = gl_FragCoord.y;
  int count = quantizeN(paramAt(0, gl_FragCoord.x, sysY));
  int base = jGpu * uSlots;
  float eps2 = uSoftening * uSoftening;
  float lim = SENTINEL;
  for (int i = 0; i < __CAP__; i++) {
    if (i >= count) break;
    vec4 pi = texelFetch(uPos, ivec2(ix, base + i), 0);
    if (pi.w <= 0.0) continue;
    vec3 vi = texelFetch(uVel, ivec2(ix, base + i), 0).xyz;
    for (int j = i + 1; j < __CAP__; j++) {
      if (j >= count) break;
      vec4 pj = texelFetch(uPos, ivec2(ix, base + j), 0);
      if (pj.w <= 0.0) continue;
      vec3 vj = texelFetch(uVel, ivec2(ix, base + j), 0).xyz;
      lim = min(lim, pairLimit(pj.xyz - pi.xyz, vj - vi, pi.w, pj.w, eps2));
    }
  }
  float left = uContinue == 1 ? texelFetch(uStep, ivec2(ix, jGpu), 0).r : uDt;
  float h = min(left, 0.2 * lim);
  if (uForceFinish == 1) h = max(h, left / float(uBudgetLeft));
  if (!(h > 0.0) || h > left) h = left;
  float next = left - h;
  if (next < 1.0e-20) next = 0.0;
  outStep = vec4(next, h, 0.0, 1.0);
}
`;

const accelSrc = `${prelude}
uniform sampler2D uPos;
layout(location = 0) out vec4 outAcc;

void main() {
  BodyCoord c = locateBody();
  ivec2 selfAt = ivec2(c.ix, c.jGpu * uSlots + c.b);
  vec4 self = texelFetch(uPos, selfAt, 0);
  if (c.b >= c.count || self.w <= 0.0) {
    outAcc = vec4(0.0);
    return;
  }
  float eps2 = uSoftening * uSoftening;
  vec3 acc = vec3(0.0);
  int base = c.jGpu * uSlots;
  for (int k = 0; k < __CAP__; k++) {
    if (k >= c.count) break;
    if (k == c.b) continue;
    vec4 o = texelFetch(uPos, ivec2(c.ix, base + k), 0);
    if (o.w <= 0.0) continue;
    vec3 d = o.xyz - self.xyz;
    float r2 = dot(d, d) + eps2;
    float inv = 1.0 / sqrt(r2);
    float inv3 = inv * inv * inv;
    acc += o.w * d * inv3;
  }
  outAcc = vec4(acc, 0.0);
}
`;

const mergeSrc = `${prelude}
uniform sampler2D uPos;
uniform sampler2D uVel;
layout(location = 0) out vec4 outPos;
layout(location = 1) out vec4 outVel;

void main() {
  BodyCoord c = locateBody();
  int base = c.jGpu * uSlots;
  ivec2 selfAt = ivec2(c.ix, base + c.b);
  vec4 selfP = texelFetch(uPos, selfAt, 0);
  vec4 selfV = texelFetch(uVel, selfAt, 0);
  if (c.b >= c.count) {
    outPos = vec4(0.0);
    outVel = vec4(0.0);
    return;
  }
  for (int i = 0; i < __CAP__; i++) parent[i] = i;
  for (int i = 0; i < __CAP__; i++) {
    if (i >= c.count) break;
    vec4 pi = texelFetch(uPos, ivec2(c.ix, base + i), 0);
    if (pi.w <= 0.0) continue;
    float ri = bodyRadius(pi.w);
    for (int j = i + 1; j < __CAP__; j++) {
      if (j >= c.count) break;
      vec4 pj = texelFetch(uPos, ivec2(c.ix, base + j), 0);
      if (pj.w <= 0.0) continue;
      vec3 d = pj.xyz - pi.xyz;
      float reach = ri + bodyRadius(pj.w);
      if (dot(d, d) > reach * reach) continue;
      int a = findRoot(i);
      int b = findRoot(j);
      if (a == b) continue;
      if (a < b) parent[b] = a;
      else parent[a] = b;
    }
  }
  int root = findRoot(c.b);
  if (selfP.w <= 0.0) {
    outPos = selfP;
    outVel = vec4(0.0);
    return;
  }
  float mass = 0.0;
  vec3 cm = vec3(0.0);
  vec3 mom = vec3(0.0);
  int members = 0;
  for (int k = 0; k < __CAP__; k++) {
    if (k >= c.count) break;
    if (findRoot(k) != root) continue;
    vec4 pk = texelFetch(uPos, ivec2(c.ix, base + k), 0);
    if (pk.w <= 0.0) continue;
    vec3 vk = texelFetch(uVel, ivec2(c.ix, base + k), 0).xyz;
    mass += pk.w;
    cm += pk.w * pk.xyz;
    mom += pk.w * vk;
    members += 1;
  }
  if (members < 2) {
    outPos = selfP;
    outVel = selfV;
    return;
  }
  if (c.b != root) {
    outPos = vec4(selfP.xyz, 0.0);
    outVel = vec4(0.0);
    return;
  }
  outPos = vec4(cm / mass, mass);
  outVel = vec4(mom / mass, 0.0);
}
`;

const metricSrc = `${prelude}
uniform sampler2D uPos;
uniform int uKind;
layout(location = 0) out vec4 outValue;

void main() {
  int ix = int(gl_FragCoord.x - 0.5);
  int jGpu = int(gl_FragCoord.y - 0.5);
  float sysY = gl_FragCoord.y;
  int count = quantizeN(paramAt(0, gl_FragCoord.x, sysY));
  int base = jGpu * uSlots;
  float total = 0.0;
  vec3 cm = vec3(0.0);
  for (int k = 0; k < __CAP__; k++) {
    if (k >= count) break;
    vec4 p = texelFetch(uPos, ivec2(ix, base + k), 0);
    if (p.w <= 0.0) continue;
    total += p.w;
    cm += p.w * p.xyz;
  }
  if (total <= 0.0) {
    outValue = vec4(SENTINEL, 0.0, 0.0, 1.0);
    return;
  }
  cm /= total;
  if (uKind == 1) {
    int binKey[__CAP__];
    int binCount[__CAP__];
    int nBins = 0;
    int n = 0;
    for (int k = 0; k < __CAP__; k++) {
      if (k >= count) break;
      float m = texelFetch(uPos, ivec2(ix, base + k), 0).w;
      if (m <= 0.0) continue;
      int bin = int(floor(m));
      n += 1;
      int slot = -1;
      for (int b = 0; b < __CAP__; b++) {
        if (b >= nBins) break;
        if (binKey[b] == bin) {
          slot = b;
          break;
        }
      }
      if (slot < 0) {
        binKey[nBins] = bin;
        binCount[nBins] = 1;
        nBins += 1;
      } else {
        binCount[slot] += 1;
      }
    }
    if (n == 0) {
      outValue = vec4(SENTINEL, 0.0, 0.0, 1.0);
      return;
    }
    float h = 0.0;
    float fn = float(n);
    for (int b = 0; b < __CAP__; b++) {
      if (b >= nBins) break;
      float prob = float(binCount[b]) / fn;
      h -= prob * log(prob);
    }
    outValue = vec4(h, 0.0, 0.0, 1.0);
    return;
  }
  float acc = 0.0;
  for (int k = 0; k < __CAP__; k++) {
    if (k >= count) break;
    vec4 p = texelFetch(uPos, ivec2(ix, base + k), 0);
    if (p.w <= 0.0) continue;
    vec3 d = p.xyz - cm;
    acc += p.w * dot(d, d);
  }
  outValue = vec4(sqrt(acc / total), 0.0, 0.0, 1.0);
}
`;

export const reduceFrag = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uSrc;
uniform ivec2 uSrcSize;
uniform int uFromMetric;
out vec4 frag;

void main() {
  ivec2 base = ivec2(gl_FragCoord.xy) * 4;
  float lo = 1.0e30;
  float hi = -1.0e30;
  bool any = false;
  for (int dy = 0; dy < 4; dy++) {
    for (int dx = 0; dx < 4; dx++) {
      ivec2 p = base + ivec2(dx, dy);
      if (p.x >= uSrcSize.x || p.y >= uSrcSize.y) continue;
      vec4 s = texelFetch(uSrc, p, 0);
      if (uFromMetric == 1) {
        float v = s.r;
        if (v != v || abs(v) > 1.0e19) continue;
        any = true;
        lo = min(lo, v);
        hi = max(hi, v);
      } else if (s.r <= s.g) {
        any = true;
        lo = min(lo, s.r);
        hi = max(hi, s.g);
      }
    }
  }
  frag = any ? vec4(lo, hi, 0.0, 1.0) : vec4(1.0e30, -1.0e30, 0.0, 1.0);
}
`;

export const colorFrag = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uMetric;
uniform sampler2D uLut;
uniform int uLog;
uniform float uLo;
uniform float uHi;
out vec4 frag;

void main() {
  float value = texelFetch(uMetric, ivec2(gl_FragCoord.xy), 0).r;
  if (value != value || abs(value) > 1.0e19) {
    frag = vec4(12.0 / 255.0, 13.0 / 255.0, 16.0 / 255.0, 1.0);
    return;
  }
  float unit;
  if (uLog == 1) {
    float a = log(1.0 + max(0.0, value - uLo));
    float b = log(1.0 + max(0.0, uHi - uLo));
    unit = b > 0.0 ? a / b : 0.0;
  } else {
    float span = uHi - uLo;
    unit = span != 0.0 ? (value - uLo) / span : 0.0;
  }
  unit = clamp(unit, 0.0, 1.0);
  int idx = int(floor(unit * 255.0));
  frag = vec4(texelFetch(uLut, ivec2(idx, 0), 0).rgb, 1.0);
}
`;

export const packMetricFrag = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uMetric;
uniform ivec2 uTexel;
out vec4 frag;

void main() {
  frag = vec4(texelFetch(uMetric, uTexel, 0).r, 0.0, 0.0, 1.0);
}
`;

function applyCap(source, cap) {
  return source.replaceAll("__CAP__", String(cap | 0));
}

/** Shader sources with every body-loop bound set to one integer cap. */
export function buildNBodyShaders(cap) {
  const n = cap | 0;
  return {
    fullscreenVert,
    resetFrag: applyCap(resetSrc, n),
    driftFrag: applyCap(driftSrc, n),
    kickFrag: applyCap(kickSrc, n),
    stepFrag: applyCap(stepSrc, n),
    accelFrag: applyCap(accelSrc, n),
    mergeFrag: applyCap(mergeSrc, n),
    metricFrag: applyCap(metricSrc, n),
    reduceFrag,
    colorFrag,
    packMetricFrag,
  };
}

const shipped = buildNBodyShaders(BODY_CAP);
export const resetFrag = shipped.resetFrag;
export const driftFrag = shipped.driftFrag;
export const kickFrag = shipped.kickFrag;
export const stepFrag = shipped.stepFrag;
export const accelFrag = shipped.accelFrag;
export const mergeFrag = shipped.mergeFrag;
export const metricFrag = shipped.metricFrag;
