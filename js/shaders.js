/**
 * GLSL ES 3.00 sources for the GPU ensemble.
 * Kind codes match gpu-ensemble.js: cm 0, rms 1, max 2, spread 3,
 * basin 4, theta1 5, theta2 6, theta3 7, basinCm 8,
 * theta1cm 9, theta2cm 10, theta3cm 11.
 * A polar angle at the origin, or at the center of mass, is the sentinel 1e20
 * (not a NaN): some GPUs
 * flush NaNs, and 1e20 is outside both ±π and any distance this sim reaches.
 */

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

uniform float uN;
uniform float uFixed0;
uniform float uFixed1;
uniform float uFixed2;
uniform float uFixed3;
uniform float uFixed4;
uniform float uFixed5;
uniform float uFixed6;
uniform float uFixed7;
uniform float uFixed8;
uniform float uFixed9;
uniform float uFixed10;
uniform float uFixed11;
uniform float uFixed12;
uniform float uFixed13;
uniform int uAxisX;
uniform int uAxisY;
uniform float uMinX;
uniform float uMaxX;
uniform float uMinY;
uniform float uMaxY;

// Indices match PARAM_INDEX. 6 is G, 7 is softening, 8–13 are x1, y1, x2, y2, x3, y3.
float fixedAt(int id) {
  if (id == 0) return uFixed0;
  if (id == 1) return uFixed1;
  if (id == 2) return uFixed2;
  if (id == 3) return uFixed3;
  if (id == 4) return uFixed4;
  if (id == 5) return uFixed5;
  if (id == 6) return uFixed6;
  if (id == 7) return uFixed7;
  if (id == 8) return uFixed8;
  if (id == 9) return uFixed9;
  if (id == 10) return uFixed10;
  if (id == 11) return uFixed11;
  if (id == 12) return uFixed12;
  if (id == 13) return uFixed13;
  return 0.0;
}

// Pixel center. gl_FragCoord.y grows upward, so the top of the image is the high value.
float param(int id) {
  if (id == uAxisX) return mix(uMinX, uMaxX, gl_FragCoord.x / uN);
  if (id == uAxisY) return mix(uMinY, uMaxY, gl_FragCoord.y / uN);
  return fixedAt(id);
}
`;

export const resetFrag = `${prelude}
layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;

void main() {
  float v1 = param(0);
  float v2 = param(1);
  float v3 = param(2);
  float a1 = param(3);
  float a2 = param(4);
  float a3 = param(5);
  out0 = vec4(param(8), param(9), v1 * cos(a1), v1 * sin(a1));
  out1 = vec4(param(10), param(11), v2 * cos(a2), v2 * sin(a2));
  out2 = vec4(param(12), param(13), v3 * cos(a3), v3 * sin(a3));
}
`;

export const stepFrag = `${prelude}
uniform sampler2D uB0;
uniform sampler2D uB1;
uniform sampler2D uB2;
uniform sampler2D uLeft;
uniform float uDt;
uniform int uSubsteps;
uniform float uMass;
uniform int uAdaptive;
uniform int uContinue;
uniform int uForceFinish;

layout(location = 0) out vec4 out0;
layout(location = 1) out vec4 out1;
layout(location = 2) out vec4 out2;
layout(location = 3) out vec4 outLeft;

void pair(inout vec2 a0, inout vec2 a1, vec2 d, float gm, float eps2) {
  float inv = 1.0 / sqrt(dot(d, d) + eps2);
  float k = gm * inv * inv * inv;
  a0 += k * d;
  a1 -= k * d;
}

void accel(vec2 p0, vec2 p1, vec2 p2, float gm, float eps2, out vec2 a0, out vec2 a1, out vec2 a2) {
  a0 = vec2(0.0);
  a1 = vec2(0.0);
  a2 = vec2(0.0);
  pair(a0, a1, p1 - p0, gm, eps2);
  pair(a0, a2, p2 - p0, gm, eps2);
  pair(a1, a2, p2 - p1, gm, eps2);
}

// Longest stable fraction of the local timescale. Matches ADAPTIVE_ETA in ensemble.js.
const float ADAPTIVE_ETA = 0.2;
const float STEP_SENTINEL = 1.0e20;

float pairLimit(vec2 dr, vec2 dv, float gm, float eps2) {
  float d2 = dot(dr, dr) + eps2;
  float d = sqrt(d2);
  float agm = abs(gm);
  if (!(agm > 0.0) || !(d > 0.0)) return STEP_SENTINEL;
  float tDyn = sqrt((d2 * d) / (2.0 * agm));
  float tCross = STEP_SENTINEL;
  float closing = -dot(dr, dv);
  if (closing > 0.0) tCross = (d * d) / closing;
  return min(tDyn, tCross);
}

float stepLimit(vec2 p0, vec2 p1, vec2 p2, vec2 v0, vec2 v1, vec2 v2, float gm, float eps2) {
  return ADAPTIVE_ETA * min(
    pairLimit(p1 - p0, v1 - v0, gm, eps2),
    min(
      pairLimit(p2 - p0, v2 - v0, gm, eps2),
      pairLimit(p2 - p1, v2 - v1, gm, eps2)
    )
  );
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 b0 = texelFetch(uB0, p, 0);
  vec4 b1 = texelFetch(uB1, p, 0);
  vec4 b2 = texelFetch(uB2, p, 0);
  vec2 p0 = b0.xy;
  vec2 p1 = b1.xy;
  vec2 p2 = b2.xy;
  vec2 v0 = b0.zw;
  vec2 v1 = b1.zw;
  vec2 v2 = b2.zw;
  float gm = param(6) * uMass;
  float soft = param(7);
  float eps2 = soft * soft;
  vec2 a0, a1, a2;
  if (uAdaptive == 0) {
    float halfDt = 0.5 * uDt;
    for (int s = 0; s < 64; s++) {
      if (s >= uSubsteps) break;
      accel(p0, p1, p2, gm, eps2, a0, a1, a2);
      v0 += a0 * halfDt;
      v1 += a1 * halfDt;
      v2 += a2 * halfDt;
      p0 += v0 * uDt;
      p1 += v1 * uDt;
      p2 += v2 * uDt;
      accel(p0, p1, p2, gm, eps2, a0, a1, a2);
      v0 += a0 * halfDt;
      v1 += a1 * halfDt;
      v2 += a2 * halfDt;
    }
    outLeft = vec4(0.0, 0.0, 0.0, 1.0);
  } else {
    // One pass of ADAPTIVE_PASS (64) microsteps. The host runs up to
    // ADAPTIVE_MICRO_MAX / 64 passes and sets uForceFinish only on the last,
    // so an earlier pass does not coarsen a step a later pass could afford.
    float left = uContinue == 1 ? texelFetch(uLeft, p, 0).r : uDt;
    for (int s = 0; s < 64; s++) {
      if (!(left > 1.0e-20)) break;
      float h = min(left, stepLimit(p0, p1, p2, v0, v1, v2, gm, eps2));
      if (uForceFinish == 1) h = max(h, left / float(64 - s));
      if (!(h > 0.0) || h > left) h = left;
      float halfH = 0.5 * h;
      accel(p0, p1, p2, gm, eps2, a0, a1, a2);
      v0 += a0 * halfH;
      v1 += a1 * halfH;
      v2 += a2 * halfH;
      p0 += v0 * h;
      p1 += v1 * h;
      p2 += v2 * h;
      accel(p0, p1, p2, gm, eps2, a0, a1, a2);
      v0 += a0 * halfH;
      v1 += a1 * halfH;
      v2 += a2 * halfH;
      left -= h;
      if (left < 1.0e-20) left = 0.0;
    }
    outLeft = vec4(left, 0.0, 0.0, 1.0);
  }
  out0 = vec4(p0, v0);
  out1 = vec4(p1, v1);
  out2 = vec4(p2, v2);
}
`;

export const metricFrag = `${prelude}
uniform sampler2D uB0;
uniform sampler2D uB1;
uniform sampler2D uB2;
uniform int uKind;
uniform float uTime;
layout(location = 0) out vec4 outValue;

float polar(vec2 p) {
  if (p.x == 0.0 && p.y == 0.0) return 1.0e20;
  return atan(p.y, p.x);
}

void main() {
  ivec2 t = ivec2(gl_FragCoord.xy);
  vec2 p0 = texelFetch(uB0, t, 0).xy;
  vec2 p1 = texelFetch(uB1, t, 0).xy;
  vec2 p2 = texelFetch(uB2, t, 0).xy;
  float value = 0.0;
  if (uKind == 0) {
    float v1 = param(0);
    float v2 = param(1);
    float v3 = param(2);
    float a1 = param(3);
    float a2 = param(4);
    float a3 = param(5);
    vec2 momentum = vec2(
      v1 * cos(a1) + v2 * cos(a2) + v3 * cos(a3),
      v1 * sin(a1) + v2 * sin(a2) + v3 * sin(a3)
    );
    value = length(momentum) / 3.0 * uTime;
  } else if (uKind == 5) {
    value = polar(p0);
  } else if (uKind == 6) {
    value = polar(p1);
  } else if (uKind == 7) {
    value = polar(p2);
  } else if (uKind == 9 || uKind == 10 || uKind == 11) {
    vec2 c = (p0 + p1 + p2) / 3.0;
    vec2 p = uKind == 10 ? p1 : uKind == 11 ? p2 : p0;
    value = polar(p - c);
  } else if (uKind == 1) {
    value = sqrt((dot(p0, p0) + dot(p1, p1) + dot(p2, p2)) / 3.0);
  } else if (uKind == 3) {
    vec2 c = (p0 + p1 + p2) / 3.0;
    vec2 d0 = p0 - c;
    vec2 d1 = p1 - c;
    vec2 d2 = p2 - c;
    value = sqrt((dot(d0, d0) + dot(d1, d1) + dot(d2, d2)) / 3.0);
  } else if (uKind == 8) {
    vec2 c = (p0 + p1 + p2) / 3.0;
    float r0 = length(p0 - c);
    float r1 = length(p1 - c);
    float r2 = length(p2 - c);
    value = r0;
    if (r1 >= r0 && r1 >= r2) value = r1;
    else if (r2 >= r0 && r2 >= r1) value = r2;
  } else {
    float r0 = length(p0);
    float r1 = length(p1);
    float r2 = length(p2);
    value = r0;
    if (r1 >= r0 && r1 >= r2) value = r1;
    else if (r2 >= r0 && r2 >= r1) value = r2;
  }
  outValue = vec4(value, 0.0, 0.0, 1.0);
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

uniform sampler2D uB0;
uniform sampler2D uB1;
uniform sampler2D uB2;
uniform sampler2D uMetric;
uniform sampler2D uLut;
uniform int uKind;
uniform int uLog;
uniform float uLo;
uniform float uHi;
out vec4 frag;

int farthest(vec2 p0, vec2 p1, vec2 p2) {
  float r0 = length(p0);
  float r1 = length(p1);
  float r2 = length(p2);
  if (r1 >= r0 && r1 >= r2) return 1;
  if (r2 >= r0 && r2 >= r1) return 2;
  return 0;
}

void main() {
  ivec2 t = ivec2(gl_FragCoord.xy);
  float value = texelFetch(uMetric, t, 0).r;
  vec2 p0 = texelFetch(uB0, t, 0).xy;
  vec2 p1 = texelFetch(uB1, t, 0).xy;
  vec2 p2 = texelFetch(uB2, t, 0).xy;
  bool missing = value != value || abs(value) > 1.0e19;
  if (uKind == 5 && p0.x == 0.0 && p0.y == 0.0) missing = true;
  if (uKind == 6 && p1.x == 0.0 && p1.y == 0.0) missing = true;
  if (uKind == 7 && p2.x == 0.0 && p2.y == 0.0) missing = true;
  vec2 cmPos = (p0 + p1 + p2) / 3.0;
  if (uKind == 9 && p0.x == cmPos.x && p0.y == cmPos.y) missing = true;
  if (uKind == 10 && p1.x == cmPos.x && p1.y == cmPos.y) missing = true;
  if (uKind == 11 && p2.x == cmPos.x && p2.y == cmPos.y) missing = true;
  if (missing) {
    frag = vec4(12.0 / 255.0, 13.0 / 255.0, 16.0 / 255.0, 1.0);
    return;
  }
  float span = uHi - uLo;
  float unit = span != 0.0 ? (value - uLo) / span : 0.0;
  if (uLog == 1) {
    float a = log(1.0 + max(0.0, value - uLo));
    float b = log(1.0 + max(0.0, uHi - uLo));
    unit = b > 0.0 ? a / b : 0.0;
  }
  unit = clamp(unit, 0.0, 1.0);
  if (uKind == 4 || uKind == 8) {
    vec2 cm = (p0 + p1 + p2) / 3.0;
    int which = uKind == 8 ? farthest(p0 - cm, p1 - cm, p2 - cm) : farthest(p0, p1, p2);
    // BASIN_ANCHORS in colormaps.js: left 0.12, middle 0.50, right 0.88.
    float anchor = which == 1 ? 0.5 : which == 2 ? 0.88 : 0.12;
    int idx = int(floor(anchor * 255.0));
    vec3 col = texelFetch(uLut, ivec2(idx, 0), 0).rgb * 255.0;
    float s = 0.18 + 0.82 * unit;
    frag = vec4(floor(col * s) / 255.0, 1.0);
    return;
  }
  int idx = int(floor(unit * 255.0));
  frag = vec4(texelFetch(uLut, ivec2(idx, 0), 0).rgb, 1.0);
}
`;

export const packStateFrag = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform sampler2D uB0;
uniform sampler2D uB1;
uniform sampler2D uB2;
uniform ivec2 uTexel;
out vec4 frag;

void main() {
  int which = int(gl_FragCoord.x);
  vec4 b = which == 0 ? texelFetch(uB0, uTexel, 0)
    : which == 1 ? texelFetch(uB1, uTexel, 0)
    : texelFetch(uB2, uTexel, 0);
  frag = b;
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
