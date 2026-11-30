/**
 * GLSL ES 3.00 sources for the planar ensemble.
 * One builder serves the 2-body and 3-body pages. Kind codes match
 * gpu-ensemble.js: cm 0, rms 1, max 2, spread 3, basin 4, theta1 5,
 * theta2 6, theta3 7, basinCm 8, theta1cm 9, theta2cm 10, theta3cm 11.
 * Period is kind 12 and is emitted only for two bodies. It duplicates
 * pairPeriod in ensemble.js, including that file's quadrature constants.
 * A polar angle at the origin, or at the center of mass, and a pair with
 * no period, are the sentinel 1e20 (not a NaN): some GPUs flush NaNs, and
 * 1e20 is outside both ±π and any distance this sim reaches.
 *
 * Parameter layout for `count` bodies: speeds, headings, G, softening,
 * then each body's x, y. For three bodies that is the existing indices,
 * with G at 6 and softening at 7.
 */
import {
  PERIOD_BISECT,
  PERIOD_CIRCULAR,
  PERIOD_HI_CAP,
  PERIOD_QUAD,
} from "./ensemble.js";

export const fullscreenVert = `#version 300 es
precision highp float;
void main() {
  vec2 verts[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  gl_Position = vec4(verts[gl_VertexID], 0.0, 1.0);
}
`;

function nestMin(parts) {
  if (parts.length === 1) return parts[0];
  const mid = Math.ceil(parts.length / 2);
  return `min(${nestMin(parts.slice(0, mid))}, ${nestMin(parts.slice(mid))})`;
}

/**
 * Fragment shaders for a planar equal-mass ensemble of `count` bodies.
 * `count` is 2 or 3. Basin anchors are the left and right samples for
 * two bodies, and left, middle, right for three.
 */
export function planarShaders(count) {
  const nParam = 4 * count + 2;
  const gIndex = 2 * count;
  const eIndex = gIndex + 1;
  const anchors = count === 2 ? [0.12, 0.88] : [0.12, 0.5, 0.88];
  const uniforms = [];
  const fixedIfs = [];
  for (let k = 0; k < nParam; k++) {
    uniforms.push(`uniform float uFixed${k};`);
    fixedIfs.push(`  if (id == ${k}) return uFixed${k};`);
  }
  const samplers = [];
  const outs = [];
  for (let b = 0; b < count; b++) {
    samplers.push(`uniform sampler2D uB${b};`);
    outs.push(`layout(location = ${b}) out vec4 out${b};`);
  }

  const prelude = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

uniform float uN;
${uniforms.join("\n")}
uniform int uAxisX;
uniform int uAxisY;
uniform float uMinX;
uniform float uMaxX;
uniform float uMinY;
uniform float uMaxY;

// Speeds, headings, then G at ${gIndex} and softening at ${eIndex}, then x,y pairs.
float fixedAt(int id) {
${fixedIfs.join("\n")}
  return 0.0;
}

// Pixel center. gl_FragCoord.y grows upward, so the top of the image is the high value.
float param(int id) {
  if (id == uAxisX) return mix(uMinX, uMaxX, gl_FragCoord.x / uN);
  if (id == uAxisY) return mix(uMinY, uMaxY, gl_FragCoord.y / uN);
  return fixedAt(id);
}
`;

  const resetLines = [];
  for (let b = 0; b < count; b++) {
    const x = eIndex + 1 + 2 * b;
    resetLines.push(
      `  float v${b} = param(${b});`,
      `  float a${b} = param(${count + b});`,
      `  out${b} = vec4(param(${x}), param(${x + 1}), v${b} * cos(a${b}), v${b} * sin(a${b}));`,
    );
  }
  const resetFrag = `${prelude}
${outs.join("\n")}

void main() {
${resetLines.join("\n")}
}
`;

  const accelArgs = [];
  const accelOut = [];
  const accelZero = [];
  const accelPairs = [];
  const limitParts = [];
  const declareA = [];
  const fetch = [];
  const writeOut = [];
  for (let b = 0; b < count; b++) {
    accelArgs.push(`vec2 p${b}`);
    accelOut.push(`out vec2 a${b}`);
    accelZero.push(`  a${b} = vec2(0.0);`);
    declareA.push(`a${b}`);
    fetch.push(
      `  vec4 raw${b} = texelFetch(uB${b}, p, 0);`,
      `  vec2 p${b} = raw${b}.xy;`,
      `  vec2 v${b} = raw${b}.zw;`,
    );
    writeOut.push(`  out${b} = vec4(p${b}, v${b});`);
  }
  for (let i = 0; i < count; i++) {
    for (let j = i + 1; j < count; j++) {
      accelPairs.push(`  pair(a${i}, a${j}, p${j} - p${i}, gm, eps2);`);
      limitParts.push(`pairLimit(p${j} - p${i}, v${j} - v${i}, gm, eps2)`);
    }
  }
  const halfKick = (scale) => {
    const lines = [];
    for (let b = 0; b < count; b++) lines.push(`      v${b} += a${b} * ${scale};`);
    return lines.join("\n");
  };
  const drift = (scale) => {
    const lines = [];
    for (let b = 0; b < count; b++) lines.push(`      p${b} += v${b} * ${scale};`);
    return lines.join("\n");
  };
  const accelCall = `accel(${Array.from({ length: count }, (_, b) => `p${b}`).join(", ")}, gm, eps2, ${declareA.join(", ")});`;

  const stepFrag = `${prelude}
${samplers.join("\n")}
uniform sampler2D uLeft;
uniform float uDt;
uniform int uSubsteps;
uniform float uMass;
uniform int uAdaptive;
uniform int uContinue;
uniform int uForceFinish;

${outs.join("\n")}
layout(location = ${count}) out vec4 outLeft;

void pair(inout vec2 a0, inout vec2 a1, vec2 d, float gm, float eps2) {
  float inv = 1.0 / sqrt(dot(d, d) + eps2);
  float k = gm * inv * inv * inv;
  a0 += k * d;
  a1 -= k * d;
}

void accel(${accelArgs.join(", ")}, float gm, float eps2, ${accelOut.join(", ")}) {
${accelZero.join("\n")}
${accelPairs.join("\n")}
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

float stepLimit(${accelArgs.join(", ")}, ${Array.from({ length: count }, (_, b) => `vec2 v${b}`).join(", ")}, float gm, float eps2) {
  return ADAPTIVE_ETA * ${nestMin(limitParts)};
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
${fetch.join("\n")}
  float gm = param(${gIndex}) * uMass;
  float soft = param(${eIndex});
  float eps2 = soft * soft;
  vec2 ${declareA.join(", ")};
  if (uAdaptive == 0) {
    float halfDt = 0.5 * uDt;
    for (int s = 0; s < 64; s++) {
      if (s >= uSubsteps) break;
      ${accelCall}
${halfKick("halfDt")}
${drift("uDt")}
      ${accelCall}
${halfKick("halfDt")}
    }
    outLeft = vec4(0.0, 0.0, 0.0, 1.0);
  } else {
    // One pass of ADAPTIVE_PASS (64) microsteps. The host runs up to
    // ADAPTIVE_MICRO_MAX / 64 passes and sets uForceFinish only on the last,
    // so an earlier pass does not coarsen a step a later pass could afford.
    float left = uContinue == 1 ? texelFetch(uLeft, p, 0).r : uDt;
    for (int s = 0; s < 64; s++) {
      if (!(left > 1.0e-20)) break;
      float h = min(left, stepLimit(${Array.from({ length: count }, (_, b) => `p${b}`).join(", ")}, ${Array.from({ length: count }, (_, b) => `v${b}`).join(", ")}, gm, eps2));
      if (uForceFinish == 1) h = max(h, left / float(64 - s));
      if (!(h > 0.0) || h > left) h = left;
      float halfH = 0.5 * h;
      ${accelCall}
${halfKick("halfH")}
${drift("h")}
      ${accelCall}
${halfKick("halfH")}
      left -= h;
      if (left < 1.0e-20) left = 0.0;
    }
    outLeft = vec4(left, 0.0, 0.0, 1.0);
  }
${writeOut.join("\n")}
}
`;

  const posFetch = [];
  const posNames = [];
  for (let b = 0; b < count; b++) {
    posFetch.push(`  vec2 p${b} = texelFetch(uB${b}, t, 0).xy;`);
    posNames.push(`p${b}`);
  }
  const velLoads = [];
  for (let b = 0; b < count; b++) {
    velLoads.push(`    float v${b} = param(${b});`);
    velLoads.push(`    float a${b} = param(${count + b});`);
  }
  const vx = Array.from({ length: count }, (_, b) => `v${b} * cos(a${b})`).join(" + ");
  const vy = Array.from({ length: count }, (_, b) => `v${b} * sin(a${b})`).join(" + ");
  const sumPos = posNames.join(" + ");
  const dotSum = posNames.map((p) => `dot(${p}, ${p})`).join(" + ");
  const polarKinds = [];
  const cmPolar = [];
  for (let b = 0; b < count; b++) {
    polarKinds.push(`  } else if (uKind == ${5 + b}) {\n    value = polar(p${b});`);
    cmPolar.push(`uKind == ${9 + b} ? p${b}`);
  }
  const cmPick = cmPolar.join(" : ") + ` : p0`;
  const radiusLines = posNames.map((p, b) => `    float r${b} = length(${p});`).join("\n");
  const cmRadiusLines = posNames.map((p, b) => `    float r${b} = length(${p} - c);`).join("\n");
  const farthestChain = (prefix) => {
    const lines = [`    value = r0;`];
    for (let b = 1; b < count; b++) {
      const tests = [];
      for (let k = 0; k < count; k++) if (k !== b) tests.push(`r${b} >= r${k}`);
      const kw = b === 1 ? "if" : "else if";
      lines.push(`    ${kw} (${tests.join(" && ")}) value = r${b};`);
    }
    return lines.join("\n");
  };

  const pi = Math.PI;
  const periodFn = count === 2 ? `
float pairVeff(float s, float l2, float mu, float alpha, float eps2) {
  float s2 = s * s;
  float cent = l2 == 0.0 ? 0.0 : l2 / (2.0 * mu * s2);
  return cent - alpha / sqrt(s2 + eps2);
}

float pairPeriod(vec2 p0, vec2 v0, vec2 p1, vec2 v1, float G, float softening, float mass) {
  vec2 dr = p1 - p0;
  vec2 dv = v1 - v0;
  float r2 = dot(dr, dr);
  float r = sqrt(r2);
  float mu = mass * 0.5;
  float alpha = G * mass * mass;
  if (!(alpha > 0.0) || !(mu > 0.0) || !(r > 0.0)) return 1.0e20;
  float eps2 = softening * softening;
  float E = 0.5 * mu * dot(dv, dv) - alpha / sqrt(r2 + eps2);
  if (!(E < 0.0)) return 1.0e20;
  float L = mu * (dr.x * dv.y - dr.y * dv.x);
  float l2 = L * L;
  float here = pairVeff(r, l2, mu, alpha, eps2);
  float lo = r;
  float hi = r;
  if (!(here >= E)) {
    bool found = false;
    for (int i = 0; i < ${PERIOD_BISECT}; i++) {
      hi *= 2.0;
      if (pairVeff(hi, l2, mu, alpha, eps2) >= E) {
        found = true;
        break;
      }
      if (!(hi < ${PERIOD_HI_CAP}.0)) break;
    }
    if (!found) return 1.0e20;
    for (int i = 0; i < ${PERIOD_BISECT}; i++) {
      float mid = 0.5 * (lo + hi);
      if (pairVeff(mid, l2, mu, alpha, eps2) < E) lo = mid;
      else hi = mid;
    }
  }
  float rout = 0.5 * (lo + hi);
  float rin = 0.0;
  if (l2 > 0.0) {
    float a = 0.0;
    float b = r;
    for (int i = 0; i < ${PERIOD_BISECT}; i++) {
      float mid = 0.5 * (a + b);
      if (!(pairVeff(mid, l2, mu, alpha, eps2) < E)) a = mid;
      else b = mid;
    }
    rin = 0.5 * (a + b);
  }
  float width = rout - rin;
  if (!(width > ${PERIOD_CIRCULAR} * max(rout, 1.0))) {
    float d2 = r2 + eps2;
    float d = sqrt(d2);
    float aRel = (2.0 * G * mass * r) / (d2 * d);
    if (!(aRel > 0.0)) return 1.0e20;
    return ${2 * pi} * sqrt(r / aRel);
  }
  float coef = sqrt(2.0 / mu);
  float sum = 0.0;
  for (int k = 0; k < ${PERIOD_QUAD}; k++) {
    float th = (float(k) + 0.5) * ${pi} / ${PERIOD_QUAD}.0;
    float s = (rin + rout) * 0.5 + (rout - rin) * 0.5 * cos(th);
    float slack = E - pairVeff(s, l2, mu, alpha, eps2);
    if (!(slack > 0.0)) continue;
    sum += sin(th) / (coef * sqrt(slack));
  }
  float T = width * (${pi} / ${PERIOD_QUAD}.0) * sum;
  if (!(T > 0.0)) return 1.0e20;
  return T;
}
` : "";

  const periodBranch = count === 2 ? `  } else if (uKind == 12) {
    vec4 s0 = texelFetch(uB0, t, 0);
    vec4 s1 = texelFetch(uB1, t, 0);
    value = pairPeriod(s0.xy, s0.zw, s1.xy, s1.zw, param(${gIndex}), param(${eIndex}), uMass);
` : "";

  const metricFrag = `${prelude}
${samplers.join("\n")}
uniform int uKind;
uniform float uTime;
${count === 2 ? "uniform float uMass;\n" : ""}layout(location = 0) out vec4 outValue;
${periodFn}

float polar(vec2 p) {
  if (p.x == 0.0 && p.y == 0.0) return 1.0e20;
  return atan(p.y, p.x);
}

void main() {
  ivec2 t = ivec2(gl_FragCoord.xy);
${posFetch.join("\n")}
  float value = 0.0;
  if (uKind == 0) {
${velLoads.join("\n")}
    vec2 momentum = vec2(${vx}, ${vy});
    value = length(momentum) / ${count}.0 * uTime;
${polarKinds.join("\n")}
  } else if (uKind == 9${count > 1 ? ` || ${Array.from({ length: count - 1 }, (_, i) => `uKind == ${10 + i}`).join(" || ")}` : ""}) {
    vec2 c = (${sumPos}) / ${count}.0;
    vec2 p = ${cmPick};
    value = polar(p - c);
  } else if (uKind == 1) {
    value = sqrt((${dotSum}) / ${count}.0);
  } else if (uKind == 3) {
    vec2 c = (${sumPos}) / ${count}.0;
    ${posNames.map((p, b) => `vec2 d${b} = ${p} - c;`).join("\n    ")}
    value = sqrt((${posNames.map((_, b) => `dot(d${b}, d${b})`).join(" + ")}) / ${count}.0);
  } else if (uKind == 8) {
    vec2 c = (${sumPos}) / ${count}.0;
${cmRadiusLines}
${farthestChain()}
${periodBranch}  } else {
${radiusLines}
${farthestChain()}
  }
  outValue = vec4(value, 0.0, 0.0, 1.0);
}
`;

  const farArgs = posNames.map((p) => `vec2 ${p}`).join(", ");
  const farBody = [];
  farBody.push(...posNames.map((p, b) => `  float r${b} = length(${p});`));
  for (let b = 1; b < count; b++) {
    const tests = [];
    for (let k = 0; k < count; k++) if (k !== b) tests.push(`r${b} >= r${k}`);
    const kw = b === 1 ? "if" : "if";
    // Sequential returns match the CPU: the first body from 1 that is >= all wins.
    farBody.push(`  if (${tests.join(" && ")}) return ${b};`);
  }
  farBody.push(`  return 0;`);
  const missingOrigin = [];
  const missingCm = [];
  for (let b = 0; b < count; b++) {
    missingOrigin.push(`  if (uKind == ${5 + b} && p${b}.x == 0.0 && p${b}.y == 0.0) missing = true;`);
    missingCm.push(`  if (uKind == ${9 + b} && p${b}.x == cmPos.x && p${b}.y == cmPos.y) missing = true;`);
  }
  let anchorGlsl = `${anchors[0]}`;
  for (let i = anchors.length - 1; i >= 1; i--) {
    anchorGlsl = `which == ${i} ? ${anchors[i]} : ${anchorGlsl}`;
  }

  const colorFrag = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

${samplers.join("\n")}
uniform sampler2D uMetric;
uniform sampler2D uLut;
uniform int uKind;
uniform int uLog;
uniform float uLo;
uniform float uHi;
out vec4 frag;

int farthest(${farArgs}) {
${farBody.join("\n")}
}

void main() {
  ivec2 t = ivec2(gl_FragCoord.xy);
  float value = texelFetch(uMetric, t, 0).r;
${posFetch.join("\n")}
  bool missing = value != value || abs(value) > 1.0e19;
${missingOrigin.join("\n")}
  vec2 cmPos = (${sumPos}) / ${count}.0;
${missingCm.join("\n")}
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
    vec2 cm = (${sumPos}) / ${count}.0;
    int which = uKind == 8 ? farthest(${posNames.map((p) => `${p} - cm`).join(", ")}) : farthest(${posNames.join(", ")});
    float anchor = ${anchorGlsl};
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

  let packPick = `texelFetch(uB${count - 1}, uTexel, 0)`;
  for (let b = count - 2; b >= 0; b--) {
    packPick = `which == ${b} ? texelFetch(uB${b}, uTexel, 0) : ${packPick}`;
  }
  const packStateFrag = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;

${samplers.join("\n")}
uniform ivec2 uTexel;
out vec4 frag;

void main() {
  int which = int(gl_FragCoord.x);
  vec4 b = ${packPick};
  frag = b;
}
`;

  return { resetFrag, stepFrag, metricFrag, colorFrag, packStateFrag, paramCount: nParam };
}

const trio = planarShaders(3);
export const resetFrag = trio.resetFrag;
export const stepFrag = trio.stepFrag;
export const metricFrag = trio.metricFrag;
export const colorFrag = trio.colorFrag;
export const packStateFrag = trio.packStateFrag;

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
