"use client";

import { useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import { Pause, Play, RotateCcw, Magnet } from "lucide-react";

const SURFACE_VERTEX = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vPosition;
  varying vec3 vViewDir;

  void main() {
    vPosition = position;
    vNormal = normalize(normalMatrix * normal);
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewDir = normalize(-mvPos.xyz);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const SURFACE_FRAGMENT = /* glsl */ `
  uniform float uTime;
  uniform float uIntensity;
  varying vec3 vNormal;
  varying vec3 vPosition;
  varying vec3 vViewDir;

  // Compact 3D procedural hash noise for turbulent magnetospheric plasma
  float hash(vec3 p) {
    p = fract(p * 0.3183099 + vec3(0.1, 0.2, 0.3));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
  }

  float noise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
      mix(mix(hash(i + vec3(0,0,0)), hash(i + vec3(1,0,0)), f.x),
          mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
      mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x),
          mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y),
      f.z
    );
  }

  float fbm(vec3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
      v += a * noise(p);
      p = p * 2.05 + vec3(0.12 * uTime, -0.08 * uTime, 0.06 * uTime);
      a *= 0.5;
    }
    return v;
  }

  void main() {
    vec3 p = normalize(vPosition);
    float n1 = fbm(p * 4.5 + vec3(uTime * 0.14, -uTime * 0.09, uTime * 0.11));
    float n2 = fbm(p * 9.0 - vec3(uTime * 0.22, uTime * 0.15, 0.0));
    float turbulence = smoothstep(0.22, 0.85, n1 * 0.65 + n2 * 0.35);

    // Magnetic polar hotspots aligned with magnetic axis (tilted slightly)
    vec3 magAxis = normalize(vec3(0.22, 0.96, 0.12));
    float pole = pow(abs(dot(p, magAxis)), 5.0);

    // Fresnel limb glow (relativistic atmospheric scattering feel)
    float fresnel = pow(1.0 - max(dot(normalize(vNormal), normalize(vViewDir)), 0.0), 2.8);

    vec3 deepCrust = vec3(0.05, 0.12, 0.26);
    vec3 cyanPlasma = vec3(0.13, 0.82, 0.95);
    vec3 violetCore = vec3(0.54, 0.58, 0.98);
    vec3 amberHot = vec3(0.98, 0.68, 0.22);

    vec3 baseCol = mix(deepCrust, cyanPlasma, turbulence * 0.85);
    baseCol = mix(baseCol, violetCore, clamp(n2 * uIntensity, 0.0, 0.7));
    baseCol += mix(cyanPlasma, amberHot, clamp(uIntensity * 0.65, 0.0, 1.0)) * pole * 1.15;
    baseCol += vec3(0.32, 0.88, 1.0) * fresnel * (0.85 + 0.35 * uIntensity);

    gl_FragColor = vec4(baseCol, 1.0);
  }
`;

const ATMOSPHERE_VERTEX = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vViewDir;
  void main() {
    vNormal = normalize(normalMatrix * normal);
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vViewDir = normalize(-mvPos.xyz);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const ATMOSPHERE_FRAGMENT = /* glsl */ `
  uniform float uIntensity;
  varying vec3 vNormal;
  varying vec3 vViewDir;
  void main() {
    float rim = pow(0.68 - dot(vNormal, vViewDir), 3.2);
    vec3 col = mix(vec3(0.14, 0.78, 0.95), vec3(0.55, 0.56, 0.98), clamp(uIntensity, 0.0, 1.0));
    gl_FragColor = vec4(col, clamp(rim * 0.85, 0.0, 0.85));
  }
`;

function DipoleFieldLines({ radius, visible }: { radius: number; visible: boolean }) {
  const lines = useMemo(() => {
    const out: THREE.Line[] = [];
    const numPhi = 10;
    const shells = [2.25, 3.05];
    const matCyan = new THREE.LineBasicMaterial({
      color: new THREE.Color("#22d3ee"),
      transparent: true,
      opacity: 0.32,
    });
    const matViolet = new THREE.LineBasicMaterial({
      color: new THREE.Color("#818cf8"),
      transparent: true,
      opacity: 0.22,
    });

    shells.forEach((rMax, sIdx) => {
      for (let k = 0; k < numPhi; k++) {
        const phi = (k / numPhi) * Math.PI * 2;
        const pts: THREE.Vector3[] = [];
        const steps = 42;
        for (let i = 0; i <= steps; i++) {
          const theta = 0.22 + (i / steps) * (Math.PI - 0.44);
          const r = radius * rMax * Math.sin(theta) * Math.sin(theta);
          if (r < radius * 0.98) continue;
          pts.push(
            new THREE.Vector3(
              r * Math.sin(theta) * Math.cos(phi),
              r * Math.cos(theta),
              r * Math.sin(theta) * Math.sin(phi)
            )
          );
        }
        const geom = new THREE.BufferGeometry().setFromPoints(pts);
        out.push(new THREE.Line(geom, sIdx === 0 ? matCyan : matViolet));
      }
    });
    return out;
  }, [radius]);

  if (!visible) return null;
  return (
    <group rotation={[0.12, 0, -0.22]}>
      {lines.map((lineObj, i) => (
        <primitive key={i} object={lineObj} />
      ))}
    </group>
  );
}

function AccretionParticles({ radius, paused }: { radius: number; paused: boolean }) {
  const pointsRef = useRef<THREE.Points>(null);
  const count = 420;

  const { positions, colors } = useMemo(() => {
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    const c1 = new THREE.Color("#22d3ee");
    const c2 = new THREE.Color("#818cf8");
    const c3 = new THREE.Color("#f59e0b");

    for (let i = 0; i < count; i++) {
      const r = radius * (1.75 + Math.pow(Math.random(), 1.4) * 2.5);
      const angle = Math.random() * Math.PI * 2;
      const spreadY = (Math.random() - 0.5) * (0.28 + (r - radius * 1.75) * 0.14);
      pos[i * 3] = Math.cos(angle) * r;
      pos[i * 3 + 1] = spreadY;
      pos[i * 3 + 2] = Math.sin(angle) * r;

      const mixCol = i % 9 === 0 ? c3 : i % 3 === 0 ? c2 : c1;
      col[i * 3] = mixCol.r;
      col[i * 3 + 1] = mixCol.g;
      col[i * 3 + 2] = mixCol.b;
    }
    return { positions: pos, colors: col };
  }, [radius]);

  useFrame((_, delta) => {
    if (!paused && pointsRef.current) {
      pointsRef.current.rotation.y += delta * 0.16;
      pointsRef.current.rotation.z = Math.sin(performance.now() * 0.0002) * 0.08;
    }
  });

  return (
    <points ref={pointsRef} rotation={[0.25, 0, 0.14]}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" count={count} array={positions} itemSize={3} />
        <bufferAttribute attach="attributes-color" count={count} array={colors} itemSize={3} />
      </bufferGeometry>
      <pointsMaterial
        size={0.045}
        vertexColors
        transparent
        opacity={0.78}
        sizeAttenuation
        blending={THREE.AdditiveBlending}
        depthWrite={false}
      />
    </points>
  );
}

function StarCoreScene({
  paused,
  showField,
  densityNorm,
  starScale,
  resetTrigger,
}: {
  paused: boolean;
  showField: boolean;
  densityNorm: number;
  starScale: number;
  resetTrigger: number;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const controlsRef = useRef<any>(null);
  const { camera } = useThree();

  const surfaceUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uIntensity: { value: densityNorm },
    }),
    []
  );

  const atmoUniforms = useMemo(
    () => ({
      uIntensity: { value: densityNorm },
    }),
    []
  );

  useFrame((_, delta) => {
    surfaceUniforms.uIntensity.value = THREE.MathUtils.lerp(
      surfaceUniforms.uIntensity.value,
      densityNorm,
      0.08
    );
    atmoUniforms.uIntensity.value = surfaceUniforms.uIntensity.value;
    if (!paused) {
      surfaceUniforms.uTime.value += delta;
      if (groupRef.current) {
        groupRef.current.rotation.y += delta * (0.24 + densityNorm * 0.25);
      }
    }
    if (groupRef.current) {
      const targetScale = starScale;
      groupRef.current.scale.lerp(new THREE.Vector3(targetScale, targetScale, targetScale), 0.08);
    }
  });

  // Reset camera position when resetTrigger increments
  const lastReset = useRef(resetTrigger);
  if (lastReset.current !== resetTrigger) {
    lastReset.current = resetTrigger;
    camera.position.set(0, 0.9, 5.2);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }

  return (
    <>
      <ambientLight intensity={0.35} />
      <pointLight position={[6, 4, 6]} intensity={1.8} color="#67e8f9" />
      <pointLight position={[-6, -3, -5]} intensity={1.1} color="#818cf8" />
      <Stars radius={45} depth={30} count={1400} factor={2.6} saturation={0.3} fade speed={0.4} />

      <group ref={groupRef}>
        {/* Neutron star surface */}
        <mesh>
          <sphereGeometry args={[1.18, 64, 64]} />
          <shaderMaterial
            vertexShader={SURFACE_VERTEX}
            fragmentShader={SURFACE_FRAGMENT}
            uniforms={surfaceUniforms}
          />
        </mesh>

        {/* Atmospheric halo / relativistic lensing rim */}
        <mesh scale={[1.16, 1.16, 1.16]}>
          <sphereGeometry args={[1.18, 48, 48]} />
          <shaderMaterial
            vertexShader={ATMOSPHERE_VERTEX}
            fragmentShader={ATMOSPHERE_FRAGMENT}
            uniforms={atmoUniforms}
            transparent
            blending={THREE.AdditiveBlending}
            side={THREE.BackSide}
            depthWrite={false}
          />
        </mesh>

        {/* Subtle polar pulsar beams */}
        <group rotation={[0.12, 0, -0.22]}>
          <mesh position={[0, 2.35, 0]}>
            <coneGeometry args={[0.38, 2.5, 24, 1, true]} />
            <meshBasicMaterial
              color="#67e8f9"
              transparent
              opacity={0.11}
              side={THREE.DoubleSide}
              blending={THREE.AdditiveBlending}
              depthWrite={false}
            />
          </mesh>
          <mesh position={[0, -2.35, 0]} rotation={[Math.PI, 0, 0]}>
            <coneGeometry args={[0.38, 2.5, 24, 1, true]} />
            <meshBasicMaterial
              color="#67e8f9"
              transparent
              opacity={0.11}
              side={THREE.DoubleSide}
              blending={THREE.AdditiveBlending}
              depthWrite={false}
            />
          </mesh>
        </group>

        {/* Gravitational-lensing-inspired equatorial photon ring */}
        <mesh rotation={[Math.PI / 2 - 0.22, 0.14, 0]}>
          <ringGeometry args={[1.65, 1.72, 96]} />
          <meshBasicMaterial
            color="#38bdf8"
            transparent
            opacity={0.22}
            side={THREE.DoubleSide}
            blending={THREE.AdditiveBlending}
            depthWrite={false}
          />
        </mesh>

        <DipoleFieldLines radius={1.18} visible={showField} />
        <AccretionParticles radius={1.18} paused={paused} />
      </group>

      <OrbitControls
        ref={controlsRef}
        enablePan={false}
        enableDamping
        dampingFactor={0.06}
        minDistance={2.8}
        maxDistance={9.5}
      />
    </>
  );
}

export interface NeutronStar3DProps {
  /** Normalized central density [0..1] modulating thermal plasma glow & rotation */
  densityNorm?: number;
  /** Visual scale factor mapped from stellar radius */
  starScale?: number;
  /** Compact height mode for Lab view vs Hero */
  heightClass?: string;
  /** Optional live telemetry overlay */
  telemetry?: {
    massMsun?: number | null;
    radiusKm?: number | null;
    epsCMeV?: number | null;
    compactness?: number | null;
  };
}

export function NeutronStar3D({
  densityNorm = 0.45,
  starScale = 1.0,
  heightClass = "h-[480px] lg:h-[580px]",
  telemetry,
}: NeutronStar3DProps) {
  const [paused, setPaused] = useState(false);
  const [showField, setShowField] = useState(true);
  const [resetTrigger, setResetTrigger] = useState(0);

  return (
    <div
      className={`relative w-full overflow-hidden rounded-2xl border border-slate-800/80 bg-abyss/60 ${heightClass}`}
    >
      <Canvas
        dpr={[1, 1.75]}
        camera={{ position: [0, 0.9, 5.2], fov: 42 }}
        gl={{ antialias: true, powerPreference: "high-performance", alpha: true }}
      >
        <StarCoreScene
          paused={paused}
          showField={showField}
          densityNorm={densityNorm}
          starScale={starScale}
          resetTrigger={resetTrigger}
        />
      </Canvas>

      {/* Top-left scientific badge */}
      <div className="pointer-events-none absolute left-4 top-4 flex flex-col gap-1">
        <span className="inline-flex items-center gap-2 rounded-full border border-cyanpulse/30 bg-void/75 px-3 py-1 font-mono text-[10px] uppercase tracking-[0.16em] text-cyanbright backdrop-blur-md">
          <span className="h-1.5 w-1.5 rounded-full bg-cyanpulse animate-pulse" />
          Interactive 3D Neutron Star
        </span>
        <span className="font-mono text-[10px] text-slate-400">
          Illustrative WebGL magnetosphere · Drag to orbit · Scroll to zoom
        </span>
      </div>

      {/* Live backend telemetry overlay when provided */}
      {telemetry && (
        <div className="pointer-events-none absolute bottom-4 left-4 grid grid-cols-2 gap-2 rounded-xl border border-slate-800/80 bg-void/80 p-3 font-mono text-[11px] backdrop-blur-md sm:grid-cols-4">
          <div>
            <div className="text-[9px] uppercase tracking-wider text-slate-500">M (PINN)</div>
            <div className="text-cyanbright">
              {telemetry.massMsun != null ? `${telemetry.massMsun.toFixed(3)} M☉` : "—"}
            </div>
          </div>
          <div>
            <div className="text-[9px] uppercase tracking-wider text-slate-500">R (PINN)</div>
            <div className="text-slate-100">
              {telemetry.radiusKm != null ? `${telemetry.radiusKm.toFixed(2)} km` : "—"}
            </div>
          </div>
          <div>
            <div className="text-[9px] uppercase tracking-wider text-slate-500">ε_c</div>
            <div className="text-plasma">
              {telemetry.epsCMeV != null ? `${telemetry.epsCMeV.toFixed(0)} MeV/fm³` : "—"}
            </div>
          </div>
          <div>
            <div className="text-[9px] uppercase tracking-wider text-slate-500">GM/Rc²</div>
            <div className="text-violetflux">
              {telemetry.compactness != null ? telemetry.compactness.toFixed(3) : "—"}
            </div>
          </div>
        </div>
      )}

      {/* Interactive camera & simulation controls */}
      <div className="absolute bottom-4 right-4 flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => setPaused((p) => !p)}
          title={paused ? "Resume rotation" : "Pause rotation"}
          className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700/80 bg-void/80 text-slate-300 backdrop-blur-md transition hover:border-cyanpulse/60 hover:text-cyanbright"
        >
          {paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
        </button>
        <button
          type="button"
          onClick={() => setShowField((f) => !f)}
          title="Toggle magnetic field lines"
          className={`flex h-8 w-8 items-center justify-center rounded-lg border backdrop-blur-md transition ${
            showField
              ? "border-cyanpulse/50 bg-cyanpulse/15 text-cyanbright"
              : "border-slate-700/80 bg-void/80 text-slate-400 hover:text-slate-200"
          }`}
        >
          <Magnet className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={() => setResetTrigger((n) => n + 1)}
          title="Reset camera view"
          className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700/80 bg-void/80 text-slate-300 backdrop-blur-md transition hover:border-cyanpulse/60 hover:text-cyanbright"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
