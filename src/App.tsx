/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { SlidersHorizontal, X } from "lucide-react";
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { FormfluxRoseEngine, type OrbitState } from "./formflux/engine";
import { DURATION } from "./formflux/quotes";
import { ROSE_PALETTES, roseCamera, type RosePalette } from "./formflux/rose";

const DEFAULT_GLOW = 0.20;
const PEAK_BLOOM_TIME = 10.6;

export default function App() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<FormfluxRoseEngine | null>(null);
  const timeRef = useRef<number>(0);
  const glowRef = useRef<number>(DEFAULT_GLOW);
  const paletteRef = useRef<RosePalette>(ROSE_PALETTES[0]);
  const orbitRef = useRef<OrbitState>({
    active: false,
    azimuth: -0.25,
    elevation: 0.34,
    distance: 9.4,
    aimY: -0.34,
  });
  const dragRef = useRef<{
    pointerId: number;
    x: number;
    y: number;
    azimuth: number;
    elevation: number;
  } | null>(null);

  const [glow, setGlow] = useState(DEFAULT_GLOW);
  const [paletteId, setPaletteId] = useState(ROSE_PALETTES[0].id);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [orbitActive, setOrbitActive] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    glowRef.current = glow;
  }, [glow]);

  useEffect(() => {
    const found = ROSE_PALETTES.find((p) => p.id === paletteId) || ROSE_PALETTES[0];
    paletteRef.current = found;
  }, [paletteId]);

  // Mount WebGL2 engine and animation loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      timeRef.current = PEAK_BLOOM_TIME;
    }

    let disposed = false;
    let rafId = 0;
    let lastTs = performance.now();

    const resizeCanvas = () => {
      const engine = engineRef.current;
      if (!canvas || !engine) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(Math.floor(canvas.clientWidth * dpr), 2);
      const h = Math.max(Math.floor(canvas.clientHeight * dpr), 2);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      engine.resize(w, h);
    };

    const handleContextLost = (e: Event) => {
      e.preventDefault();
      cancelAnimationFrame(rafId);
      setErrorMsg("WebGL context was interrupted. Waiting to restore...");
    };

    const handleContextRestored = () => {
      setErrorMsg(null);
      try {
        const engine = new FormfluxRoseEngine(canvas);
        engineRef.current = engine;
        resizeCanvas();
        lastTs = performance.now();
        rafId = requestAnimationFrame(tick);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Unable to restore WebGL2 renderer.");
      }
    };

    const tick = (now: number) => {
      if (disposed) return;
      const engine = engineRef.current;
      if (!engine) return;

      const dt = Math.min(Math.max((now - lastTs) / 1000, 0), 0.1);
      lastTs = now;

      if (!prefersReduced) {
        timeRef.current = (timeRef.current + dt) % DURATION;
      }

      engine.render(timeRef.current, {
        glow: glowRef.current,
        palette: paletteRef.current,
        orbit: orbitRef.current,
      });

      rafId = requestAnimationFrame(tick);
    };

    try {
      const engine = new FormfluxRoseEngine(canvas);
      engineRef.current = engine;
      resizeCanvas();

      // Re-bake font atlas once the bundled DejaVuSansMono-Bold font finishes loading
      if (document.fonts && document.fonts.load) {
        document.fonts
          .load('700 64px "FormfluxMono"')
          .then(() => {
            if (!disposed && engineRef.current === engine) {
              engine.refreshFontAtlas();
            }
          })
          .catch(() => {
            // Keep system monospace fallback atlas if webfont fails
          });
      }

      rafId = requestAnimationFrame(tick);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "WebGL2 is required to render this sculpture.");
    }

    canvas.addEventListener("webglcontextlost", handleContextLost);
    canvas.addEventListener("webglcontextrestored", handleContextRestored);
    window.addEventListener("resize", resizeCanvas);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      canvas.removeEventListener("webglcontextlost", handleContextLost);
      canvas.removeEventListener("webglcontextrestored", handleContextRestored);
      window.removeEventListener("resize", resizeCanvas);
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  const activateOrbitFromCurrent = () => {
    if (orbitRef.current.active) return;
    const cam = roseCamera(timeRef.current);
    const dx = cam.eye[0] - cam.target[0];
    const dy = cam.eye[1] - cam.target[1];
    const dz = cam.eye[2] - cam.target[2];
    const dist = Math.hypot(dx, dy, dz);
    orbitRef.current = {
      active: true,
      azimuth: Math.atan2(dx, dz),
      elevation: Math.asin(Math.max(-0.98, Math.min(0.98, dy / Math.max(dist, 1e-6)))),
      distance: dist,
      aimY: cam.target[1],
    };
    setOrbitActive(true);
  };

  const resetCamera = () => {
    orbitRef.current.active = false;
    setOrbitActive(false);
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    activateOrbitFromCurrent();
    dragRef.current = {
      pointerId: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      azimuth: orbitRef.current.azimuth,
      elevation: orbitRef.current.elevation,
    };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const dx = e.clientX - drag.x;
    const dy = e.clientY - drag.y;
    orbitRef.current.azimuth = drag.azimuth - dx * 0.0075;
    orbitRef.current.elevation = Math.max(
      -1.15,
      Math.min(1.25, drag.elevation + dy * 0.0065),
    );
  };

  const handlePointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (dragRef.current?.pointerId === e.pointerId) {
      dragRef.current = null;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    activateOrbitFromCurrent();
    orbitRef.current.distance = Math.max(
      4.5,
      Math.min(15.5, orbitRef.current.distance + e.deltaY * 0.006),
    );
  };

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-[#030304] text-[#f4f1f2] select-none">
      {/* Full-viewport WebGL2 sculpture canvas */}
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onWheel={handleWheel}
        onDoubleClick={resetCamera}
        className="block h-full w-full cursor-grab active:cursor-grabbing touch-none"
        aria-label="Animated 3D ASCII rose sculpture"
      />

      {/* Graceful fallback if WebGL2 fails */}
      {errorMsg && (
        <div className="pointer-events-auto absolute inset-0 z-30 flex items-center justify-center bg-[#030304]/95 px-6 text-center">
          <div className="max-w-md space-y-3">
            <h1 className="font-display text-3xl font-medium tracking-tight text-white">
              It&apos;s For Sneha ❤️
            </h1>
            <p className="text-sm leading-relaxed text-white/70">{errorMsg}</p>
          </div>
        </div>
      )}

      {/* Subtle top-left unboxed title */}
      <header className="pointer-events-none absolute inset-x-0 top-0 z-10 flex items-start justify-between px-6 py-5 sm:px-8 sm:py-6">
        <h1 className="font-display italic text-2xl font-medium tracking-wide text-white/95 sm:text-[32px] leading-none">
          It&apos;s For Sneha <span className="not-italic">❤️</span>
        </h1>

        {/* Single discreet toggle button for studio controls */}
        <button
          type="button"
          onClick={() => setControlsOpen((v) => !v)}
          className="pointer-events-auto inline-flex h-10 items-center gap-2 rounded-lg border border-white/12 bg-black/45 px-3.5 text-xs font-medium text-white/85 backdrop-blur-md transition-colors hover:bg-white/10 hover:text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white/60 whitespace-nowrap shrink-0"
          aria-expanded={controlsOpen}
          aria-label={controlsOpen ? "Close controls" : "Open controls"}
        >
          {controlsOpen ? <X className="h-3.5 w-3.5" /> : <SlidersHorizontal className="h-3.5 w-3.5" />}
          <span>Controls</span>
        </button>
      </header>

      {/* Collapsible controls panel (closed by default) */}
      {controlsOpen && (
        <aside
          aria-label="Sculpture controls"
          className="pointer-events-auto absolute right-6 top-18 z-20 w-[264px] rounded-xl border border-white/12 bg-black/65 p-5 backdrop-blur-xl sm:right-8 sm:top-20"
        >
          <div className="space-y-5">
            {/* Palette */}
            <div className="space-y-2.5">
              <div className="text-xs font-medium text-white/75">Palette</div>
              <div className="grid grid-cols-2 gap-1.5">
                {ROSE_PALETTES.map((p) => {
                  const active = p.id === paletteId;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setPaletteId(p.id)}
                      className={`inline-flex h-9 items-center gap-2 rounded-lg px-2.5 text-xs transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-white/60 ${
                        active
                          ? "bg-white/14 text-white border border-white/25"
                          : "bg-white/5 text-white/65 border border-transparent hover:bg-white/10 hover:text-white"
                      }`}
                    >
                      <span
                        className="h-2.5 w-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: p.swatch }}
                        aria-hidden="true"
                      />
                      <span className="truncate">{p.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Glow intensity */}
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="glow-range" className="font-medium text-white/75">
                  Glow
                </label>
                <span className="font-code tabular-nums text-white/55">
                  {glow.toFixed(2)}
                </span>
              </div>
              <input
                id="glow-range"
                type="range"
                min={0}
                max={0.45}
                step={0.01}
                value={glow}
                onChange={(e) => setGlow(parseFloat(e.target.value))}
                className="studio-slider w-full"
              />
            </div>

            {/* Camera */}
            <div className="flex items-center justify-between gap-2 border-t border-white/10 pt-4">
              <span className="text-xs text-white/65">
                {orbitActive ? "Free orbit" : "Auto camera"}
              </span>
              {orbitActive ? (
                <button
                  type="button"
                  onClick={resetCamera}
                  className="text-xs font-medium text-white/90 underline underline-offset-4 hover:text-white whitespace-nowrap shrink-0"
                >
                  Reset view
                </button>
              ) : (
                <span className="text-[11px] text-white/40 whitespace-nowrap">
                  Drag to orbit
                </span>
              )}
            </div>
          </div>
        </aside>
      )}
    </main>
  );
}
