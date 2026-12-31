import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Eraser, Pen, RotateCcw, RotateCw, Crosshair } from 'lucide-react';
import { IMG_SIZE } from '../lib/ftlcModels';
import { DIGIT_PRESETS } from '../lib/digitPresets';
import { LETTER_PRESETS } from '../lib/letterPresets';

interface DrawingCanvasProps {
  grid: Float64Array;
  onChange: (next: Float64Array) => void;
  presetMode: 'digits' | 'letters';
  activePreset: number | null;
  onSelectPreset: (index: number) => void;
  autoCenter: boolean;
  onToggleAutoCenter: () => void;
  onApplyCenter: () => void;
  onRotate90: () => void;
  showNormalized: boolean;
  displayedGrid: Float64Array;
}

export const DrawingCanvas: React.FC<DrawingCanvasProps> = ({
  grid,
  onChange,
  presetMode,
  activePreset,
  onSelectPreset,
  autoCenter,
  onToggleAutoCenter,
  onApplyCenter,
  onRotate90,
  showNormalized,
  displayedGrid,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const drawingRef = useRef(false);
  const lastPosRef = useRef<{ x: number; y: number } | null>(null);
  const gridRef = useRef(grid);
  gridRef.current = grid;

  const [tool, setTool] = useState<'draw' | 'erase'>('draw');
  const [brushRadius, setBrushRadius] = useState(1.65);
  const [showGridLines, setShowGridLines] = useState(true);
  const [hoverCell, setHoverCell] = useState<{ r: number; c: number; v: number } | null>(null);

  const renderCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const size = canvas.width;
    const cell = size / IMG_SIZE;
    const data = showNormalized ? displayedGrid : grid;

    ctx.fillStyle = '#0F172A';
    ctx.fillRect(0, 0, size, size);

    for (let r = 0; r < IMG_SIZE; r++) {
      for (let c = 0; c < IMG_SIZE; c++) {
        const v = Math.max(0, Math.min(1, data[r * IMG_SIZE + c]));
        if (v > 0.002) {
          const l = Math.round(15 + v * 240);
          ctx.fillStyle = `rgb(${l}, ${Math.min(255, l + Math.round(v * 2))}, ${Math.min(255, l + Math.round(v * 8))})`;
          ctx.fillRect(c * cell, r * cell, Math.ceil(cell), Math.ceil(cell));
        }
      }
    }

    if (showGridLines) {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 1; i < IMG_SIZE; i++) {
        const p = Math.round(i * cell) + 0.5;
        ctx.moveTo(p, 0);
        ctx.lineTo(p, size);
        ctx.moveTo(0, p);
        ctx.lineTo(size, p);
      }
      ctx.stroke();
    }

    // Subtle 20x20 MNIST bounding box guide when centering is active
    if (autoCenter) {
      ctx.strokeStyle = 'rgba(59, 130, 246, 0.45)';
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.strokeRect(4 * cell + 0.5, 4 * cell + 0.5, 20 * cell - 1, 20 * cell - 1);
      ctx.setLineDash([]);
    }
  }, [grid, displayedGrid, showNormalized, showGridLines, autoCenter]);

  useEffect(() => {
    renderCanvas();
  }, [renderCanvas]);

  const getCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * IMG_SIZE;
    const y = ((e.clientY - rect.top) / rect.height) * IMG_SIZE;
    return { x, y };
  };

  const paintSegment = (
    from: { x: number; y: number },
    to: { x: number; y: number }
  ) => {
    const next = new Float64Array(gridRef.current);
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const lenSq = dx * dx + dy * dy;
    const radius = tool === 'erase' ? brushRadius + 0.4 : brushRadius;

    for (let r = 0; r < IMG_SIZE; r++) {
      for (let c = 0; c < IMG_SIZE; c++) {
        const px = c + 0.5;
        const py = r + 0.5;
        const t =
          lenSq > 1e-6
            ? Math.max(0, Math.min(1, ((px - from.x) * dx + (py - from.y) * dy) / lenSq))
            : 0;
        const dist = Math.hypot(px - (from.x + t * dx), py - (from.y + t * dy));
        const falloff = Math.max(0, Math.min(1, (radius + 0.5 - dist) / 1.05));
        if (falloff > 0) {
          const idx = r * IMG_SIZE + c;
          if (tool === 'draw') {
            next[idx] = Math.max(next[idx], falloff);
          } else {
            next[idx] = Math.max(0, next[idx] * (1 - falloff));
          }
        }
      }
    }
    gridRef.current = next;
    onChange(next);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    drawingRef.current = true;
    const pos = getCoords(e);
    lastPosRef.current = pos;
    paintSegment(pos, pos);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pos = getCoords(e);
    const c = Math.max(0, Math.min(IMG_SIZE - 1, Math.floor(pos.x)));
    const r = Math.max(0, Math.min(IMG_SIZE - 1, Math.floor(pos.y)));
    const activeData = showNormalized ? displayedGrid : grid;
    setHoverCell({ r, c, v: activeData[r * IMG_SIZE + c] });

    if (!drawingRef.current || !lastPosRef.current) return;
    paintSegment(lastPosRef.current, pos);
    lastPosRef.current = pos;
  };

  const handlePointerUp = () => {
    drawingRef.current = false;
    lastPosRef.current = null;
  };

  const handleClear = () => {
    const empty = new Float64Array(IMG_SIZE * IMG_SIZE);
    gridRef.current = empty;
    onChange(empty);
  };

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg">
          <button
            type="button"
            onClick={() => setTool('draw')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tool === 'draw'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            <Pen className="w-3.5 h-3.5" />
            Draw
          </button>
          <button
            type="button"
            onClick={() => setTool('erase')}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tool === 'erase'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            <Eraser className="w-3.5 h-3.5" />
            Erase
          </button>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onRotate90}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-[#334155] bg-white border border-[#CBD5E1] rounded-md hover:bg-[#F1F5F9] transition-colors whitespace-nowrap shrink-0"
            title="Rotate drawing 90° clockwise"
          >
            <RotateCw className="w-3.5 h-3.5" />
            90°
          </button>
          <button
            type="button"
            onClick={onApplyCenter}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-[#334155] bg-white border border-[#CBD5E1] rounded-md hover:bg-[#F1F5F9] transition-colors whitespace-nowrap shrink-0"
            title="Scale bounding box to 20×20 and center mass"
          >
            <Crosshair className="w-3.5 h-3.5" />
            Center
          </button>
          <button
            type="button"
            onClick={handleClear}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-[#334155] bg-white border border-[#CBD5E1] rounded-md hover:bg-[#F1F5F9] transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Clear
          </button>
        </div>
      </div>

      {/* Canvas Container */}
      <div className="relative rounded-lg overflow-hidden border border-[#CBD5E1] bg-[#0F172A] aspect-square w-full max-w-[392px] mx-auto lg:mx-0">
        <canvas
          ref={canvasRef}
          width={392}
          height={392}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={() => {
            handlePointerUp();
            setHoverCell(null);
          }}
          className="w-full h-full block touch-none cursor-crosshair"
          aria-label="28 by 28 handwritten digit drawing canvas"
        />
      </div>

      {/* Hover Coordinates & Options */}
      <div className="flex items-center justify-between text-xs text-[#64748B] font-mono tabular-nums min-h-[20px]">
        <span>
          {hoverCell
            ? `r=${String(hoverCell.r).padStart(2, '0')} · c=${String(hoverCell.c).padStart(2, '0')} · X=${hoverCell.v.toFixed(2)}`
            : '28 × 28 grayscale array X'}
        </span>
        <button
          type="button"
          onClick={() => setShowGridLines((v) => !v)}
          className="font-sans text-xs text-[#475569] hover:text-[#0F172A] underline underline-offset-2 whitespace-nowrap shrink-0"
        >
          {showGridLines ? 'Hide grid' : 'Show grid'}
        </button>
      </div>

      {/* Brush Slider & Auto-Center Toggle */}
      <div className="flex flex-col gap-3 pt-2 border-t border-[#E2E8F0]">
        <label className="flex items-center justify-between gap-4 text-xs text-[#334155]">
          <span className="whitespace-nowrap shrink-0 font-medium">
            Brush radius
          </span>
          <input
            type="range"
            min={1.0}
            max={2.6}
            step={0.05}
            value={brushRadius}
            onChange={(e) => setBrushRadius(parseFloat(e.target.value))}
            className="flex-1 accent-[#1D4ED8] h-1.5"
          />
          <span className="font-mono tabular-nums text-[#0F172A] w-12 text-right">
            {brushRadius.toFixed(2)} px
          </span>
        </label>

        <label className="flex items-center justify-between gap-3 text-xs text-[#334155] cursor-pointer select-none">
          <span>Auto-center input (MNIST 20×20 box)</span>
          <input
            type="checkbox"
            checked={autoCenter}
            onChange={onToggleAutoCenter}
            className="w-4 h-4 rounded accent-[#1D4ED8]"
          />
        </label>
      </div>

      {/* Preset Digits 0–9 or Letters A–Z */}
      <div className="flex flex-col gap-2 pt-2 border-t border-[#E2E8F0]">
        <span className="text-xs text-[#64748B]">
          {presetMode === 'digits' ? 'Load sample digit (0–9)' : 'Load sample letter (A–Z)'}
        </span>
        {presetMode === 'digits' ? (
          <div className="grid grid-cols-10 gap-1">
            {DIGIT_PRESETS.map((_, d) => (
              <button
                key={d}
                type="button"
                onClick={() => onSelectPreset(d)}
                className={`h-9 text-sm font-mono font-medium tabular-nums rounded-md border transition-colors ${
                  activePreset === d
                    ? 'bg-[#1D4ED8] text-white border-[#1D4ED8]'
                    : 'bg-white text-[#334155] border-[#E2E8F0] hover:border-[#94A3B8] hover:text-[#0F172A]'
                }`}
                aria-label={`Load sample digit ${d}`}
              >
                {d}
              </button>
            ))}
          </div>
        ) : (
          <div className="grid grid-cols-9 sm:grid-cols-13 gap-1">
            {LETTER_PRESETS.map((item, idx) => (
              <button
                key={item.letter}
                type="button"
                onClick={() => onSelectPreset(idx)}
                className={`h-8 text-xs font-mono font-medium rounded-md border transition-colors ${
                  activePreset === idx
                    ? 'bg-[#1D4ED8] text-white border-[#1D4ED8]'
                    : 'bg-white text-[#334155] border-[#E2E8F0] hover:border-[#94A3B8] hover:text-[#0F172A]'
                }`}
                aria-label={`Load sample letter ${item.letter}`}
              >
                {item.letter}
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
