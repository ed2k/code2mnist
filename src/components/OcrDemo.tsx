import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Check, Copy, Download, Upload } from 'lucide-react';
import {
  buildLatinModel,
  DENSITY_GRID,
  GLYPH_GRID,
  LatinModel,
  OcrLine,
  OcrResult,
  runOcr,
  TILE_SIZE,
} from '../lib/ocrEngine';
import { OCR_SAMPLES, renderSampleToImageData } from '../lib/ocrSamples';
import { OcrCodeView } from './OcrCodeView';

type SampleId = 'document' | 'invoice' | 'sign' | 'custom' | 'upload';
type InspectTab = 'segment' | 'features' | 'benchmark';

const EDGE_DIRS = [
  { label: 'dx > 0', arrow: '→' },
  { label: 'dx < 0', arrow: '←' },
  { label: 'dy > 0', arrow: '↓' },
  { label: 'dy < 0', arrow: '↑' },
  { label: 'd1 > 0', arrow: '↘' },
  { label: 'd1 < 0', arrow: '↖' },
  { label: 'd2 > 0', arrow: '↙' },
  { label: 'd2 < 0', arrow: '↗' },
];

const BENCHMARK_ROWS = [
  { dataset: 'ICDAR Series (Hmean)', ours: '18.00', tesseract: '12.68', win: true },
  { dataset: 'CC-OCR (Micro F1)', ours: '20.36', tesseract: '24.67', win: false },
  { dataset: 'OCRBench v2 Subset', ours: '23.53', tesseract: '33.15', win: false },
  { dataset: 'Overall (35 tasks)', ours: '20.63', tesseract: '23.50', win: false },
];

const PIPELINE_STEPS = [
  { file: 'detect.py', stage: 'Find Text', detail: 'Otsu global thresholding, connected components, and sweep-line horizontal row grouping with adaptive word-gap splitting.' },
  { file: 'crop.py', stage: 'Masks & Skew', detail: 'Generates clean foreground polarity masks (light-on-dark or dark-on-light), corrects skew, and proposes unstick cuts.' },
  { file: 'glyph.py', stage: '388-D Features', detail: 'Aspect-preserving resize into a 30×30 tile, 5×5 Gaussian blur, 8-direction Sobel edges (6×6×8) + ink density (10×10).' },
  { file: 'train.py', stage: 'Ridge Regression', detail: 'Renders synthetic font glyphs in code and solves exact regularized least squares (XᵀX + 1.4I)⁻¹XᵀY with zero neural nets.' },
  { file: 'read.py', stage: 'DP Graph Decode', detail: 'Treats every candidate span as a graph edge scored by cosine similarity, ridge weights, and geometry penalties; DP finds the max-score path.' },
];

const SmallGridCanvas: React.FC<{
  data: Float32Array;
  gridSize: number;
  ramp: 'dark' | 'cobalt' | 'amber';
  className?: string;
}> = ({ data, gridSize, ramp, className = 'w-full aspect-square' }) => {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    let mx = 0;
    for (let i = 0; i < data.length; i++) if (data[i] > mx) mx = data[i];
    mx = mx || 1;

    const img = ctx.createImageData(gridSize, gridSize);
    for (let i = 0; i < gridSize * gridSize; i++) {
      const t = Math.max(0, Math.min(1, data[i] / mx));
      let r = 248, g = 250, b = 252;
      if (ramp === 'dark') {
        r = Math.round(248 + (15 - 248) * t);
        g = Math.round(250 + (23 - 250) * t);
        b = Math.round(252 + (42 - 252) * t);
      } else if (ramp === 'cobalt') {
        r = Math.round(248 + (29 - 248) * t);
        g = Math.round(250 + (78 - 250) * t);
        b = Math.round(252 + (216 - 252) * t);
      } else {
        r = Math.round(248 + (180 - 248) * t);
        g = Math.round(250 + (83 - 250) * t);
        b = Math.round(252 + (9 - 252) * t);
      }
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g;
      img.data[i * 4 + 2] = b;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [data, gridSize, ramp]);

  return (
    <canvas
      ref={ref}
      width={gridSize}
      height={gridSize}
      style={{ imageRendering: 'pixelated' }}
      className={`rounded-sm border border-[#E2E8F0] bg-white block ${className}`}
    />
  );
};

export const OcrDemo: React.FC = () => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [model, setModel] = useState<LatinModel | null>(null);
  const [sampleId, setSampleId] = useState<SampleId>('document');
  const [uploadedImageData, setUploadedImageData] = useState<ImageData | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Custom text generator state
  const [customText, setCustomText] = useState('HELLO WORLD\nInvoice #4092\nTotal: $89.50');
  const [customFont, setCustomFont] = useState<'sans' | 'mono' | 'serif'>('sans');
  const [customDarkBg, setCustomDarkBg] = useState(false);
  const [customNoise, setCustomNoise] = useState(0);

  // Interactive viewer state
  const [minSimilarity, setMinSimilarity] = useState(0.25);
  const [selectedLineIdx, setSelectedLineIdx] = useState(0);
  const [selectedCharIdx, setSelectedCharIdx] = useState(0);
  const [inspectTab, setInspectTab] = useState<InspectTab>('segment');
  const [copiedText, setCopiedText] = useState(false);

  // Build client-side Ridge Regression + Multi-font prototype model once
  useEffect(() => {
    const id = window.setTimeout(() => {
      setModel(buildLatinModel());
    }, 10);
    return () => window.clearTimeout(id);
  }, []);

  const currentImageData = useMemo(() => {
    if (sampleId === 'upload' && uploadedImageData) return uploadedImageData;
    if (sampleId === 'custom') {
      const fontCss =
        customFont === 'mono'
          ? '400 30px "IBM Plex Mono", "Courier New", monospace'
          : customFont === 'serif'
          ? '400 32px Georgia, "Times New Roman", serif'
          : '400 32px "DM Sans", Arial, sans-serif';
      return renderSampleToImageData({
        bg: customDarkBg ? '#0F172A' : '#FFFFFF',
        fg: customDarkBg ? '#F8FAFC' : '#0F172A',
        font: fontCss,
        lines: customText.split('\n').slice(0, 6),
        lineHeight: 50,
        padX: 28,
        padY: 32,
        width: 560,
        noise: customNoise,
      });
    }
    const spec = OCR_SAMPLES.find((s) => s.id === sampleId) ?? OCR_SAMPLES[0];
    return renderSampleToImageData(spec);
  }, [sampleId, uploadedImageData, customText, customFont, customDarkBg, customNoise]);

  const ocrResult: OcrResult | null = useMemo(() => {
    if (!model || !currentImageData) return null;
    return runOcr(currentImageData, model);
  }, [model, currentImageData]);

  // Keep selected line & char indices in bounds when image changes
  const activeLine: OcrLine | null = useMemo(() => {
    if (!ocrResult || ocrResult.lines.length === 0) return null;
    return ocrResult.lines[Math.min(selectedLineIdx, ocrResult.lines.length - 1)];
  }, [ocrResult, selectedLineIdx]);

  const activeChar = useMemo(() => {
    if (!activeLine || activeLine.chars.length === 0) return null;
    return activeLine.chars[Math.min(selectedCharIdx, activeLine.chars.length - 1)];
  }, [activeLine, selectedCharIdx]);

  // Paint source image onto preview canvas
  useEffect(() => {
    const c = previewCanvasRef.current;
    if (!c || !currentImageData) return;
    c.width = currentImageData.width;
    c.height = currentImageData.height;
    const ctx = c.getContext('2d');
    if (ctx) ctx.putImageData(currentImageData, 0, 0);
  }, [currentImageData]);

  const visibleLines = useMemo(() => {
    if (!ocrResult) return [];
    return ocrResult.lines.filter((l) => l.similarity >= minSimilarity);
  }, [ocrResult, minSimilarity]);

  const fullTranscript = useMemo(
    () => visibleLines.map((l) => l.text).join('\n'),
    [visibleLines]
  );

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadError(null);
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const maxSide = 900;
        const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
        const w = Math.max(16, Math.round(img.width * scale));
        const h = Math.max(16, Math.round(img.height * scale));
        const off = document.createElement('canvas');
        off.width = w;
        off.height = h;
        const ctx = off.getContext('2d', { willReadFrequently: true });
        if (!ctx) return;
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        setUploadedImageData(ctx.getImageData(0, 0, w, h));
        setSampleId('upload');
        setSelectedLineIdx(0);
        setSelectedCharIdx(0);
      };
      img.onerror = () => setUploadError('Could not decode that image file.');
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  const handleCopyText = async () => {
    try {
      await navigator.clipboard.writeText(fullTranscript);
      setCopiedText(true);
      window.setTimeout(() => setCopiedText(false), 1800);
    } catch {
      // Clipboard blocked fallback
    }
  };

  const handleDownloadJson = () => {
    if (!ocrResult) return;
    const payload = {
      engine: 'ocr-without-neural-nets (pure TypeScript client port)',
      image: { width: ocrResult.width, height: ocrResult.height, polarity: ocrResult.polarity, otsuThreshold: ocrResult.threshold },
      minSimilarity,
      lines: visibleLines.map((l) => ({
        box: l.box,
        text: l.text,
        similarity: Number(l.similarity.toFixed(4)),
      })),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'ocr-result.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  // Render cropped line mask canvas for segmentation view
  const lineMaskRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const c = lineMaskRef.current;
    if (!c || !activeLine) return;
    c.width = activeLine.maskWidth;
    c.height = activeLine.maskHeight;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(activeLine.maskWidth, activeLine.maskHeight);
    for (let i = 0; i < activeLine.mask.length; i++) {
      const fg = activeLine.mask[i] === 1;
      img.data[i * 4] = fg ? 15 : 248;
      img.data[i * 4 + 1] = fg ? 23 : 250;
      img.data[i * 4 + 2] = fg ? 42 : 252;
      img.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [activeLine]);

  const maxProj = useMemo(() => {
    if (!activeLine) return 1;
    let mx = 0;
    for (let i = 0; i < activeLine.projection.length; i++) {
      if (activeLine.projection[i] > mx) mx = activeLine.projection[i];
    }
    return mx || 1;
  }, [activeLine]);

  return (
    <div className="space-y-0">
      {/* Main Interactive OCR Workbench */}
      <div className="grid grid-cols-1 lg:grid-cols-[1.25fr_0.95fr] gap-8 items-start">
        {/* Left Zone: Sample Controls + Annotated Image Canvas */}
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg">
              {OCR_SAMPLES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => {
                    setSampleId(s.id);
                    setSelectedLineIdx(0);
                    setSelectedCharIdx(0);
                  }}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    sampleId === s.id
                      ? 'bg-white text-[#0F172A] shadow-xs'
                      : 'text-[#475569] hover:text-[#0F172A]'
                  }`}
                >
                  {s.label}
                </button>
              ))}
              <button
                type="button"
                onClick={() => {
                  setSampleId('custom');
                  setSelectedLineIdx(0);
                  setSelectedCharIdx(0);
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  sampleId === 'custom'
                    ? 'bg-white text-[#0F172A] shadow-xs'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                Custom
              </button>
            </div>

            <div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                onChange={handleUpload}
                className="sr-only"
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#334155] bg-white border border-[#CBD5E1] rounded-md hover:bg-[#F1F5F9] transition-colors whitespace-nowrap shrink-0"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload Image
              </button>
            </div>
          </div>

          {uploadError && (
            <div className="text-xs text-[#B45309] bg-[#FEF3C7]/60 border border-[#FCD34D] rounded-md px-3 py-2">
              {uploadError}
            </div>
          )}

          {/* Custom Text Controls */}
          {sampleId === 'custom' && (
            <div className="bg-white border border-[#E2E8F0] rounded-lg p-4 space-y-3">
              <textarea
                value={customText}
                onChange={(e) => setCustomText(e.target.value)}
                rows={3}
                aria-label="Custom OCR text lines"
                className="w-full rounded-md border border-[#CBD5E1] px-3 py-2 text-sm font-mono text-[#0F172A] focus-visible:outline-[#1D4ED8] bg-[#F8FAFC]"
                placeholder="Type up to 6 lines of printed text..."
              />
              <div className="flex flex-wrap items-center justify-between gap-4 text-xs text-[#334155]">
                <div className="flex items-center gap-2">
                  <span className="text-[#64748B]">Font</span>
                  <div className="flex items-center gap-1 p-0.5 bg-[#E2E8F0]/60 rounded-md">
                    {(['sans', 'mono', 'serif'] as const).map((f) => (
                      <button
                        key={f}
                        type="button"
                        onClick={() => setCustomFont(f)}
                        className={`px-2 py-1 text-[11px] font-medium rounded-sm capitalize ${
                          customFont === f ? 'bg-white text-[#0F172A] shadow-xs' : 'text-[#475569]'
                        }`}
                      >
                        {f}
                      </button>
                    ))}
                  </div>
                </div>
                <label className="inline-flex items-center gap-2 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={customDarkBg}
                    onChange={(e) => setCustomDarkBg(e.target.checked)}
                    className="w-3.5 h-3.5 rounded accent-[#1D4ED8]"
                  />
                  Light on dark
                </label>
                <label className="inline-flex items-center gap-2">
                  <span className="text-[#64748B]">Grain</span>
                  <input
                    type="range"
                    min={0}
                    max={28}
                    value={customNoise}
                    onChange={(e) => setCustomNoise(Number(e.target.value))}
                    className="w-20 accent-[#1D4ED8]"
                  />
                  <span className="font-mono tabular-nums w-5 text-right">{customNoise}</span>
                </label>
              </div>
            </div>
          )}

          {/* Annotated Image Viewport */}
          <div className="relative bg-white border border-[#E2E8F0] rounded-lg p-3 overflow-hidden">
            {!model ? (
              <div className="h-[240px] flex items-center justify-center text-xs text-[#64748B]">
                Rendering font prototypes and solving ridge regression...
              </div>
            ) : (
              <div className="relative w-full">
                <canvas
                  ref={previewCanvasRef}
                  className="w-full h-auto block rounded-sm border border-[#E2E8F0]"
                />
                {ocrResult && (
                  <svg
                    viewBox={`0 0 ${ocrResult.width} ${ocrResult.height}`}
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  >
                    {ocrResult.lines.map((line, idx) => {
                      const [x0, y0, x1, y1] = line.box;
                      const passes = line.similarity >= minSimilarity;
                      const isSel = activeLine?.id === line.id;
                      const stroke = isSel ? '#1D4ED8' : passes ? '#059669' : '#94A3B8';
                      return (
                        <g
                          key={line.id}
                          className="pointer-events-auto cursor-pointer"
                          onClick={() => {
                            setSelectedLineIdx(idx);
                            setSelectedCharIdx(0);
                          }}
                        >
                          <rect
                            x={x0 - 2}
                            y={y0 - 2}
                            width={x1 - x0 + 4}
                            height={y1 - y0 + 4}
                            fill={isSel ? 'rgba(29, 78, 216, 0.10)' : 'transparent'}
                            stroke={stroke}
                            strokeWidth={isSel ? 2.2 : 1.4}
                            strokeDasharray={passes ? undefined : '4 3'}
                            rx={2}
                          />
                          <rect
                            x={x0 - 2}
                            y={Math.max(0, y0 - 15)}
                            width={22}
                            height={13}
                            fill={stroke}
                            rx={2}
                          />
                          <text
                            x={x0 + 9}
                            y={Math.max(9.5, y0 - 5.5)}
                            textAnchor="middle"
                            fontSize="9"
                            fontFamily="IBM Plex Mono, monospace"
                            fill="#FFFFFF"
                          >
                            L{idx + 1}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )}
              </div>
            )}
          </div>

          {ocrResult && (
            <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs font-mono tabular-nums text-[#64748B]">
              <span>
                {ocrResult.width}×{ocrResult.height} px · Otsu T={ocrResult.threshold} · {ocrResult.polarity}
              </span>
              <span>
                {ocrResult.alphabetSize} classes · {ocrResult.numPrototypes} prototypes · ridge fit {ocrResult.trainMs.toFixed(0)} ms · infer {ocrResult.inferMs.toFixed(1)} ms
              </span>
            </div>
          )}
        </div>

        {/* Right Zone: Transcribed Output & Similarity Filter */}
        <div className="bg-white border border-[#E2E8F0] rounded-lg p-5 flex flex-col gap-5">
          <div className="flex items-center justify-between gap-3">
            <div>
              <div className="text-sm font-medium text-[#0F172A]">
                Recognized Text
              </div>
              <div className="text-xs text-[#64748B] mt-0.5 tabular-nums">
                {ocrResult
                  ? `${visibleLines.length} of ${ocrResult.lines.length} lines above threshold`
                  : 'Initializing model...'}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleDownloadJson}
                disabled={!ocrResult}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#334155] bg-white border border-[#CBD5E1] rounded-md hover:bg-[#F1F5F9] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5" />
                JSON
              </button>
              <button
                type="button"
                onClick={handleCopyText}
                disabled={!fullTranscript}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium text-[#1D4ED8] bg-[#EFF6FF] rounded-md hover:bg-[#DBEAFE] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
              >
                {copiedText ? (
                  <>
                    <Check className="w-3.5 h-3.5" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy
                  </>
                )}
              </button>
            </div>
          </div>

          <pre className="min-h-[84px] max-h-[160px] overflow-auto p-3.5 rounded-md bg-[#F8FAFC] border border-[#E2E8F0] text-sm font-mono text-[#0F172A] leading-relaxed whitespace-pre-wrap">
            {fullTranscript || (model ? '(No lines above similarity threshold)' : 'Preparing ridge regression model...')}
          </pre>

          <label className="flex items-center justify-between gap-4 text-xs text-[#334155]">
            <span className="whitespace-nowrap shrink-0 font-medium">
              Similarity filter
            </span>
            <input
              type="range"
              min={0}
              max={0.9}
              step={0.05}
              value={minSimilarity}
              onChange={(e) => setMinSimilarity(parseFloat(e.target.value))}
              className="flex-1 accent-[#1D4ED8] h-1.5"
            />
            <span className="font-mono tabular-nums text-[#0F172A] w-10 text-right">
              {minSimilarity.toFixed(2)}
            </span>
          </label>

          {/* Detected Lines List */}
          <div className="pt-3 border-t border-[#E2E8F0] flex flex-col gap-1.5 max-h-[240px] overflow-y-auto">
            {ocrResult?.lines.map((line, idx) => {
              const passes = line.similarity >= minSimilarity;
              const isSel = activeLine?.id === line.id;
              return (
                <button
                  key={line.id}
                  type="button"
                  onClick={() => {
                    setSelectedLineIdx(idx);
                    setSelectedCharIdx(0);
                  }}
                  className={`w-full text-left px-3 py-2 rounded-md border transition-colors ${
                    isSel
                      ? 'bg-[#EFF6FF]/60 border-[#1D4ED8]'
                      : 'bg-white border-[#E2E8F0] hover:border-[#94A3B8]'
                  } ${passes ? '' : 'opacity-50'}`}
                >
                  <div className="flex items-center justify-between gap-3 text-xs">
                    <span className="font-mono text-[#0F172A] font-medium truncate">
                      L{idx + 1} · {line.text}
                    </span>
                    <span className="font-mono tabular-nums text-[#64748B] shrink-0">
                      {line.similarity.toFixed(2)}
                    </span>
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-[#64748B] mt-0.5">
                    [{line.box.join(', ')}] · {line.chars.length} glyphs
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Pipeline & Feature Inspector Section */}
      <section id="pipeline" className="py-14 mt-10 border-t border-[#E2E8F0]">
        <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
          <div>
            <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
              OCR Pipeline Inspector
            </h2>
            <p className="text-sm text-[#475569] mt-1 max-w-2xl">
              Click any detected line above and any character span below to inspect its real projection valleys,
              DP decoding path, and 388-dimensional <code className="font-mono text-[13px] text-[#0F172A]">glyph.py</code> feature vector.
            </p>
          </div>
          {activeLine && (
            <div className="text-xs font-mono tabular-nums text-[#64748B] whitespace-nowrap shrink-0">
              Line L{selectedLineIdx + 1} · {activeLine.maskWidth}×{activeLine.maskHeight} px · {activeLine.chars.length} chars
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg w-fit mb-6">
          <button
            type="button"
            onClick={() => setInspectTab('segment')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              inspectTab === 'segment' ? 'bg-white text-[#0F172A] shadow-xs' : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            01. Segmentation Graph
          </button>
          <button
            type="button"
            onClick={() => setInspectTab('features')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              inspectTab === 'features' ? 'bg-white text-[#0F172A] shadow-xs' : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            02. Glyph Features (388-D)
          </button>
          <button
            type="button"
            onClick={() => setInspectTab('benchmark')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              inspectTab === 'benchmark' ? 'bg-white text-[#0F172A] shadow-xs' : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            03. Architecture &amp; Benchmarks
          </button>
        </div>

        {/* Tab 1: Segmentation Graph */}
        {inspectTab === 'segment' && activeLine && (
          <div className="bg-white border border-[#E2E8F0] rounded-lg p-5 space-y-4">
            <div className="overflow-x-auto">
              <div className="min-w-[540px] relative">
                <canvas
                  ref={lineMaskRef}
                  style={{ imageRendering: 'pixelated' }}
                  className="w-full h-24 block rounded-xs border border-[#E2E8F0] bg-[#F8FAFC]"
                />
                <svg
                  viewBox={`0 0 ${activeLine.maskWidth} ${activeLine.maskHeight}`}
                  preserveAspectRatio="none"
                  className="absolute inset-0 w-full h-full"
                >
                  {/* Candidate valley split cuts */}
                  {activeLine.candidateCuts.map((x, i) => (
                    <line
                      key={i}
                      x1={x}
                      y1={0}
                      x2={x}
                      y2={activeLine.maskHeight}
                      stroke="#B45309"
                      strokeWidth="0.6"
                      strokeDasharray="2 2"
                      strokeOpacity="0.65"
                    />
                  ))}
                  {/* Winning DP span boxes */}
                  {activeLine.chars.map((ch, idx) => {
                    const isSel = activeChar === ch;
                    return (
                      <rect
                        key={idx}
                        x={ch.x0}
                        y={ch.y0}
                        width={Math.max(1, ch.x1 - ch.x0)}
                        height={Math.max(1, ch.y1 - ch.y0)}
                        fill={isSel ? 'rgba(29, 78, 216, 0.16)' : 'transparent'}
                        stroke={isSel ? '#1D4ED8' : '#059669'}
                        strokeWidth={isSel ? 1.2 : 0.6}
                        className="cursor-pointer"
                        onClick={() => setSelectedCharIdx(idx)}
                      />
                    );
                  })}
                </svg>
              </div>
            </div>

            {/* Vertical projection histogram */}
            <div className="overflow-x-auto">
              <svg
                viewBox={`0 0 ${activeLine.maskWidth} 48`}
                preserveAspectRatio="none"
                className="w-full min-w-[540px] h-14 bg-[#F8FAFC] border border-[#E2E8F0] rounded-xs block"
              >
                {Array.from(activeLine.projection, (p, x) => {
                  const h = (p / maxProj) * 44;
                  return (
                    <rect
                      key={x}
                      x={x}
                      y={46 - h}
                      width={1}
                      height={h}
                      fill="#64748B"
                      fillOpacity={0.55}
                    />
                  );
                })}
                {activeLine.candidateCuts.map((x, i) => (
                  <line key={i} x1={x} y1={0} x2={x} y2={48} stroke="#B45309" strokeWidth="0.7" />
                ))}
              </svg>
            </div>

            {/* Clickable decoded character strip */}
            <div className="flex flex-wrap gap-1 pt-2 border-t border-[#E2E8F0]">
              {activeLine.chars.map((ch, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => {
                    setSelectedCharIdx(idx);
                    setInspectTab('features');
                  }}
                  className={`px-2 py-1 text-xs font-mono rounded-sm border transition-colors ${
                    activeChar === ch
                      ? 'bg-[#1D4ED8] text-white border-[#1D4ED8]'
                      : 'bg-white text-[#0F172A] border-[#E2E8F0] hover:border-[#94A3B8]'
                  } ${ch.isSpaceBefore ? 'ml-3' : ''}`}
                  title={`sim ${ch.sim.toFixed(2)} · click to inspect features`}
                >
                  {ch.char}
                </button>
              ))}
            </div>

            <div className="text-xs text-[#64748B]">
              Amber dashed lines show proposed valley cuts (<code className="font-mono text-[#0F172A]">bridges + 0.18·(p[x]+p[x+1])</code>).
              Green/blue boxes show the optimal DP character path. Click any glyph button to inspect its 388-D feature maps.
            </div>
          </div>
        )}

        {/* Tab 2: 388-D Glyph Feature Maps */}
        {inspectTab === 'features' && activeChar && (
          <div className="bg-white border border-[#E2E8F0] rounded-lg p-5">
            <div className="grid grid-cols-1 lg:grid-cols-[200px_1fr_280px] gap-8 items-start">
              {/* 30x30 normalized tile + 10x10 density */}
              <div className="grid grid-cols-2 lg:grid-cols-1 gap-4">
                <div>
                  <SmallGridCanvas data={activeChar.feature.tile} gridSize={TILE_SIZE} ramp="dark" />
                  <div className="text-xs font-medium text-[#0F172A] mt-2">
                    30×30 Normalized Tile
                  </div>
                  <div className="text-[11px] font-mono text-[#64748B]">
                    Glyph &apos;{activeChar.char}&apos; · sim {activeChar.sim.toFixed(3)}
                  </div>
                </div>
                <div>
                  <SmallGridCanvas data={activeChar.feature.densityMap} gridSize={DENSITY_GRID} ramp="amber" />
                  <div className="text-xs font-medium text-[#0F172A] mt-2">
                    10×10 Ink Density
                  </div>
                  <div className="text-[11px] font-mono text-[#64748B]">
                    100 dims · weight 0.47497
                  </div>
                </div>
              </div>

              {/* 8 Directional Sobel Edge Grids (6x6) */}
              <div>
                <div className="text-xs font-medium text-[#0F172A] mb-3">
                  8-Direction Sobel Edge Maps (6×6 × 8 = 288 dims · weight 0.88)
                </div>
                <div className="grid grid-cols-4 gap-3">
                  {EDGE_DIRS.map((d, i) => (
                    <div key={d.label}>
                      <SmallGridCanvas data={activeChar.feature.edgeMaps[i]} gridSize={GLYPH_GRID} ramp="cobalt" />
                      <div className="flex items-center justify-between text-[11px] font-mono text-[#64748B] mt-1">
                        <span>{d.arrow}</span>
                        <span>{d.label}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Top-5 Candidates */}
              <div>
                <div className="text-xs font-medium text-[#0F172A] mb-3">
                  Top-5 Candidates (Prototype + Ridge − Geom)
                </div>
                <div className="divide-y divide-[#E2E8F0] border border-[#E2E8F0] rounded-md text-xs font-mono tabular-nums">
                  {activeChar.top5.map((cand, i) => (
                    <div
                      key={cand.char}
                      className={`px-3 py-2 flex items-center justify-between gap-2 ${
                        i === 0 ? 'bg-[#EFF6FF]/60 text-[#1D4ED8] font-semibold' : 'text-[#334155]'
                      }`}
                    >
                      <span className="text-sm">{cand.char}</span>
                      <span className="text-[11px] text-[#64748B] font-normal">
                        sim {cand.sim.toFixed(2)} · lin {cand.linear.toFixed(2)}
                      </span>
                      <span>{cand.score.toFixed(3)}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Tab 3: Architecture & OpenOCRv2-Eval Benchmarks */}
        {inspectTab === 'benchmark' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-hidden">
              <div className="px-4 py-3 border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs font-medium text-[#0F172A]">
                797-Line Classical CV Architecture
              </div>
              <table className="w-full text-left border-collapse text-xs">
                <tbody className="divide-y divide-[#E2E8F0]">
                  {PIPELINE_STEPS.map((s) => (
                    <tr key={s.file}>
                      <td className="py-3 px-4 font-mono text-[#1D4ED8] whitespace-nowrap align-top">
                        {s.file}
                      </td>
                      <td className="py-3 px-4">
                        <div className="font-medium text-[#0F172A]">{s.stage}</div>
                        <div className="text-[#475569] mt-0.5 leading-relaxed">{s.detail}</div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-hidden flex flex-col">
              <div className="px-4 py-3 border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs font-medium text-[#0F172A]">
                OpenOCRv2-Eval (9,143 inputs · native Python repo results)
              </div>
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[#64748B]">
                    <th className="py-2.5 px-4 font-medium">Benchmark</th>
                    <th className="py-2.5 px-4 font-medium text-right">No-NN OCR</th>
                    <th className="py-2.5 px-4 font-medium text-right">Tesseract</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0] tabular-nums font-mono">
                  {BENCHMARK_ROWS.map((row) => (
                    <tr key={row.dataset}>
                      <td className="py-3 px-4 font-sans text-[#0F172A]">{row.dataset}</td>
                      <td
                        className={`py-3 px-4 text-right ${
                          row.win ? 'text-[#1D4ED8] font-semibold' : 'text-[#334155]'
                        }`}
                      >
                        {row.ours}
                      </td>
                      <td className="py-3 px-4 text-right text-[#475569]">{row.tesseract}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="p-4 text-xs text-[#64748B] leading-relaxed border-t border-[#E2E8F0] mt-auto">
                The native Python model beat Tesseract on <strong className="text-[#0F172A]">16 of 35 tasks</strong> (including ICDAR 2013: 33.07 vs 11.90) using 269,624 synthetic font glyphs with no neural networks, gradient descent, or language models. This browser demo runs the same classical pipeline trained live on your browser&apos;s Latin fonts.
              </div>
            </div>
          </div>
        )}
      </section>

      <OcrCodeView />
    </div>
  );
};
