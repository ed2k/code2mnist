import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

type TabKey = 'walkthrough' | 'summary' | 'parity';

interface StageSpec {
  step: string;
  file: string;
  title: string;
  formula: string;
  summary: string;
  why: string;
  code: string;
}

const OCR_STAGES: StageSpec[] = [
  {
    step: '01',
    file: 'detect.py',
    title: 'Otsu Binarization & Line Grouping',
    formula: 'σ²(t) = wB · wF · (mB − mF)²',
    summary:
      'Converts RGB pixels to luminance, finds the global threshold that best separates ink from background, detects text polarity automatically, and groups 8-connected components into horizontal reading lines.',
    why:
      'Checking whether dark pixels exceed 52% of the image handles both dark-on-light documents and light-on-dark signs with zero hardcoded thresholds. The sweep-line row grouper assigns tiny dots (i, j, periods) back to their parent baseline.',
    code: `// Luminance -> Otsu threshold -> auto polarity
gray[i] = Math.round(0.299*R + 0.587*G + 0.114*B);
const threshold = computeOtsuThreshold(gray);
const isLightOnDark = darkCount > gray.length * 0.52;

// 8-connected BFS + sweep-line line assignment cost
const cost = (
  Math.abs(g.midY - cy) +
  0.22 * Math.max(0, gapX) +
  0.14 * Math.abs(g.medH - b.h)
) / m;`,
  },
  {
    step: '02',
    file: 'crop.py',
    title: 'Line Mask Extraction & Geometry',
    formula: 'mask[y, x] ∈ {0, 1}',
    summary:
      'Slices each detected line bounding box out of the global foreground mask so segmentation and feature extraction operate strictly on tight, polarity-normalized ink strips.',
    why:
      'Isolating each line fixes local height h for all downstream thresholds (minimum cut spacing, max glyph width, word-gap estimation). In the native Python repo, crop.py also runs skew straightening and italic shear removal.',
    code: `// Polarity-normalized cropped binary strip
mask[i] = isLightOnDark
  ? (gray[i] > threshold ? 1 : 0)
  : (gray[i] <= threshold ? 1 : 0);

// Tight foreground crop for any candidate span [l, r)
const sub = cropSubMask(mask, w, l, 0, r, h);`,
  },
  {
    step: '03',
    file: 'glyph.py',
    title: '388-D Handcrafted Feature Vector',
    formula: '√(0.88² + 0.47497²) = 1.00000',
    summary:
      'Normalizes each glyph into a 30×30 tile, applies a 5×5 Gaussian blur (σ = 0.82), extracts 8 half-wave rectified Sobel edge maps (6×6×8 = 288 dims), and appends a 10×10 ink density map (100 dims).',
    why:
      'Power-damping the resize preserves thin characters like "i" or "1" without collapsing them into wide blobs. Square-rooting gradient energy compresses heavy strokes so topology matters more than line thickness.',
    code: `// Aspect-preserving resize into 30x30 tile
a = round(24 * Math.min(1, w / (0.60 * h)) ** 0.65);
b = round(24 * Math.min(1, (1.13 * h) / w) ** 0.65);

// 8 signed edge axes from 3x3 Sobel gradients
p = (dx + dy) * 0.707107;
q = (dx - dy) * 0.707107;
dirs = [+dx, -dx, +dy, -dy, +p, -p, +q, -q];

// Unit-normalized weighted concatenation (288 + 100 = 388)
vec = concat(0.88 * unit(sqrt(pool6x6(dirs))),
             0.47497 * unit(pool10x10(tile)));`,
  },
  {
    step: '04',
    file: 'train.py',
    title: 'Multi-Font Prototypes & Ridge Solver',
    formula: '(XᵀX + 1.4I) · W = XᵀY',
    summary:
      'Renders 78 ASCII characters across 5 browser font styles (Sans, Sans Bold, Mono, Serif, System) plus thin/thick threshold variants, stores 390 unit prototypes, and solves exact Ridge Regression via Cholesky decomposition.',
    why:
      'Closed-form linear algebra trains the entire classifier in milliseconds inside the browser with zero epochs, zero learning rates, and zero neural networks. Median [w/h, h/cap, bottom/cap] supplies geometry priors.',
    code: `// Accumulate Gram matrix G = X^T X and RHS R = X^T Y
gram[r][col] += (vec[r] * weight) * vec[col];
rhs[r][cls]  += (vec[r] * weight);

// Exact symmetric positive-definite solve (lambda = 1.4)
const L = cholesky(gram + 1.4 * I);
const W = backSolve(L, rhs); // shape: 388 x 78`,
  },
  {
    step: '05',
    file: 'read.py',
    title: 'Valley Cuts & DP Path Decoding',
    formula: 'dp[j] = max(dp[i] + score − 0.90 − penalty)',
    summary:
      'Proposes split points where horizontal ink bridges and column density dip together, evaluates spans merging 1–4 adjacent pieces, and uses dynamic programming to find the globally highest-scoring character sequence.',
    why:
      'Touching letters like "rn" vs "m" are resolved jointly by scoring both hypotheses in the same graph. A fixed per-character cost (−0.90) prevents over-splitting wide letters into narrow fragments.',
    code: `// Bridge count + column density valley heuristic
bridges[x] = sum_y(mask[y, x] & mask[y, x + 1]);
valley[x]  = bridges[x] + 0.18 * (proj[x] + proj[x + 1]);

// Edge score: prototype cosine + ridge bonus - geometry penalty
s = maxCosSim + 0.095 * clamp(lin, -0.1, 0.75) - gPen;

// Dynamic programming optimal character path
v = dp[e.i] + e.bestScore - 0.90 - e.penalty;
if (v > dp[e.j]) { dp[e.j] = v; prevEdge[e.j] = ei; }`,
  },
  {
    step: '06',
    file: 'ocr.py',
    title: 'Adaptive Spaces & Score Calibration',
    formula: 'sim = clamp((meanSim − 0.52) / 0.42, 0, 1)',
    summary:
      'Estimates word spaces from the 30th-percentile inter-character gap of the decoded line and normalizes raw mean cosine similarity into a 0–1 filterable confidence score.',
    why:
      'Using the line’s own spacing distribution adapts cleanly across tight condensed headlines and wide monospace text. In the native repo, ocr.py also retries uncertain lines with unsharp masking.',
    code: `// Adaptive word-gap threshold per line
baseGap = sortedGaps[floor(sortedGaps.length * 0.30)];
spaceTh = Math.max(4, 0.28*h, Math.min(0.45*h, 1.85*baseGap + 0.05*h));

// Calibrated 0..1 line confidence for threshold filtering
similarity = clamp((meanSim - 0.52) / 0.42, 0, 1);`,
  },
];

const PARITY_ROWS = [
  {
    component: 'Threshold & Polarity',
    upstream: 'Otsu + adaptive local fallback',
    browser: 'Global Otsu + 52% dark-area polarity test',
  },
  {
    component: 'Skew & Shear Correction',
    upstream: '_straighten() angle deskew & unstick() shear',
    browser: 'Simplified (direct tight crop mask)',
  },
  {
    component: 'Glyph Descriptor (glyph.py)',
    upstream: '30×30 tile, σ=0.82 blur, 6×6×8 Sobel + 10×10 density',
    browser: 'Exact 388-D unit-norm match (0.88 / 0.47497)',
  },
  {
    component: 'Training Set (train.py)',
    upstream: '269,624 synthetic glyphs (latin.npz 2.4 MB, han.npz 49.7 MB)',
    browser: 'Live 5-font ASCII render + thin/thick augmentations',
  },
  {
    component: 'Segmentation & Decoding',
    upstream: 'Valley cuts + 1..4 span graph + DP + geometry priors',
    browser: 'Exact valley heuristic, Cholesky Ridge & DP path',
  },
  {
    component: 'Retry Pass (ocr.py)',
    upstream: 'refine(): bicubic upscale + unsharp mask (1.58·src − 0.58·blur)',
    browser: 'Omitted for fast single-pass browser interactivity',
  },
];

export const OcrCodeView: React.FC = () => {
  const [tab, setTab] = useState<TabKey>('walkthrough');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1600);
    } catch {
      // Clipboard blocked fallback
    }
  };

  return (
    <section id="how-it-works" className="py-14 border-t border-[#E2E8F0]">
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 mb-6">
        <div>
          <h2 className="text-2xl md:text-[28px] font-semibold tracking-tight text-[#0F172A]">
            How It Works
          </h2>
          <p className="text-sm text-[#475569] mt-1 max-w-2xl">
            Step-by-step code explanation of the classical computer-vision pipeline from{' '}
            <a
              href="https://github.com/YesianRohn/ocr-without-neural-nets"
              target="_blank"
              rel="noreferrer"
              className="text-[#1D4ED8] hover:underline underline-offset-2"
            >
              YesianRohn/ocr-without-neural-nets
            </a>
            —every stage runs purely on pixels, linear algebra, and dynamic programming.
          </p>
        </div>

        <div className="flex items-center gap-1 p-1 bg-[#E2E8F0]/60 rounded-lg w-fit shrink-0">
          <button
            type="button"
            onClick={() => setTab('walkthrough')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'walkthrough'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Walkthrough
          </button>
          <button
            type="button"
            onClick={() => setTab('summary')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'summary'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Summary Table
          </button>
          <button
            type="button"
            onClick={() => setTab('parity')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              tab === 'parity'
                ? 'bg-white text-[#0F172A] shadow-xs'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            Repo vs Port
          </button>
        </div>
      </div>

      {tab === 'walkthrough' && (
        <div className="flex flex-col gap-5">
          {OCR_STAGES.map((stage) => (
            <article
              key={stage.step}
              className="bg-white border border-[#E2E8F0] rounded-lg overflow-hidden grid grid-cols-1 lg:grid-cols-[1fr_1.05fr]"
            >
              {/* Explanation side */}
              <div className="p-5 flex flex-col justify-between gap-4">
                <div>
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs font-mono mb-2">
                    <span className="text-[#64748B] tabular-nums">{stage.step}</span>
                    <span aria-hidden="true" className="text-[#CBD5E1]">·</span>
                    <span className="text-[#1D4ED8] font-medium">{stage.file}</span>
                    <span aria-hidden="true" className="text-[#CBD5E1]">·</span>
                    <span className="text-[#0F172A]">{stage.formula}</span>
                  </div>
                  <h3 className="text-base font-semibold text-[#0F172A]">
                    {stage.title}
                  </h3>
                  <p className="text-xs text-[#475569] leading-relaxed mt-2">
                    {stage.summary}
                  </p>
                </div>

                <div className="pt-3 border-t border-[#E2E8F0] text-xs text-[#334155] leading-relaxed">
                  <span className="font-medium text-[#0F172A]">Why it works: </span>
                  {stage.why}
                </div>
              </div>

              {/* Code side */}
              <div className="bg-[#0F172A] text-[#F8FAFC] border-t lg:border-t-0 lg:border-l border-[#1E293B] flex flex-col">
                <div className="flex items-center justify-between gap-3 px-4 py-2 border-b border-[#1E293B] text-[11px] font-mono text-[#94A3B8]">
                  <span>{stage.file} · core logic</span>
                  <button
                    type="button"
                    onClick={() => handleCopy(stage.code, stage.step)}
                    className="inline-flex items-center gap-1 text-[#CBD5E1] hover:text-white transition-colors whitespace-nowrap shrink-0"
                  >
                    {copiedId === stage.step ? (
                      <>
                        <Check className="w-3 h-3" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        Copy
                      </>
                    )}
                  </button>
                </div>
                <pre className="p-4 text-[11.5px] font-mono leading-relaxed overflow-x-auto text-[#E2E8F0]">
                  <code>{stage.code}</code>
                </pre>
              </div>
            </article>
          ))}
        </div>
      )}

      {tab === 'summary' && (
        <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[700px]">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs font-medium text-[#475569]">
                <th className="py-3 px-4 w-[20%]">Stage / File</th>
                <th className="py-3 px-4 w-[28%]">Key Formula / Constant</th>
                <th className="py-3 px-4">How It Works</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] text-xs">
              {OCR_STAGES.map((stage) => (
                <tr key={stage.step} className="hover:bg-[#F8FAFC]/60">
                  <td className="py-3 px-4 align-top">
                    <div className="font-mono text-[#1D4ED8] font-medium">{stage.file}</div>
                    <div className="text-[#475569] mt-0.5">{stage.title}</div>
                  </td>
                  <td className="py-3 px-4 font-mono text-[#0F172A] align-top">
                    {stage.formula}
                  </td>
                  <td className="py-3 px-4 text-[#475569] leading-relaxed align-top">
                    {stage.summary}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === 'parity' && (
        <div className="bg-white border border-[#E2E8F0] rounded-lg overflow-x-auto">
          <table className="w-full text-left border-collapse min-w-[680px]">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-xs font-medium text-[#475569]">
                <th className="py-3 px-4 w-[24%]">Component</th>
                <th className="py-3 px-4 w-[38%]">Upstream Python Repo</th>
                <th className="py-3 px-4">Browser TypeScript Demo</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] text-xs">
              {PARITY_ROWS.map((row) => (
                <tr key={row.component} className="hover:bg-[#F8FAFC]/60">
                  <td className="py-3 px-4 font-medium text-[#0F172A]">
                    {row.component}
                  </td>
                  <td className="py-3 px-4 text-[#475569] leading-relaxed">
                    {row.upstream}
                  </td>
                  <td className="py-3 px-4 text-[#334155] leading-relaxed">
                    {row.browser}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
