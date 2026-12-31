/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useMemo, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import {
  computeFtlcPipeline,
  NUM_CLASSES,
  STANDALONE_JOINTSPIN_JS,
  STANDALONE_STROKE_JS,
} from './lib/ftlcModels';
import {
  computeLettersPipeline,
  NUM_LETTERS,
  STANDALONE_LETTERS_JS,
  TEMPLATE_META,
} from './lib/lettersModel';
import { DIGIT_PRESETS, normalizeMnist, rotate90CW } from './lib/digitPresets';
import { LETTER_PRESETS } from './lib/letterPresets';
import { DrawingCanvas } from './components/DrawingCanvas';
import { PipelineExplorer } from './components/PipelineExplorer';
import { WeightMatrixView } from './components/WeightMatrixView';
import { CodeComparison } from './components/CodeComparison';
import { LettersExplorer } from './components/LettersExplorer';
import { LettersWeightView } from './components/LettersWeightView';
import { LettersCodeView } from './components/LettersCodeView';
import { OcrDemo } from './components/OcrDemo';

type AppMode = 'ocr' | 'letters' | 'jointspin' | 'stroke';

export default function App() {
  const [mode, setMode] = useState<AppMode>('ocr');
  const [rawGrid, setRawGrid] = useState<Float64Array>(
    () => new Float64Array(LETTER_PRESETS[7].grid) // 'H'
  );
  const [activePreset, setActivePreset] = useState<number | null>(7);
  const [autoCenter, setAutoCenter] = useState(false);
  const [sortByScore, setSortByScore] = useState(false);
  const [letterViewMode, setLetterViewMode] = useState<'top10' | 'all26'>('top10');
  const [headerCopied, setHeaderCopied] = useState(false);

  const isLetters = mode === 'letters';
  const isOcr = mode === 'ocr';

  const modelInput = useMemo(
    () => (autoCenter ? normalizeMnist(rawGrid) : rawGrid),
    [rawGrid, autoCenter]
  );

  const digitPipeline = useMemo(
    () => computeFtlcPipeline(modelInput, mode === 'stroke' ? 'stroke' : 'jointspin'),
    [modelInput, mode]
  );

  const lettersPipeline = useMemo(
    () => computeLettersPipeline(modelInput),
    [modelInput]
  );

  const handleSwitchMode = (nextMode: AppMode) => {
    const switchingCategory =
      (nextMode === 'letters') !== (mode === 'letters');
    setMode(nextMode);
    if (switchingCategory && nextMode !== 'ocr') {
      if (nextMode === 'letters') {
        setRawGrid(new Float64Array(LETTER_PRESETS[7].grid)); // 'H'
        setActivePreset(7);
      } else {
        setRawGrid(new Float64Array(DIGIT_PRESETS[2])); // '2'
        setActivePreset(2);
      }
    }
  };

  const handleCanvasChange = (next: Float64Array) => {
    setRawGrid(next);
    setActivePreset(null);
  };

  const handleSelectPreset = (index: number) => {
    if (isLetters) {
      setRawGrid(new Float64Array(LETTER_PRESETS[index].grid));
    } else {
      setRawGrid(new Float64Array(DIGIT_PRESETS[index]));
    }
    setActivePreset(index);
  };

  const handleApplyCenter = () => {
    setRawGrid(normalizeMnist(rawGrid));
    setActivePreset(null);
  };

  const handleRotate90 = () => {
    setRawGrid(rotate90CW(rawGrid));
    setActivePreset(null);
  };

  const handleCopyJs = async () => {
    const code =
      mode === 'letters'
        ? STANDALONE_LETTERS_JS
        : mode === 'stroke'
        ? STANDALONE_STROKE_JS
        : STANDALONE_JOINTSPIN_JS;
    try {
      await navigator.clipboard.writeText(code);
      setHeaderCopied(true);
      window.setTimeout(() => setHeaderCopied(false), 1800);
    } catch {
      // Clipboard blocked in sandbox fallback
    }
  };

  // Digit scoreboard scaling
  const digitScoreAbsMax = useMemo(() => {
    let mx = 0;
    for (let d = 0; d < NUM_CLASSES; d++) {
      mx = Math.max(mx, Math.abs(digitPipeline.scores[d]));
    }
    return mx || 1;
  }, [digitPipeline.scores]);

  const orderedDigits = useMemo(() => {
    const ids = Array.from({ length: NUM_CLASSES }, (_, i) => i);
    if (sortByScore) {
      ids.sort((a, b) => digitPipeline.scores[b] - digitPipeline.scores[a]);
    }
    return ids;
  }, [sortByScore, digitPipeline.scores]);

  // Letter scoreboard scaling
  const letterScoreAbsMax = useMemo(() => {
    let mx = 0;
    for (let l = 0; l < NUM_LETTERS; l++) {
      mx = Math.max(mx, Math.abs(lettersPipeline.letterBestScore[l]));
    }
    return mx || 1;
  }, [lettersPipeline.letterBestScore]);

  const displayedLetters = useMemo(() => {
    const ids = Array.from({ length: NUM_LETTERS }, (_, i) => i);
    if (letterViewMode === 'top10') {
      return ids
        .sort(
          (a, b) =>
            lettersPipeline.letterBestScore[b] - lettersPipeline.letterBestScore[a]
        )
        .slice(0, 10);
    }
    return ids;
  }, [letterViewMode, lettersPipeline.letterBestScore]);

  const winningTplMeta = TEMPLATE_META[lettersPipeline.winningTemplate];

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A] flex flex-col">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-30 bg-[#F8FAFC]/95 backdrop-blur-xs border-b border-[#E2E8F0]">
        <div className="max-w-[1200px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#playground"
            className="text-lg font-bold tracking-tight text-[#0F172A] whitespace-nowrap shrink-0"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            FTLC Digit Lab
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-[#475569]">
            <a
              href="#playground"
              className="hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
            >
              Playground
            </a>
            <a
              href="#pipeline"
              className="hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
            >
              Pipeline
            </a>
            {isOcr ? (
              <a
                href="#how-it-works"
                className="hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
              >
                How It Works
              </a>
            ) : (
              <>
                <a
                  href="#weights"
                  className="hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
                >
                  Weights
                </a>
                <a
                  href="#code"
                  className="hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
                >
                  Code
                </a>
              </>
            )}
          </nav>

          <div className="flex items-center shrink-0">
            {isOcr ? (
              <a
                href="https://github.com/YesianRohn/ocr-without-neural-nets"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-[#0F172A] rounded-lg hover:bg-[#1E293B] transition-colors whitespace-nowrap shrink-0"
              >
                Source Repo
              </a>
            ) : (
              <button
                type="button"
                onClick={handleCopyJs}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-[#0F172A] rounded-lg hover:bg-[#1E293B] transition-colors whitespace-nowrap shrink-0"
              >
                {headerCopied ? (
                  <>
                    <Check className="w-3.5 h-3.5" />
                    Copied JS
                  </>
                ) : (
                  <>
                    <Copy className="w-3.5 h-3.5" />
                    Copy JS
                  </>
                )}
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1200px] w-full mx-auto px-6">
        {/* Hero / Interactive Classifier Stage */}
        <section id="playground" className="py-10 md:py-14">
          <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6 mb-10">
            <div className="max-w-2xl">
              <h1 className="text-[clamp(2rem,3.6vw,3.1rem)] font-bold tracking-tight leading-[1.08] text-[#0F172A]">
                {isOcr
                  ? 'OCR Without Neural Nets'
                  : 'Sub-1 KB MNIST & EMNIST Classifiers'}
              </h1>
              <p className="text-[15px] md:text-base text-[#475569] mt-3 leading-relaxed">
                {isOcr ? (
                  <>
                    Pure TypeScript browser demo modeled on{' '}
                    <a
                      href="https://github.com/YesianRohn/ocr-without-neural-nets"
                      target="_blank"
                      rel="noreferrer"
                      className="text-[#1D4ED8] hover:underline underline-offset-2"
                    >
                      YesianRohn/ocr-without-neural-nets
                    </a>
                    . Detects lines, segments characters via valley cuts &amp; dynamic programming, and reads them using 388-D handcrafted features and ridge regression.
                  </>
                ) : isLetters ? (
                  <>
                    Exact browser port of the 650-byte CP850 Python classifier from{' '}
                    <a
                      href="https://650bytes.pages.dev/"
                      target="_blank"
                      rel="noreferrer"
                      className="text-[#1D4ED8] hover:underline underline-offset-2"
                    >
                      650bytes.pages.dev
                    </a>
                    . Draw any uppercase or lowercase letter to inspect complex edge orientations and 41 overflow templates.
                  </>
                ) : (
                  <>
                    Exact browser ports of both{' '}
                    <a
                      href="https://github.com/catethos/ftlc-mnist"
                      target="_blank"
                      rel="noreferrer"
                      className="text-[#1D4ED8] hover:underline underline-offset-2"
                    >
                      catethos/ftlc-mnist
                    </a>{' '}
                    C23 digit classifiers. Draw a digit or click <strong>90°</strong> to compare quarter-turn invariance against the upright model.
                  </>
                )}
              </p>
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-[#64748B] mt-4">
                {isOcr ? (
                  <>
                    <span>Zero neural networks</span>
                    <span aria-hidden="true">·</span>
                    <span>Otsu + CC detection + DP path</span>
                    <span aria-hidden="true">·</span>
                    <span>Live in-browser ridge regression</span>
                  </>
                ) : mode === 'letters' ? (
                  <>
                    <span>650 B Python · 328 CP850 chars</span>
                    <span aria-hidden="true">·</span>
                    <span>89.87% EMNIST Letters (18,692 / 20,800)</span>
                    <span aria-hidden="true">·</span>
                    <span>41 templates → 26 letters</span>
                  </>
                ) : mode === 'jointspin' ? (
                  <>
                    <span>975 B C23 · 278 weight chars</span>
                    <span aria-hidden="true">·</span>
                    <span>96.41% MNIST (0°/90°/180°/270°)</span>
                    <span aria-hidden="true">·</span>
                    <span>128 oriented stroke bins</span>
                  </>
                ) : (
                  <>
                    <span>992 B C23 · 384 weight chars</span>
                    <span aria-hidden="true">·</span>
                    <span>99.12% MNIST (9,912 / 10,000)</span>
                    <span aria-hidden="true">·</span>
                    <span>128 oriented stroke bins</span>
                  </>
                )}
              </div>
            </div>

            {/* 4-Mode Switcher inside workspace */}
            <div className="flex flex-wrap items-center gap-1 p-1 bg-[#E2E8F0]/70 rounded-lg w-fit shrink-0">
              <button
                type="button"
                onClick={() => handleSwitchMode('ocr')}
                className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  mode === 'ocr'
                    ? 'bg-white text-[#0F172A] shadow-xs'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                OCR (No NN)
              </button>
              <button
                type="button"
                onClick={() => handleSwitchMode('letters')}
                className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  mode === 'letters'
                    ? 'bg-white text-[#0F172A] shadow-xs'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                Letters (650 B)
              </button>
              <button
                type="button"
                onClick={() => handleSwitchMode('jointspin')}
                className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  mode === 'jointspin'
                    ? 'bg-white text-[#0F172A] shadow-xs'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                Quarter-Turn (975 B)
              </button>
              <button
                type="button"
                onClick={() => handleSwitchMode('stroke')}
                className={`px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  mode === 'stroke'
                    ? 'bg-white text-[#0F172A] shadow-xs'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                Upright (992 B)
              </button>
            </div>
          </div>

          {isOcr ? (
            <OcrDemo />
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-[416px_1fr] gap-10 lg:gap-12 items-start">
            {/* Left Zone: Interactive 28x28 Canvas */}
            <DrawingCanvas
              grid={rawGrid}
              onChange={handleCanvasChange}
              presetMode={isLetters ? 'letters' : 'digits'}
              activePreset={activePreset}
              onSelectPreset={handleSelectPreset}
              autoCenter={autoCenter}
              onToggleAutoCenter={() => setAutoCenter((v) => !v)}
              onApplyCenter={handleApplyCenter}
              onRotate90={handleRotate90}
              showNormalized={autoCenter}
              displayedGrid={modelInput}
            />

            {/* Right Zone: Live Prediction & Scoreboard */}
            {isLetters ? (
              <div className="flex flex-col gap-6">
                <div className="bg-white border border-[#E2E8F0] rounded-lg p-6">
                  <div className="flex items-start justify-between gap-6">
                    <div>
                      <div className="text-xs text-[#64748B]">
                        Predicted letter · <code className="font-mono">(argmax×16+3)%73%26</code>
                      </div>
                      <div
                        className="text-6xl md:text-7xl font-bold tracking-tight text-[#0F172A] mt-1 tabular-nums leading-none"
                        style={{ fontFamily: 'var(--font-display)' }}
                      >
                        {lettersPipeline.isBlank ? '—' : lettersPipeline.prediction}
                      </div>
                      <div className="text-xs text-[#475569] mt-3 tabular-nums">
                        {lettersPipeline.isBlank ? (
                          'Draw a letter or pick a sample (A–Z) to run inference.'
                        ) : (
                          <>
                            Template{' '}
                            <span className="font-mono text-[#0F172A]">
                              #{winningTplMeta.index}
                            </span>
                            <span aria-hidden="true" className="mx-1.5 text-[#CBD5E1]">·</span>
                            Margin over {lettersPipeline.runnerUpLetter}:{' '}
                            <span className="font-mono text-[#0F172A]">
                              +{(lettersPipeline.margin / 1e20).toFixed(3)} × 10²⁰
                            </span>
                            <span aria-hidden="true" className="mx-1.5 text-[#CBD5E1]">·</span>
                            <span className="font-mono text-[#64748B]">
                              {lettersPipeline.runtimeMs.toFixed(2)} ms
                            </span>
                          </>
                        )}
                      </div>
                    </div>

                    {!lettersPipeline.isBlank && activePreset !== null && (
                      <div className="text-right text-xs shrink-0">
                        <div className="text-[#64748B]">Sample label</div>
                        <div className="font-mono text-sm font-medium text-[#0F172A] mt-0.5">
                          {LETTER_PRESETS[activePreset].letter}
                        </div>
                        <div
                          className={`mt-1 font-medium ${
                            lettersPipeline.prediction === LETTER_PRESETS[activePreset].letter
                              ? 'text-[#059669]'
                              : 'text-[#B45309]'
                          }`}
                        >
                          {lettersPipeline.prediction === LETTER_PRESETS[activePreset].letter
                            ? '✓ Exact match'
                            : '▲ Mismatch'}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Letter Score Bars */}
                  <div className="mt-6 pt-5 border-t border-[#E2E8F0]">
                    <div className="flex items-center justify-between gap-4 mb-4">
                      <div className="text-xs text-[#64748B]">
                        Best template score per letter (<code className="font-mono text-[#0F172A]">× 10²⁰</code>)
                      </div>
                      <div className="flex items-center gap-1 p-0.5 bg-[#E2E8F0]/60 rounded-md shrink-0">
                        <button
                          type="button"
                          onClick={() => setLetterViewMode('top10')}
                          className={`px-2.5 py-1 text-[11px] font-medium rounded-sm transition-colors whitespace-nowrap ${
                            letterViewMode === 'top10'
                              ? 'bg-white text-[#0F172A] shadow-xs'
                              : 'text-[#475569] hover:text-[#0F172A]'
                          }`}
                        >
                          Top 10
                        </button>
                        <button
                          type="button"
                          onClick={() => setLetterViewMode('all26')}
                          className={`px-2.5 py-1 text-[11px] font-medium rounded-sm transition-colors whitespace-nowrap ${
                            letterViewMode === 'all26'
                              ? 'bg-white text-[#0F172A] shadow-xs'
                              : 'text-[#475569] hover:text-[#0F172A]'
                          }`}
                        >
                          All A–Z
                        </button>
                      </div>
                    </div>

                    <div
                      className={
                        letterViewMode === 'all26'
                          ? 'grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1.5'
                          : 'flex flex-col gap-2'
                      }
                    >
                      {displayedLetters.map((idx) => {
                        const ch = String.fromCharCode(65 + idx);
                        const score = lettersPipeline.letterBestScore[idx];
                        const isWinner =
                          !lettersPipeline.isBlank && idx === lettersPipeline.predictionIdx;
                        const pct = Math.max(
                          0,
                          Math.min(100, (Math.abs(score) / letterScoreAbsMax) * 50)
                        );
                        const isNeg = score < 0;

                        return (
                          <div
                            key={idx}
                            className="grid grid-cols-[24px_1fr_76px] items-center gap-2.5 text-xs"
                          >
                            <div
                              className={`font-mono font-medium ${
                                isWinner ? 'text-[#1D4ED8]' : 'text-[#475569]'
                              }`}
                            >
                              {ch}
                            </div>
                            <div className="relative h-4 bg-[#F1F5F9] rounded-xs overflow-hidden">
                              <div className="absolute top-0 bottom-0 left-1/2 w-px bg-[#CBD5E1]" />
                              {!lettersPipeline.isBlank && (
                                <div
                                  className={`absolute top-0.5 bottom-0.5 rounded-[1px] transition-[width,left] duration-150 ${
                                    isWinner
                                      ? 'bg-[#1D4ED8]'
                                      : isNeg
                                      ? 'bg-[#64748B]/65'
                                      : 'bg-[#B45309]/70'
                                  }`}
                                  style={
                                    isNeg
                                      ? { left: `${50 - pct}%`, width: `${pct}%` }
                                      : { left: '50%', width: `${pct}%` }
                                  }
                                />
                              )}
                            </div>
                            <div
                              className={`font-mono tabular-nums text-right ${
                                isWinner
                                  ? 'text-[#1D4ED8] font-semibold'
                                  : 'text-[#475569]'
                              }`}
                            >
                              {lettersPipeline.isBlank
                                ? '0.00'
                                : `${score >= 0 ? '+' : ''}${(score / 1e20).toFixed(2)}`}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* Compact Mathematical Summary */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-6 text-xs text-[#475569] leading-relaxed px-1">
                  <div>
                    <div className="font-medium text-[#0F172A] mb-1">Why 41 templates for 26 letters</div>
                    The modular hash <code className="font-mono text-[#0F172A]">(16t + 3) % 73 % 26</code> maps all 41 templates across A–Z, letting 15 letters store two distinct stroke styles (such as uppercase vs lowercase shapes).
                  </div>
                  <div>
                    <div className="font-medium text-[#0F172A] mb-1">Complex squaring trick</div>
                    Packing <code className="font-mono text-[#0F172A]">z = (y + kx) − ix</code> and computing <code className="font-mono text-[#0F172A]">-z²·iᵗ</code> doubles edge angles so opposite sides of a stroke merge into 4 undirected axes.
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex flex-col gap-6">
                <div className="bg-white border border-[#E2E8F0] rounded-lg p-6">
                  <div className="flex items-start justify-between gap-6">
                    <div>
                      <div className="text-xs text-[#64748B]">
                        Predicted digit · <code className="font-mono">argmax(S)</code>
                        {mode === 'jointspin' && !digitPipeline.isBlank && (
                          <>
                            <span aria-hidden="true" className="mx-1.5 text-[#CBD5E1]">·</span>
                            <span>best pass: {digitPipeline.bestRotationDeg}°</span>
                          </>
                        )}
                      </div>
                      <div
                        className="text-6xl md:text-7xl font-bold tracking-tight text-[#0F172A] mt-1 tabular-nums leading-none"
                        style={{ fontFamily: 'var(--font-display)' }}
                      >
                        {digitPipeline.isBlank ? '—' : digitPipeline.prediction}
                      </div>
                      <div className="text-xs text-[#475569] mt-3 tabular-nums">
                        {digitPipeline.isBlank ? (
                          'Draw a digit or pick a sample (0–9) to run inference.'
                        ) : (
                          <>
                            Margin over #{digitPipeline.runnerUp}:{' '}
                            <span className="font-mono text-[#0F172A]">
                              +{(digitPipeline.margin / 1e10).toFixed(3)} × 10¹⁰
                            </span>
                            <span aria-hidden="true" className="mx-2 text-[#CBD5E1]">
                              ·
                            </span>
                            <span className="font-mono text-[#64748B]">
                              {digitPipeline.runtimeMs.toFixed(2)} ms
                            </span>
                          </>
                        )}
                      </div>
                    </div>

                    {!digitPipeline.isBlank && activePreset !== null && (
                      <div className="text-right text-xs shrink-0">
                        <div className="text-[#64748B]">Sample label</div>
                        <div className="font-mono text-sm font-medium text-[#0F172A] mt-0.5 tabular-nums">
                          {activePreset}
                        </div>
                        <div
                          className={`mt-1 font-medium ${
                            digitPipeline.prediction === activePreset
                              ? 'text-[#059669]'
                              : 'text-[#B45309]'
                          }`}
                        >
                          {digitPipeline.prediction === activePreset
                            ? '✓ Exact match'
                            : '▲ Mismatch'}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* 10-Digit Score Comparison Bars */}
                  <div className="mt-6 pt-5 border-t border-[#E2E8F0]">
                    <div className="flex items-center justify-between gap-4 mb-4">
                      <div className="text-xs text-[#64748B]">
                        Class scores (<code className="font-mono text-[#0F172A]">× 10¹⁰</code>) · highest value wins
                      </div>
                      <div className="flex items-center gap-1 p-0.5 bg-[#E2E8F0]/60 rounded-md shrink-0">
                        <button
                          type="button"
                          onClick={() => setSortByScore(false)}
                          className={`px-2.5 py-1 text-[11px] font-medium rounded-sm transition-colors whitespace-nowrap ${
                            !sortByScore
                              ? 'bg-white text-[#0F172A] shadow-xs'
                              : 'text-[#475569] hover:text-[#0F172A]'
                          }`}
                        >
                          0–9 Order
                        </button>
                        <button
                          type="button"
                          onClick={() => setSortByScore(true)}
                          className={`px-2.5 py-1 text-[11px] font-medium rounded-sm transition-colors whitespace-nowrap ${
                            sortByScore
                              ? 'bg-white text-[#0F172A] shadow-xs'
                              : 'text-[#475569] hover:text-[#0F172A]'
                          }`}
                        >
                          Rank
                        </button>
                      </div>
                    </div>

                    <div className="flex flex-col gap-2">
                      {orderedDigits.map((digit) => {
                        const score = digitPipeline.scores[digit];
                        const isWinner =
                          !digitPipeline.isBlank && digit === digitPipeline.prediction;
                        const pct = Math.max(
                          0,
                          Math.min(100, (Math.abs(score) / digitScoreAbsMax) * 50)
                        );
                        const isNeg = score < 0;

                        return (
                          <div
                            key={digit}
                            className="grid grid-cols-[28px_1fr_92px] items-center gap-3 text-xs"
                          >
                            <div
                              className={`font-mono tabular-nums font-medium ${
                                isWinner ? 'text-[#1D4ED8]' : 'text-[#475569]'
                              }`}
                            >
                              {digit}
                            </div>

                            <div className="relative h-5 bg-[#F1F5F9] rounded-xs overflow-hidden">
                              <div className="absolute top-0 bottom-0 left-1/2 w-px bg-[#CBD5E1]" />
                              {!digitPipeline.isBlank && (
                                <div
                                  className={`absolute top-1 bottom-1 rounded-[1px] transition-[width,left] duration-150 ${
                                    isWinner
                                      ? 'bg-[#1D4ED8]'
                                      : isNeg
                                      ? 'bg-[#64748B]/65'
                                      : 'bg-[#B45309]/70'
                                  }`}
                                  style={
                                    isNeg
                                      ? { left: `${50 - pct}%`, width: `${pct}%` }
                                      : { left: '50%', width: `${pct}%` }
                                  }
                                />
                              )}
                            </div>

                            <div
                              className={`font-mono tabular-nums text-right ${
                                isWinner
                                  ? 'text-[#1D4ED8] font-semibold'
                                  : 'text-[#475569]'
                              }`}
                            >
                              {digitPipeline.isBlank
                                ? '0.00'
                                : `${score >= 0 ? '+' : ''}${(score / 1e10).toFixed(2)}`}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-6 text-xs text-[#475569] leading-relaxed px-1">
                  <div>
                    <div className="font-medium text-[#0F172A] mb-1">Quarter-Turn vs Upright</div>
                    Quarter-Turn evaluates all four 90° rotations on a padded 32×32 buffer and takes the global peak score, keeping predictions identical across 0°, 90°, 180°, and 270°.
                  </div>
                  <div>
                    <div className="font-medium text-[#0F172A] mb-1">LCG Weight Compression</div>
                    Each of the 128 stroke bins stores a single seed and scale byte in printable ASCII. Stepping <code className="font-mono text-[#0F172A]">r *= 1664525</code> generates all 10 signed 32-bit class weights.
                  </div>
                </div>
              </div>
            )}
          </div>
          )}
        </section>

        {/* Pipeline, Weights, and Code sections scoped to active mode */}
        {!isOcr &&
          (isLetters ? (
            <>
              <LettersExplorer pipeline={lettersPipeline} />
              <LettersWeightView pipeline={lettersPipeline} />
              <LettersCodeView />
            </>
          ) : (
            <>
              <PipelineExplorer pipeline={digitPipeline} />
              <WeightMatrixView pipeline={digitPipeline} />
              <CodeComparison model={mode} />
            </>
          ))}
      </main>

      <footer className="border-t border-[#E2E8F0] mt-6">
        <div className="max-w-[1200px] mx-auto px-6 py-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-[#64748B]">
          <span>
            FTLC Digit Lab · Ports of{' '}
            <a
              href="https://github.com/YesianRohn/ocr-without-neural-nets"
              target="_blank"
              rel="noreferrer"
              className="hover:text-[#0F172A] underline underline-offset-2"
            >
              ocr-without-neural-nets
            </a>
            ,{' '}
            <a
              href="https://650bytes.pages.dev/"
              target="_blank"
              rel="noreferrer"
              className="hover:text-[#0F172A] underline underline-offset-2"
            >
              650bytes.pages.dev
            </a>{' '}
            &amp;{' '}
            <a
              href="https://github.com/catethos/ftlc-mnist"
              target="_blank"
              rel="noreferrer"
              className="hover:text-[#0F172A] underline underline-offset-2"
            >
              catethos/ftlc-mnist
            </a>
          </span>
          <span>Runs 100% locally with zero external libraries</span>
        </div>
      </footer>
    </div>
  );
}
