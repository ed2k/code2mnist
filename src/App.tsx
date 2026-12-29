/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useMemo, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import {
  computePipeline,
  NUM_CLASSES,
  STANDALONE_JS_READABLE,
} from './lib/classifier';
import { DIGIT_PRESETS, normalizeMnist } from './lib/digitPresets';
import { DrawingCanvas } from './components/DrawingCanvas';
import { PipelineExplorer } from './components/PipelineExplorer';
import { WeightMatrixView } from './components/WeightMatrixView';
import { CodeComparison } from './components/CodeComparison';

export default function App() {
  const [rawGrid, setRawGrid] = useState<Float64Array>(
    () => new Float64Array(DIGIT_PRESETS[2])
  );
  const [activePreset, setActivePreset] = useState<number | null>(2);
  const [autoCenter, setAutoCenter] = useState(false);
  const [sortByScore, setSortByScore] = useState(false);
  const [headerCopied, setHeaderCopied] = useState(false);

  const modelInput = useMemo(
    () => (autoCenter ? normalizeMnist(rawGrid) : rawGrid),
    [rawGrid, autoCenter]
  );

  const pipeline = useMemo(() => computePipeline(modelInput), [modelInput]);

  const handleCanvasChange = (next: Float64Array) => {
    setRawGrid(next);
    setActivePreset(null);
  };

  const handleSelectPreset = (digit: number) => {
    setRawGrid(new Float64Array(DIGIT_PRESETS[digit]));
    setActivePreset(digit);
  };

  const handleApplyCenter = () => {
    setRawGrid(normalizeMnist(rawGrid));
    setActivePreset(null);
  };

  const handleCopyJs = async () => {
    try {
      await navigator.clipboard.writeText(STANDALONE_JS_READABLE);
      setHeaderCopied(true);
      window.setTimeout(() => setHeaderCopied(false), 1800);
    } catch {
      // Clipboard blocked in sandbox fallback: silent no-op
    }
  };

  // Compute chart scaling for signed horizontal score bars
  const scoreAbsMax = useMemo(() => {
    let mx = 0;
    for (let d = 0; d < NUM_CLASSES; d++) {
      mx = Math.max(mx, Math.abs(pipeline.scores[d]));
    }
    return mx || 1;
  }, [pipeline.scores]);

  const orderedDigits = useMemo(() => {
    const ids = Array.from({ length: NUM_CLASSES }, (_, i) => i);
    if (sortByScore) {
      ids.sort((a, b) => pipeline.scores[a] - pipeline.scores[b]);
    }
    return ids;
  }, [sortByScore, pipeline.scores]);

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
            Byte154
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
            <a
              href="#weights"
              className="hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
            >
              Weights
            </a>
            <a
              href="#translation"
              className="hover:text-[#0F172A] transition-colors whitespace-nowrap shrink-0"
            >
              Translation
            </a>
          </nav>

          <div className="flex items-center shrink-0">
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
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1200px] w-full mx-auto px-6">
        {/* Hero / Interactive Classifier Stage */}
        <section id="playground" className="py-10 md:py-14">
          <div className="max-w-3xl mb-10">
            <h1 className="text-[clamp(2rem,3.6vw,3.15rem)] font-bold tracking-tight leading-[1.08] text-[#0F172A]">
              154-Byte Digit Classifier in JavaScript
            </h1>
            <p className="text-[15px] md:text-base text-[#475569] mt-3 leading-relaxed max-w-2xl">
              An exact, zero-dependency port of the compact NumPy handwritten digit classifier.
              Draw a digit on the 28×28 canvas below to watch second-order gradients, inverse real FFT,
              and 64-bit integer overflow weights run live in your browser.
            </p>
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-[#64748B] mt-4">
              <span>57 ASCII bytes</span>
              <span aria-hidden="true">·</span>
              <span>570 int64 overflow weights</span>
              <span aria-hidden="true">·</span>
              <span>Pure client-side ES2022</span>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-[416px_1fr] gap-10 lg:gap-12 items-start">
            {/* Left Zone: Interactive 28x28 Canvas */}
            <DrawingCanvas
              grid={rawGrid}
              onChange={handleCanvasChange}
              activePreset={activePreset}
              onSelectPreset={handleSelectPreset}
              autoCenter={autoCenter}
              onToggleAutoCenter={() => setAutoCenter((v) => !v)}
              onApplyCenter={handleApplyCenter}
              showNormalized={autoCenter}
              displayedGrid={modelInput}
            />

            {/* Right Zone: Live Argmin Prediction & 10-Digit Scoreboard */}
            <div className="flex flex-col gap-6">
              {/* Prediction Anchor */}
              <div className="bg-white border border-[#E2E8F0] rounded-lg p-6">
                <div className="flex items-start justify-between gap-6">
                  <div>
                    <div className="text-xs text-[#64748B]">
                      Predicted digit · <code className="font-mono">argmin(W @ f)</code>
                    </div>
                    <div
                      className="text-6xl md:text-7xl font-bold tracking-tight text-[#0F172A] mt-1 tabular-nums leading-none"
                      style={{ fontFamily: 'var(--font-display)' }}
                    >
                      {pipeline.isBlank ? '—' : pipeline.prediction}
                    </div>
                    <div className="text-xs text-[#475569] mt-3 tabular-nums">
                      {pipeline.isBlank ? (
                        'Draw a digit or pick a sample (0–9) to run inference.'
                      ) : (
                        <>
                          Margin over #{pipeline.runnerUp}:{' '}
                          <span className="font-mono text-[#0F172A]">
                            +{(pipeline.margin / 1e17).toFixed(3)} × 10¹⁷
                          </span>
                          <span aria-hidden="true" className="mx-2 text-[#CBD5E1]">
                            ·
                          </span>
                          <span className="font-mono text-[#64748B]">
                            {pipeline.runtimeMs.toFixed(2)} ms
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  {!pipeline.isBlank && activePreset !== null && (
                    <div className="text-right text-xs shrink-0">
                      <div className="text-[#64748B]">Sample label</div>
                      <div className="font-mono text-sm font-medium text-[#0F172A] mt-0.5 tabular-nums">
                        {activePreset}
                      </div>
                      <div
                        className={`mt-1 font-medium ${
                          pipeline.prediction === activePreset
                            ? 'text-[#059669]'
                            : 'text-[#B45309]'
                        }`}
                      >
                        {pipeline.prediction === activePreset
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
                      Dot-product scores (<code className="font-mono text-[#0F172A]">× 10¹⁷</code>) · lowest value wins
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
                      const score = pipeline.scores[digit];
                      const isWinner = !pipeline.isBlank && digit === pipeline.prediction;
                      const pct = Math.max(0, Math.min(100, (Math.abs(score) / scoreAbsMax) * 50));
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

                          {/* Signed bar centered at 50% */}
                          <div className="relative h-5 bg-[#F1F5F9] rounded-xs overflow-hidden">
                            <div className="absolute top-0 bottom-0 left-1/2 w-px bg-[#CBD5E1]" />
                            {!pipeline.isBlank && (
                              <div
                                className={`absolute top-1 bottom-1 rounded-[1px] transition-[width,left] duration-150 ${
                                  isWinner
                                    ? 'bg-[#1D4ED8]'
                                    : isNeg
                                    ? 'bg-[#64748B]/70'
                                    : 'bg-[#B45309]/65'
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
                            {pipeline.isBlank
                              ? '0.00'
                              : `${score >= 0 ? '+' : ''}${(score / 1e17).toFixed(2)}`}
                            {isWinner && <span className="sr-only"> (argmin winner)</span>}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Compact Mathematical Notes */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-6 text-xs text-[#475569] leading-relaxed px-1">
                <div>
                  <div className="font-medium text-[#0F172A] mb-1">Why lowest score wins</div>
                  The original code uses <code className="font-mono text-[#0F172A]">argmin</code> instead of{' '}
                  <code className="font-mono text-[#0F172A]">argmax</code>, so strongly negative dot products
                  indicate the predicted digit class.
                </div>
                <div>
                  <div className="font-medium text-[#0F172A] mb-1">Why BigInt matters in JS</div>
                  Standard JavaScript <code className="font-mono text-[#0F172A]">Number</code> loses precision
                  above 2⁵³. Using <code className="font-mono text-[#0F172A]">BigInt.asIntN(64, ...)</code>{' '}
                  reproduces NumPy’s exact signed 64-bit integer overflow.
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Live Computation Pipeline Explorer */}
        <PipelineExplorer pipeline={pipeline} />

        {/* 57-Byte Int64 Overflow Weight Matrix */}
        <WeightMatrixView pipeline={pipeline} />

        {/* Side-by-Side Python <-> JS Translation */}
        <CodeComparison />
      </main>

      <footer className="border-t border-[#E2E8F0] mt-6">
        <div className="max-w-[1200px] mx-auto px-6 py-6 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-[#64748B]">
          <span>Byte154 · Exact NumPy-to-JavaScript port of the 154-byte MNIST digit classifier</span>
          <span>Runs 100% locally with zero external math libraries</span>
        </div>
      </footer>
    </div>
  );
}
