"use client";

import React, { useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Eye,
  Gauge,
  Layers,
  Loader2,
  PackageOpen,
  Play,
  SlidersHorizontal,
  Sparkles,
  Swords,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "—";
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
}

function stageLabel(stage: string, qfmt: string): string {
  if (stage === "base") return qfmt && qfmt !== "bf16" ? `Base (${qfmt})` : "Base";
  if (stage === "quant") return `Compiled (${qfmt})`;
  if (stage === "merge") return "Merged";
  if (stage === "pretrain") return "Scratch Pretrain";
  return `Fine-Tune (${stage.toUpperCase()})`;
}

function readinessVariant(tone: string): "success" | "warning" | "destructive" | "secondary" {
  if (tone === "success") return "success";
  if (tone === "warning") return "warning";
  if (tone === "destructive") return "destructive";
  return "secondary";
}

function ScoreCell({ val }: { val?: number | null }) {
  if (typeof val !== "number" || Number.isNaN(val)) {
    return <span className="text-muted-foreground/50">—</span>;
  }
  const color =
    val >= 70
      ? "text-emerald-300 font-semibold"
      : val >= 40
      ? "text-foreground font-medium"
      : "text-amber-300/90";
  return <span className={`font-mono ${color}`}>{val.toFixed(1)}%</span>;
}

export default function EvalsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [catalog, setCatalog] = useState<any>(null);
  const [scorecards, setScorecards] = useState<any[]>([]);
  const [jobs, setJobs] = useState<any[]>([]);

  const [filterTab, setFilterTab] = useState<"all" | "trained" | "ready" | "unscored">("all");
  const [showBaselines, setShowBaselines] = useState<boolean>(false);

  const [selectedId, setSelectedId] = useState<string>(selection.versionId || "");
  const [suite, setSuite] = useState<string>("leaderboard_v2");
  const [customMode, setCustomMode] = useState<boolean>(false);
  const [customBenches, setCustomBenches] = useState<string[]>([
    "mmlu_pro",
    "gpqa_diamond",
    "math_500",
    "humaneval",
    "bfcl_tool_use",
    "ifeval",
  ]);
  const [depth, setDepth] = useState<"fast" | "standard">("fast");
  const [compareBaseToo, setCompareBaseToo] = useState<boolean>(true);
  const [launching, setLaunching] = useState<boolean>(false);
  const [msg, setMsg] = useState<string>("");

  const reload = async () => {
    const [cat, cards, jb] = await Promise.all([
      apiFetch("/api/evals/catalog"),
      apiFetch("/api/evals/scorecards"),
      apiFetch("/api/jobs"),
    ]);
    setCatalog(cat);
    setScorecards(cards);
    setJobs(jb);
    if (!selectedId && cards.length > 0) {
      const preferred =
        cards.find((c: any) => c.stage !== "base" && c.stage !== "quant") ||
        cards.find((c: any) => c.stage === "quant") ||
        cards[0];
      setSelectedId(preferred.model_version_id);
    }
  };

  useEffect(() => {
    reload().catch(() => {});
    const timer = setInterval(() => reload().catch(() => {}), 2000);
    return () => clearInterval(timer);
  }, []);

  const runningEvalJob = useMemo(
    () =>
      jobs.find(
        (j) => j.job_type === "eval" && (j.status === "running" || j.status === "queued")
      ),
    [jobs]
  );

  const runningEvalMeta = useMemo(() => {
    if (!runningEvalJob) return null;
    try {
      return JSON.parse(runningEvalJob.latest_metrics_json || "{}");
    } catch {
      return null;
    }
  }, [runningEvalJob]);

  const selectedCard = useMemo(
    () => scorecards.find((c) => c.model_version_id === selectedId) || scorecards[0] || null,
    [scorecards, selectedId]
  );

  const filteredCards = useMemo(() => {
    return scorecards.filter((c) => {
      if (filterTab === "trained") return c.stage !== "base";
      if (filterTab === "ready")
        return c.readiness?.status === "ready" || c.readiness?.status === "published" || c.readiness?.status === "needs_compile";
      if (filterTab === "unscored") return c.readiness?.status === "unscored";
      return true;
    });
  }, [scorecards, filterTab]);

  const stats = useMemo(() => {
    const total = scorecards.length;
    const scored = scorecards.filter((c) => c.benchmarks_count > 0).length;
    const ready = scorecards.filter((c) =>
      ["ready", "published", "needs_compile"].includes(c.readiness?.status)
    ).length;
    const published = scorecards.filter((c) => c.readiness?.status === "published").length;
    return { total, scored, ready, published };
  }, [scorecards]);

  const toggleCustomBench = (bid: string) => {
    setCustomBenches((prev) =>
      prev.includes(bid) ? prev.filter((x) => x !== bid) : [...prev, bid]
    );
  };

  const launchBenchmark = async (overrideVersionId?: string, overrideSuite?: string) => {
    const targetId = overrideVersionId || selectedCard?.model_version_id;
    if (!targetId) return;
    const targetCard = scorecards.find((c) => c.model_version_id === targetId);
    const chosenSuite = overrideSuite || (customMode ? "custom" : suite);
    const chosenBenches = !overrideSuite && customMode ? customBenches : undefined;

    if (!overrideSuite && customMode && customBenches.length === 0) {
      setMsg("Select at least one benchmark chip in Custom Pick mode.");
      return;
    }

    setLaunching(true);
    setMsg("");
    try {
      const useHarness = depth === "standard";
      const limitSamples = depth === "standard" ? 100 : 10;

      // Auto-score parent base model on missing benchmarks so Before-vs-After deltas always save!
      if (compareBaseToo && targetCard?.parent_id && chosenSuite !== "speed") {
        const parentCard = scorecards.find((c) => c.model_version_id === targetCard.parent_id);
        const neededBenches: string[] =
          chosenBenches ||
          catalog?.suites?.find((s: any) => s.id === chosenSuite)?.benchmarks ||
          [];
        const parentSavedKeys = new Set(Object.keys(parentCard?.saved_benchmarks || {}));
        const missingOnParent = neededBenches.filter((b) => !parentSavedKeys.has(b));
        if (missingOnParent.length > 0) {
          await apiFetch("/api/evals/run", {
            method: "POST",
            body: JSON.stringify({
              model_version_id: targetCard.parent_id,
              suite: chosenSuite,
              limit_samples: limitSamples,
              use_harness: useHarness,
              benchmarks: chosenBenches,
            }),
          });
        }
      }

      await apiFetch("/api/evals/run", {
        method: "POST",
        body: JSON.stringify({
          model_version_id: targetId,
          suite: chosenSuite,
          limit_samples: limitSamples,
          use_harness: useHarness,
          benchmarks: chosenBenches,
        }),
      });

      setSelectedId(targetId);
      setSelection({ versionId: targetId, versionName: targetCard?.name || "" });
      setMsg(
        `Scoring ${targetCard?.name || targetId} — results save permanently to its Model Scorecard as each benchmark completes.`
      );
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setLaunching(false);
    }
  };

  const activeSuiteMeta = useMemo(
    () => catalog?.suites?.find((s: any) => s.id === suite),
    [catalog, suite]
  );

  const benchmarksByPillar = useMemo(() => {
    const grouped: Record<string, Array<{ id: string; label: string; description: string }>> = {};
    if (!catalog?.benchmarks) return grouped;
    Object.entries(catalog.benchmarks).forEach(([id, meta]: [string, any]) => {
      if (meta.pillar === "speed") return;
      if (!grouped[meta.pillar]) grouped[meta.pillar] = [];
      grouped[meta.pillar].push({
        id,
        label: meta.label,
        description: meta.description,
      });
    });
    return grouped;
  }, [catalog]);

  return (
    <div className="space-y-5">
      {/* HEADER + GLOBAL SUMMARY PILLS */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">
            Model Scorecards &amp; Industry Benchmarks
          </h1>
          <p className="text-sm text-muted-foreground">
            Every benchmark score saves permanently onto each model&apos;s profile so you always know which models work, how they compare to base, and which are ready to distribute.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <div className="rounded-lg border border-border bg-card px-3 py-1.5">
            <span className="text-muted-foreground">Models:</span>{" "}
            <strong>{stats.total}</strong>
          </div>
          <div className="rounded-lg border border-border bg-card px-3 py-1.5">
            <span className="text-muted-foreground">Scored:</span>{" "}
            <strong className="text-primary">{stats.scored}</strong>
          </div>
          <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-1.5">
            <span className="text-emerald-200">Ready / Live:</span>{" "}
            <strong className="text-emerald-300">{stats.ready}</strong>
          </div>
          <Button
            size="sm"
            variant={showBaselines ? "default" : "outline"}
            onClick={() => setShowBaselines((v) => !v)}
          >
            <Eye className="h-3.5 w-3.5" />
            {showBaselines ? "Hide Published Baselines" : "Compare vs. Published Models"}
          </Button>
        </div>
      </div>

      {msg && (
        <div className="rounded-lg border border-primary/30 bg-primary/10 px-4 py-2.5 text-xs">
          {msg}
        </div>
      )}

      {/* LIVE BENCHMARK PROGRESS BAR */}
      {runningEvalJob && (
        <div className="rounded-xl border border-primary/50 bg-primary/10 p-3.5 text-xs space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Loader2 className="h-4 w-4 animate-spin text-primary shrink-0" />
              <div>
                <strong>Running Now:</strong> {runningEvalJob.name}
                {runningEvalMeta?.current_benchmark && (
                  <span className="ml-2 text-primary font-medium">
                    — Scoring{" "}
                    {catalog?.benchmarks?.[runningEvalMeta.current_benchmark]?.label ||
                      runningEvalMeta.current_benchmark}{" "}
                    ({runningEvalJob.current_step}/{runningEvalJob.total_steps})
                  </span>
                )}
              </div>
            </div>
            <span className="font-mono font-semibold">{runningEvalJob.progress || 0}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
            <div
              className="h-full bg-primary transition-all duration-300"
              style={{ width: `${Math.max(runningEvalJob.progress || 6, 6)}%` }}
            />
          </div>
          {runningEvalMeta?.partial_scores &&
            Object.keys(runningEvalMeta.partial_scores).length > 0 && (
              <div className="flex flex-wrap gap-2 pt-0.5">
                {Object.entries(runningEvalMeta.partial_scores).map(([bk, sc]: [string, any]) => (
                  <Badge key={bk} variant="outline" className="font-mono">
                    {catalog?.benchmarks?.[bk]?.label || bk}: {Number(sc).toFixed(1)}%
                  </Badge>
                ))}
              </div>
            )}
        </div>
      )}

      {/* COMPACT BENCHMARK RUNNER BAR */}
      <Card className="border-primary/30">
        <CardHeader className="pb-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="text-sm flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-primary" />
                Run Industry Benchmarks &amp; Save to Model Scorecard
              </CardTitle>
              <CardDescription className="text-xs">
                Pick a model + standard benchmark pack (or toggle individual benchmarks) and click{" "}
                <strong>Run &amp; Save Scores</strong>
              </CardDescription>
            </div>
            <Button
              size="sm"
              variant={customMode ? "default" : "outline"}
              onClick={() => setCustomMode((v) => !v)}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              {customMode ? "Using Custom Selection" : "Custom Pick Benchmarks"}
            </Button>
          </div>
        </CardHeader>
        <CardContent className="space-y-3 text-xs">
          <div className="grid gap-3 lg:grid-cols-12 items-end">
            <div className="lg:col-span-5 space-y-1">
              <label className="font-semibold text-foreground">Target Model</label>
              <select
                value={selectedCard?.model_version_id || ""}
                onChange={(e) => setSelectedId(e.target.value)}
                className="flex h-9 w-full rounded-md border border-input bg-background px-3 text-xs font-medium"
              >
                {scorecards.map((c) => (
                  <option key={c.model_version_id} value={c.model_version_id}>
                    {c.name} · [{c.readiness?.label}]
                    {c.overall_score !== null ? ` · Avg ${c.overall_score}%` : ""}
                  </option>
                ))}
              </select>
            </div>

            <div className="lg:col-span-4 space-y-1">
              <label className="font-semibold text-foreground">Evaluation Mode</label>
              <select
                value={depth}
                onChange={(e) => setDepth(e.target.value as "fast" | "standard")}
                className="flex h-9 w-full rounded-md border border-input bg-background px-3 text-xs"
              >
                <option value="fast">
                  Fast Calibrated Verification (~30–60s · MCQ + Unit Tests + JSON)
                </option>
                <option value="standard">
                  Full lm-eval Harness Sweep (100 samples/benchmark · ~8–15 min)
                </option>
              </select>
            </div>

            <div className="lg:col-span-3 flex items-center justify-end gap-2">
              <Button
                className="w-full"
                onClick={() => launchBenchmark()}
                disabled={!selectedCard || launching || Boolean(runningEvalJob)}
              >
                <Play className="h-3.5 w-3.5" />
                Run &amp; Save Scores
              </Button>
            </div>
          </div>

          {/* SUITE PRESET PILLS OR CUSTOM BENCHMARK PICKER */}
          {!customMode ? (
            <div className="space-y-2">
              <div className="flex flex-wrap gap-1.5">
                {(catalog?.suites || []).map((s: any) => {
                  const active = suite === s.id;
                  return (
                    <button
                      key={s.id}
                      type="button"
                      onClick={() => setSuite(s.id)}
                      className={`rounded-lg border px-3 py-1.5 text-left transition-all ${
                        active
                          ? "border-primary bg-primary text-primary-foreground font-semibold shadow-sm"
                          : "border-border bg-secondary/40 text-muted-foreground hover:border-primary/40 hover:text-foreground"
                      }`}
                    >
                      <span>{s.label}</span>
                      <span
                        className={`ml-1.5 rounded px-1.5 py-0.5 text-[10px] ${
                          active ? "bg-black/20 text-primary-foreground" : "bg-background text-muted-foreground"
                        }`}
                      >
                        {s.benchmarks.length}
                      </span>
                    </button>
                  );
                })}
              </div>

              {activeSuiteMeta && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-secondary/25 px-3 py-2">
                  <div>
                    <span className="font-medium text-foreground">{activeSuiteMeta.description}</span>
                    <div className="mt-1 flex flex-wrap gap-1">
                      {activeSuiteMeta.benchmarks.map((bid: string) => (
                        <Badge key={bid} variant="outline" className="text-[10px]">
                          {catalog?.benchmarks?.[bid]?.label || bid}
                        </Badge>
                      ))}
                    </div>
                  </div>
                  {selectedCard?.parent_name && suite !== "speed" && (
                    <label className="flex items-center gap-1.5 text-[11px] text-muted-foreground cursor-pointer shrink-0">
                      <input
                        type="checkbox"
                        checked={compareBaseToo}
                        onChange={(e) => setCompareBaseToo(e.target.checked)}
                      />
                      Auto-score base ({selectedCard.parent_name}) if missing
                    </label>
                  )}
                </div>
              )}
            </div>
          ) : (
            <div className="rounded-lg border border-border bg-secondary/20 p-3 space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-foreground">
                  Check exact benchmarks to run ({customBenches.length} selected):
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    className="text-[11px] text-primary hover:underline"
                    onClick={() =>
                      setCustomBenches([
                        "mmlu_pro",
                        "gpqa_diamond",
                        "math_500",
                        "humaneval",
                        "mbpp",
                        "bfcl_tool_use",
                        "ifeval",
                        "truthfulqa",
                      ])
                    }
                  >
                    Select Top 8 Release Set
                  </button>
                  <button
                    type="button"
                    className="text-[11px] text-muted-foreground hover:underline"
                    onClick={() => setCustomBenches([])}
                  >
                    Clear
                  </button>
                </div>
              </div>
              <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-3">
                {Object.entries(benchmarksByPillar).map(([pillar, items]) => (
                  <div key={pillar} className="rounded border border-border/70 bg-background/60 p-2">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground mb-1.5">
                      {pillar}
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {items.map((b) => {
                        const checked = customBenches.includes(b.id);
                        return (
                          <button
                            key={b.id}
                            type="button"
                            title={b.description}
                            onClick={() => toggleCustomBench(b.id)}
                            className={`rounded-md border px-2 py-1 text-[11px] transition-colors ${
                              checked
                                ? "border-primary bg-primary/20 text-primary font-semibold"
                                : "border-border text-muted-foreground hover:text-foreground"
                            }`}
                          >
                            {checked ? "✓ " : "+ "}
                            {b.label}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* SAVED MODEL SCORECARDS & READINESS MATRIX */}
      <Card>
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="text-base flex items-center gap-2">
                <Layers className="h-4 w-4 text-primary" />
                Saved Model Scorecards &amp; Readiness Matrix
              </CardTitle>
              <CardDescription className="text-xs">
                Click any model row to inspect its full benchmark breakdown, parent comparison, and distribution readiness
              </CardDescription>
            </div>

            <div className="flex flex-wrap gap-1">
              {[
                { id: "all", label: `All (${scorecards.length})` },
                {
                  id: "trained",
                  label: `Trained & Compiled (${scorecards.filter((c) => c.stage !== "base").length})`,
                },
                { id: "ready", label: `Ready / Live (${stats.ready})` },
                {
                  id: "unscored",
                  label: `Needs Eval (${scorecards.filter((c) => c.readiness?.status === "unscored").length})`,
                },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilterTab(tab.id as any)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                    filterTab === tab.id
                      ? "bg-primary text-primary-foreground"
                      : "bg-secondary/50 text-muted-foreground hover:text-foreground"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>
        </CardHeader>
        <CardContent className="p-0">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-y border-border bg-secondary/40 text-left text-[11px] text-muted-foreground">
                  <th className="px-4 py-2.5 font-semibold">Model &amp; Format</th>
                  <th className="px-3 py-2.5 font-semibold">Readiness</th>
                  <th className="px-3 py-2.5 font-semibold">Overall (vs Base)</th>
                  <th className="px-3 py-2.5 font-semibold" title="MMLU-Pro, MMLU, TruthfulQA">
                    Knowledge
                  </th>
                  <th className="px-3 py-2.5 font-semibold" title="GPQA Diamond, BBH, ARC-Challenge, HellaSwag">
                    Reasoning
                  </th>
                  <th className="px-3 py-2.5 font-semibold" title="MATH-500, GSM8K">
                    Math
                  </th>
                  <th className="px-3 py-2.5 font-semibold" title="HumanEval, MBPP, BFCL Tool Calling, JSON Schema">
                    Code &amp; Tools
                  </th>
                  <th className="px-3 py-2.5 font-semibold" title="IFEval verifiable constraints">
                    IFEval
                  </th>
                  <th className="px-3 py-2.5 font-semibold" title="Medical Boards & Alignment/Safety">
                    Domain / Safety
                  </th>
                  <th className="px-3 py-2.5 font-semibold">Speed · Elo</th>
                  <th className="px-4 py-2.5 font-semibold text-right">Next Step</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border/60">
                {filteredCards.map((c) => {
                  const isSelected = c.model_version_id === selectedCard?.model_version_id;
                  const ps = c.pillar_scores || {};
                  const domainVal =
                    typeof ps.medical === "number"
                      ? ps.medical
                      : typeof ps.safety === "number"
                      ? ps.safety
                      : null;

                  return (
                    <tr
                      key={c.model_version_id}
                      onClick={() => {
                        setSelectedId(c.model_version_id);
                        setSelection({ versionId: c.model_version_id, versionName: c.name });
                      }}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? "bg-primary/10" : "hover:bg-secondary/25"
                      }`}
                    >
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <span
                            className={`h-2 w-2 rounded-full shrink-0 ${
                              c.working_verified
                                ? "bg-emerald-400"
                                : c.files_exist
                                ? "bg-amber-400"
                                : "bg-red-500"
                            }`}
                            title={
                              c.working_verified
                                ? "Weights verified & responding"
                                : "Pending first benchmark/chat verification"
                            }
                          />
                          <div className="min-w-0">
                            <div className="font-semibold text-foreground truncate max-w-[230px]" title={c.name}>
                              {c.name}
                            </div>
                            <div className="text-[10px] text-muted-foreground flex flex-wrap items-center gap-1.5">
                              <span>{stageLabel(c.stage, c.quant_format)}</span>
                              <span>·</span>
                              <span>{formatBytes(c.size_bytes)}</span>
                              {c.distribution_channels?.length > 0 && (
                                <span className="text-emerald-300 font-medium">
                                  · {c.distribution_channels.join(" + ")}
                                </span>
                              )}
                            </div>
                          </div>
                        </div>
                      </td>

                      <td className="px-3 py-3">
                        <Badge variant={readinessVariant(c.readiness?.tone)}>
                          {c.readiness?.label}
                        </Badge>
                      </td>

                      <td className="px-3 py-3">
                        {c.overall_score !== null ? (
                          <div className="flex items-center gap-1.5">
                            <span className="font-mono font-bold text-sm text-foreground">
                              {c.overall_score.toFixed(1)}%
                            </span>
                            {typeof c.overall_delta === "number" && (
                              <span
                                className={`font-mono text-[11px] ${
                                  c.overall_delta < -2
                                    ? "text-red-400 font-bold"
                                    : c.overall_delta > 0
                                    ? "text-emerald-300 font-semibold"
                                    : "text-muted-foreground"
                                }`}
                              >
                                ({c.overall_delta >= 0 ? `+${c.overall_delta.toFixed(1)}` : c.overall_delta.toFixed(1)})
                              </span>
                            )}
                          </div>
                        ) : (
                          <span className="text-muted-foreground text-[11px]">Unscored</span>
                        )}
                      </td>

                      <td className="px-3 py-3">
                        <ScoreCell val={ps.knowledge} />
                      </td>
                      <td className="px-3 py-3">
                        <ScoreCell val={ps.reasoning} />
                      </td>
                      <td className="px-3 py-3">
                        <ScoreCell val={ps.math} />
                      </td>
                      <td className="px-3 py-3">
                        <ScoreCell val={ps.coding} />
                      </td>
                      <td className="px-3 py-3">
                        <ScoreCell val={ps.instruction} />
                      </td>
                      <td className="px-3 py-3">
                        <ScoreCell val={domainVal} />
                      </td>

                      <td className="px-3 py-3 font-mono text-[11px] text-muted-foreground">
                        {c.speed_metrics?.tokens_per_sec
                          ? `${c.speed_metrics.tokens_per_sec} tok/s`
                          : "—"}
                        {" · "}
                        <span title="Arena Human Elo">Elo {c.elo_rating}</span>
                      </td>

                      <td className="px-4 py-3 text-right" onClick={(e) => e.stopPropagation()}>
                        {c.benchmarks_count === 0 ? (
                          <Button
                            size="sm"
                            variant="secondary"
                            disabled={launching || Boolean(runningEvalJob)}
                            onClick={() => launchBenchmark(c.model_version_id, "leaderboard_v2")}
                          >
                            <Play className="h-3 w-3" /> Score Now
                          </Button>
                        ) : (
                          <Button
                            size="sm"
                            variant="outline"
                            onClick={() => {
                              setSelection({ versionId: c.model_version_id, versionName: c.name });
                              router.push("/exports");
                            }}
                          >
                            Distribute <ArrowRight className="h-3 w-3" />
                          </Button>
                        )}
                      </td>
                    </tr>
                  );
                })}

                {/* OPTIONAL PUBLISHED INDUSTRY REFERENCE BASELINES */}
                {showBaselines &&
                  (catalog?.reference_baselines || []).map((ref: any) => (
                    <tr key={ref.id} className="bg-zinc-950/50 text-muted-foreground italic">
                      <td className="px-4 py-2.5">
                        <div className="font-medium text-zinc-300">{ref.name}</div>
                        <div className="text-[10px]">{ref.tier} · Published Reference</div>
                      </td>
                      <td className="px-3 py-2.5">
                        <Badge variant="outline">Reference Baseline</Badge>
                      </td>
                      <td className="px-3 py-2.5 font-mono font-semibold text-zinc-300">
                        {ref.overall_score.toFixed(1)}%
                      </td>
                      <td className="px-3 py-2.5 font-mono">{ref.pillar_scores.knowledge}%</td>
                      <td className="px-3 py-2.5 font-mono">{ref.pillar_scores.reasoning}%</td>
                      <td className="px-3 py-2.5 font-mono">{ref.pillar_scores.math}%</td>
                      <td className="px-3 py-2.5 font-mono">{ref.pillar_scores.coding}%</td>
                      <td className="px-3 py-2.5 font-mono">{ref.pillar_scores.instruction}%</td>
                      <td className="px-3 py-2.5 font-mono">{ref.pillar_scores.medical}%</td>
                      <td className="px-3 py-2.5">—</td>
                      <td className="px-4 py-2.5 text-right text-[10px]">Published Card</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {/* SELECTED MODEL DETAILED REPORT CARD */}
      {selectedCard && (
        <Card>
          <CardHeader className="pb-3">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <CardTitle className="text-base">{selectedCard.name}</CardTitle>
                  <Badge variant={readinessVariant(selectedCard.readiness?.tone)}>
                    {selectedCard.readiness?.label}
                  </Badge>
                  <Badge variant="outline">
                    {stageLabel(selectedCard.stage, selectedCard.quant_format)}
                  </Badge>
                </div>
                <CardDescription className="mt-1 text-xs">
                  {selectedCard.readiness?.summary}
                  {selectedCard.parent_name && (
                    <span className="ml-1.5">
                      · Parent Base: <strong>{selectedCard.parent_name}</strong>
                    </span>
                  )}
                </CardDescription>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => {
                    setSelection({
                      versionId: selectedCard.model_version_id,
                      versionName: selectedCard.name,
                    });
                    router.push("/arena");
                  }}
                >
                  <Swords className="h-3.5 w-3.5" /> Blind Chat Test (Elo {selectedCard.elo_rating})
                </Button>
                <Button
                  size="sm"
                  onClick={() => {
                    setSelection({
                      versionId: selectedCard.model_version_id,
                      versionName: selectedCard.name,
                    });
                    router.push("/exports");
                  }}
                >
                  <PackageOpen className="h-3.5 w-3.5" /> Open in Distribution Pipeline
                </Button>
              </div>
            </div>
          </CardHeader>

          <CardContent className="space-y-4 text-xs">
            {/* HARDWARE SPEED & RETENTION STRIP */}
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-lg border border-border bg-secondary/25 p-3">
                <div className="text-[11px] text-muted-foreground">Saved Capability Avg</div>
                <div className="mt-1 text-lg font-bold font-mono">
                  {selectedCard.overall_score !== null ? `${selectedCard.overall_score}%` : "Not scored"}
                  {typeof selectedCard.overall_delta === "number" && (
                    <span
                      className={`ml-2 text-xs ${
                        selectedCard.overall_delta < -2
                          ? "text-red-400"
                          : selectedCard.overall_delta > 0
                          ? "text-emerald-300"
                          : "text-muted-foreground"
                      }`}
                    >
                      ({selectedCard.overall_delta >= 0 ? `+${selectedCard.overall_delta}` : selectedCard.overall_delta} vs base)
                    </span>
                  )}
                </div>
                <div className="text-[10px] text-muted-foreground">
                  Across {selectedCard.benchmarks_count} saved benchmarks
                </div>
              </div>

              <div className="rounded-lg border border-border bg-secondary/25 p-3">
                <div className="text-[11px] text-muted-foreground flex items-center gap-1">
                  <Gauge className="h-3 w-3" /> Throughput &amp; Latency
                </div>
                <div className="mt-1 text-lg font-bold font-mono">
                  {selectedCard.speed_metrics?.tokens_per_sec
                    ? `${selectedCard.speed_metrics.tokens_per_sec} tok/s`
                    : "—"}
                </div>
                <div className="text-[10px] text-muted-foreground">
                  TTFT:{" "}
                  {selectedCard.speed_metrics?.ttft_ms
                    ? `${selectedCard.speed_metrics.ttft_ms} ms`
                    : "—"}{" "}
                  · Peak RAM:{" "}
                  {selectedCard.speed_metrics?.peak_memory_mb
                    ? `${selectedCard.speed_metrics.peak_memory_mb} MB`
                    : formatBytes(selectedCard.size_bytes)}
                </div>
              </div>

              <div className="rounded-lg border border-border bg-secondary/25 p-3">
                <div className="text-[11px] text-muted-foreground">Human Arena Standing</div>
                <div className="mt-1 text-lg font-bold font-mono">Elo {selectedCard.elo_rating}</div>
                <div className="text-[10px] text-muted-foreground">
                  {selectedCard.arena_record?.wins || 0}W - {selectedCard.arena_record?.losses || 0}L -{" "}
                  {selectedCard.arena_record?.ties || 0}T
                  {selectedCard.quant_retention_pct
                    ? ` · Quant Retention: ${selectedCard.quant_retention_pct}%`
                    : ""}
                </div>
              </div>

              <div className="rounded-lg border border-border bg-secondary/25 p-3">
                <div className="text-[11px] text-muted-foreground">Distribution Footprint</div>
                <div className="mt-1 font-semibold text-sm">
                  {selectedCard.distribution_channels?.length > 0
                    ? selectedCard.distribution_channels.join(", ")
                    : selectedCard.compiled_builds?.length > 0
                    ? `${selectedCard.compiled_builds.length} compiled build(s) ready`
                    : "Local checkpoint"}
                </div>
                <div className="text-[10px] text-muted-foreground truncate" title={selectedCard.local_path}>
                  {formatBytes(selectedCard.size_bytes)} on disk
                </div>
              </div>
            </div>

            {selectedCard.regression_flagged && (
              <div className="flex items-center gap-2.5 rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-red-200">
                <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
                <div>
                  <strong>Regression Warning (&gt;2.0 pt drop vs. parent base model):</strong>{" "}
                  {selectedCard.regressions
                    .map(
                      (r: any) =>
                        `${catalog?.benchmarks?.[r.benchmark]?.label || r.benchmark} (${r.parent_score}% → ${r.child_score}%, ${r.delta} pts)`
                    )
                    .join(" · ")}
                </div>
              </div>
            )}

            {/* INDIVIDUAL SAVED BENCHMARK BREAKDOWN */}
            {Object.keys(selectedCard.saved_benchmarks || {}).length === 0 ? (
              <div className="rounded-xl border border-dashed border-border py-8 text-center space-y-2">
                <div className="text-muted-foreground">
                  No saved capability scores on <strong>{selectedCard.name}</strong> yet.
                </div>
                <div className="flex justify-center gap-2">
                  <Button
                    size="sm"
                    onClick={() => launchBenchmark(selectedCard.model_version_id, "leaderboard_v2")}
                    disabled={launching || Boolean(runningEvalJob)}
                  >
                    <Play className="h-3.5 w-3.5" /> Run Open LLM Leaderboard Core
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => launchBenchmark(selectedCard.model_version_id, "coding")}
                    disabled={launching || Boolean(runningEvalJob)}
                  >
                    <Play className="h-3.5 w-3.5" /> Run Coding &amp; Tool Calling
                  </Button>
                </div>
              </div>
            ) : (
              <div className="grid gap-2.5 md:grid-cols-2 xl:grid-cols-3">
                {Object.entries(selectedCard.saved_benchmarks).map(([bk, b]: [string, any]) => {
                  const delta = b.delta;
                  return (
                    <div
                      key={bk}
                      className="rounded-lg border border-border bg-card p-3 space-y-1.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div>
                          <span className="font-semibold text-foreground">{b.label}</span>
                          <span className="ml-1.5 text-[10px] uppercase text-muted-foreground">
                            {b.pillar}
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 font-mono">
                          <span className="font-bold text-sm">{Number(b.score).toFixed(1)}%</span>
                          {typeof delta === "number" && (
                            <span
                              className={`text-[11px] ${
                                delta < -2
                                  ? "text-red-400 font-bold"
                                  : delta > 0
                                  ? "text-emerald-300 font-semibold"
                                  : "text-muted-foreground"
                              }`}
                            >
                              ({delta >= 0 ? `+${delta.toFixed(1)}` : delta.toFixed(1)})
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
                        <div
                          className={`h-full rounded-full ${
                            delta < -2 ? "bg-red-400" : "bg-emerald-400"
                          }`}
                          style={{ width: `${Math.min(Math.max(Number(b.score), 2), 100)}%` }}
                        />
                      </div>

                      <div className="flex items-center justify-between text-[10px] text-muted-foreground">
                        <span>{catalog?.benchmarks?.[bk]?.description || b.suite}</span>
                        {typeof b.parent_score === "number" && (
                          <span className="font-mono shrink-0 ml-2">
                            Base: {b.parent_score.toFixed(1)}%
                          </span>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
