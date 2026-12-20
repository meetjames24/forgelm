"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  Eye,
  Loader2,
  PackageOpen,
  Play,
  Plus,
  ShieldCheck,
  Swords,
} from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { formatBytes, formatModelDisplay } from "@/lib/format";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

function readinessVariant(tone: string): "success" | "warning" | "destructive" | "secondary" {
  if (tone === "success") return "success";
  if (tone === "warning") return "warning";
  if (tone === "destructive") return "warning";
  return "secondary";
}

function readinessLabel(readiness: any): string {
  if (!readiness) return "Unscored";
  if (readiness.status === "regression") return "Check Deltas";
  return readiness.label || "Unscored";
}

function ScoreCell({ val }: { val?: number | null }) {
  if (typeof val !== "number" || Number.isNaN(val)) {
    return <span className="text-muted-foreground/60">—</span>;
  }
  return <span className="font-mono text-xs font-semibold text-foreground">{val.toFixed(1)}%</span>;
}

export default function EvalsPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [catalog, setCatalog] = useState<any>(null);
  const [scorecards, setScorecards] = useState<any[]>([]);
  const [jobs, setJobs] = useState<any[]>([]);

  const [selectedId, setSelectedId] = useState<string>(selection.versionId || "");
  const [showRunner, setShowRunner] = useState<boolean>(false);
  const [showBaselines, setShowBaselines] = useState<boolean>(false);

  const [suite, setSuite] = useState<string>("leaderboard_v2");
  const [depth, setDepth] = useState<"fast" | "standard">("fast");
  const [launching, setLaunching] = useState<boolean>(false);
  const [msg, setMsg] = useState<string>("");

  const orderedScorecards = useMemo(() => {
    const rank = (c: any) => {
      if (c.readiness?.status === "ready") return 0;
      if (c.benchmarks_count > 0) return 1;
      if (!/nvfp4/i.test(c.name)) return 2;
      return 3;
    };
    return [...scorecards].sort((a, b) => {
      const rDiff = rank(a) - rank(b);
      if (rDiff !== 0) return rDiff;
      return (b.benchmarks_count || 0) - (a.benchmarks_count || 0);
    });
  }, [scorecards]);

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
      const ready =
        cards.find((c: any) => c.readiness?.status === "ready" && c.benchmarks_count >= 4) ||
        cards.find((c: any) => c.benchmarks_count > 0) ||
        cards[0];
      setSelectedId(ready.model_version_id);
    }
  };

  useEffect(() => {
    reload().catch(() => {});
    const timer = setInterval(() => reload().catch(() => {}), 2500);
    return () => clearInterval(timer);
  }, []);

  const runningEvalJob = useMemo(
    () =>
      jobs.find(
        (j) => j.job_type === "eval" && (j.status === "running" || j.status === "queued")
      ),
    [jobs]
  );

  const selectedCard = useMemo(
    () =>
      orderedScorecards.find((c) => c.model_version_id === selectedId) ||
      orderedScorecards[0] ||
      null,
    [orderedScorecards, selectedId]
  );

  const launchBenchmark = async (overrideVersionId?: string, overrideSuite?: string) => {
    const targetId = overrideVersionId || selectedCard?.model_version_id;
    if (!targetId) return;
    const targetCard = scorecards.find((c) => c.model_version_id === targetId);
    const chosenSuite = overrideSuite || suite;

    setLaunching(true);
    setMsg("");
    try {
      const useHarness = depth === "standard";
      const limitSamples = depth === "standard" ? 100 : 10;

      if (targetCard?.parent_id && chosenSuite !== "speed") {
        const parentCard = scorecards.find((c) => c.model_version_id === targetCard.parent_id);
        const neededBenches: string[] =
          catalog?.suites?.find((s: any) => s.id === chosenSuite)?.benchmarks || [];
        const parentKeys = new Set(Object.keys(parentCard?.saved_benchmarks || {}));
        if (neededBenches.some((b) => !parentKeys.has(b))) {
          await apiFetch("/api/evals/run", {
            method: "POST",
            body: JSON.stringify({
              model_version_id: targetCard.parent_id,
              suite: chosenSuite,
              limit_samples: limitSamples,
              use_harness: useHarness,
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
        }),
      });
      setSelectedId(targetId);
      setShowRunner(false);
      const disp = formatModelDisplay(targetCard?.name);
      setMsg(`Evaluating ${disp.title}—scores save automatically to the matrix below.`);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setLaunching(false);
    }
  };

  const selectedDisplay = selectedCard
    ? formatModelDisplay(selectedCard.name, {
        modelId: selectedCard.model_id,
        stage: selectedCard.stage,
        quantFormat: selectedCard.quant_format,
      })
    : null;

  return (
    <div className="space-y-6">
      {/* HEADER + ACTIONS */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-foreground">Model Scorecards</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">
            Persistent capability benchmarks, parent deltas, and readiness checks for every local checkpoint.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => setShowBaselines((v) => !v)}>
            <Eye className="h-3.5 w-3.5" />
            {showBaselines ? "Hide Reference Baselines" : "Reference Baselines"}
          </Button>
          <Link href="/arena">
            <Button variant="secondary" size="sm">
              <Swords className="h-3.5 w-3.5" /> Blind Arena
            </Button>
          </Link>
          <Button size="sm" onClick={() => setShowRunner((v) => !v)}>
            <Plus className="h-3.5 w-3.5" /> {showRunner ? "Close Runner" : "Run Benchmark"}
          </Button>
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-border bg-card px-4 py-3 text-sm font-medium shadow-sm">
          {msg}
        </div>
      )}

      {runningEvalJob && (
        <div className="flex items-center justify-between rounded-xl border border-border bg-card p-4 text-sm shadow-sm">
          <div className="flex items-center gap-2.5">
            <Loader2 className="h-4 w-4 animate-spin text-foreground" />
            <span>
              <strong>Running Benchmark:</strong> {runningEvalJob.name} ({runningEvalJob.current_step}/
              {runningEvalJob.total_steps})
            </span>
          </div>
          <span className="font-mono font-semibold">{runningEvalJob.progress || 0}%</span>
        </div>
      )}

      {/* COLLAPSIBLE BENCHMARK RUNNER */}
      {showRunner && (
        <Card>
          <CardHeader className="pb-4">
            <CardTitle>Run Industry Benchmark Suite</CardTitle>
            <CardDescription>
              Scores merge permanently into the selected model&apos;s scorecard and compare against its parent checkpoint.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-4 md:grid-cols-3">
              <div className="space-y-1.5">
                <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  Model Checkpoint
                </label>
                <select
                  value={selectedCard?.model_version_id || ""}
                  onChange={(e) => setSelectedId(e.target.value)}
                  className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  {orderedScorecards.map((c) => {
                    const disp = formatModelDisplay(c.name, {
                      stage: c.stage,
                      quantFormat: c.quant_format,
                    });
                    return (
                      <option key={c.model_version_id} value={c.model_version_id}>
                        {disp.title} ({disp.formatLabel})
                      </option>
                    );
                  })}
                </select>
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  Benchmark Suite
                </label>
                <select
                  value={suite}
                  onChange={(e) => setSuite(e.target.value)}
                  className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  {(catalog?.suites || []).map((s: any) => (
                    <option key={s.id} value={s.id}>
                      {s.label} ({s.benchmarks.length} tests)
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1.5">
                <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                  Evaluation Depth
                </label>
                <select
                  value={depth}
                  onChange={(e) => setDepth(e.target.value as "fast" | "standard")}
                  className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  <option value="fast">Fast Verification (~45 sec)</option>
                  <option value="standard">Full lm-eval Harness (100 samples/test)</option>
                </select>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-muted/35 px-4 py-3 text-sm">
              <span className="text-xs text-muted-foreground">
                {catalog?.suites?.find((s: any) => s.id === suite)?.description}
              </span>
              <Button
                onClick={() => launchBenchmark()}
                disabled={launching || Boolean(runningEvalJob)}
              >
                <Play className="h-4 w-4" /> Start Evaluation
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* SAVED READINESS MATRIX */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle>Readiness Matrix</CardTitle>
          <CardDescription>
            Scored and publish-ready checkpoints appear first. Click any row to inspect individual benchmark scores.
          </CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          <div className="overflow-x-auto border-t border-border">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border bg-muted/40 text-left text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  <th className="px-6 py-3">Checkpoint</th>
                  <th className="px-3 py-3">Readiness</th>
                  <th className="px-3 py-3">Overall</th>
                  <th className="px-3 py-3">Knowledge</th>
                  <th className="px-3 py-3">Reasoning</th>
                  <th className="px-3 py-3">Code &amp; Tools</th>
                  <th className="px-3 py-3">Speed</th>
                  <th className="px-6 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {orderedScorecards.map((c) => {
                  const active = c.model_version_id === selectedCard?.model_version_id;
                  const ps = c.pillar_scores || {};
                  const disp = formatModelDisplay(c.name, {
                    modelId: c.model_id,
                    stage: c.stage,
                    quantFormat: c.quant_format,
                  });

                  return (
                    <tr
                      key={c.model_version_id}
                      onClick={() => {
                        setSelectedId(c.model_version_id);
                        setSelection({ versionId: c.model_version_id, versionName: c.name });
                      }}
                      className={`cursor-pointer transition-colors ${
                        active ? "bg-muted/65" : "hover:bg-muted/30"
                      }`}
                    >
                      <td className="px-6 py-3.5">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="font-semibold text-foreground">{disp.title}</span>
                          <Badge variant="outline">{disp.formatLabel}</Badge>
                        </div>
                        <div className="text-xs text-muted-foreground mt-0.5">
                          {[
                            disp.subtitle,
                            c.size_bytes > 0 ? formatBytes(c.size_bytes) : null,
                            c.benchmarks_count > 0 ? `${c.benchmarks_count} tests` : null,
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                          {c.specializer_audit && (
                            <span className="ml-2 font-semibold text-emerald-700 dark:text-emerald-300">
                              · Auditor Certified
                            </span>
                          )}
                        </div>
                      </td>

                      <td className="px-3 py-3.5">
                        <Badge variant={readinessVariant(c.readiness?.tone)}>
                          {readinessLabel(c.readiness)}
                        </Badge>
                      </td>

                      <td className="px-3 py-3.5">
                        {c.overall_score !== null ? (
                          <span className="font-mono text-xs font-bold">
                            {c.overall_score.toFixed(1)}%
                            {typeof c.overall_delta === "number" && (
                              <span
                                className={`ml-1 text-[11px] ${
                                  c.overall_delta < -2
                                    ? "text-amber-700 dark:text-amber-300"
                                    : c.overall_delta > 0
                                    ? "text-emerald-700 dark:text-emerald-300"
                                    : "text-muted-foreground"
                                }`}
                              >
                                ({c.overall_delta >= 0 ? `+${c.overall_delta.toFixed(1)}` : c.overall_delta.toFixed(1)})
                              </span>
                            )}
                          </span>
                        ) : (
                          <span className="text-xs text-muted-foreground">Unscored</span>
                        )}
                      </td>

                      <td className="px-3 py-3.5">
                        <ScoreCell val={ps.knowledge} />
                      </td>
                      <td className="px-3 py-3.5">
                        <ScoreCell val={ps.reasoning} />
                      </td>
                      <td className="px-3 py-3.5">
                        <ScoreCell val={ps.coding ?? ps.instruction} />
                      </td>

                      <td className="px-3 py-3.5 font-mono text-xs text-muted-foreground">
                        {c.speed_metrics?.tokens_per_sec
                          ? `${c.speed_metrics.tokens_per_sec} tok/s`
                          : "—"}
                      </td>

                      <td className="px-6 py-3.5 text-right" onClick={(e) => e.stopPropagation()}>
                        {c.benchmarks_count === 0 ? (
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={launching || Boolean(runningEvalJob)}
                            onClick={() => launchBenchmark(c.model_version_id, "leaderboard_v2")}
                          >
                            Score
                          </Button>
                        ) : (
                          <Button
                            size="sm"
                            variant={active ? "default" : "outline"}
                            onClick={() => {
                              setSelection({ versionId: c.model_version_id, versionName: c.name });
                              router.push("/exports");
                            }}
                          >
                            Ship <ArrowRight className="h-3.5 w-3.5" />
                          </Button>
                        )}
                      </td>
                    </tr>
                  );
                })}

                {showBaselines &&
                  (catalog?.reference_baselines || []).map((ref: any) => (
                    <tr key={ref.id} className="bg-muted/25 text-muted-foreground">
                      <td className="px-6 py-3">
                        <div className="font-semibold text-foreground">{ref.name}</div>
                        <div className="text-xs">{ref.tier} · Published Reference</div>
                      </td>
                      <td className="px-3 py-3">
                        <Badge variant="outline">Reference</Badge>
                      </td>
                      <td className="px-3 py-3 font-mono text-xs font-bold text-foreground">
                        {ref.overall_score.toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 font-mono text-xs">{ref.pillar_scores.knowledge}%</td>
                      <td className="px-3 py-3 font-mono text-xs">{ref.pillar_scores.reasoning}%</td>
                      <td className="px-3 py-3 font-mono text-xs">{ref.pillar_scores.coding}%</td>
                      <td className="px-3 py-3">—</td>
                      <td className="px-6 py-3 text-right text-xs">Baseline</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {/* FOCUSED DETAIL FOR SELECTED CHECKPOINT */}
      {selectedCard && selectedDisplay && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <CardTitle>{selectedDisplay.title}</CardTitle>
                  <Badge variant="outline">{selectedDisplay.formatLabel}</Badge>
                </div>
                <CardDescription>
                  {selectedCard.readiness?.summary}
                  {selectedCard.quant_retention_pct
                    ? ` · Quantization Retention: ${selectedCard.quant_retention_pct}%`
                    : ""}
                </CardDescription>
              </div>
              <Button
                onClick={() => {
                  setSelection({
                    versionId: selectedCard.model_version_id,
                    versionName: selectedCard.name,
                  });
                  router.push("/exports");
                }}
              >
                <PackageOpen className="h-4 w-4" /> Distribute Checkpoint
              </Button>
            </div>
          </CardHeader>

          <CardContent className="space-y-4">
            {selectedCard.specializer_audit && (
              <div className="flex items-start gap-2.5 rounded-xl border border-emerald-600/30 bg-emerald-500/[0.08] p-4 text-sm">
                <ShieldCheck className="h-5 w-5 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
                <div>
                  <div className="font-semibold">
                    Specializer Auditor: {selectedCard.specializer_audit.verdict?.replace(/_/g, " ")}
                  </div>
                  <div className="text-xs text-muted-foreground mt-0.5">
                    {selectedCard.specializer_audit.summary}
                  </div>
                </div>
              </div>
            )}

            {selectedCard.regression_flagged && (
              <div className="flex items-center gap-2.5 rounded-xl border border-amber-600/30 bg-amber-500/10 p-4 text-sm text-amber-950 dark:text-amber-100">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>
                  <strong>Delta Notice (&gt;2.0 pt shift vs. base parent):</strong>{" "}
                  {selectedCard.regressions
                    .map(
                      (r: any) =>
                        `${catalog?.benchmarks?.[r.benchmark]?.label || r.benchmark} (${r.delta} pts)`
                    )
                    .join(" · ")}
                </span>
              </div>
            )}

            {Object.keys(selectedCard.saved_benchmarks || {}).length === 0 ? (
              <div className="rounded-xl border border-dashed border-border py-10 text-center space-y-3">
                <p className="text-sm text-muted-foreground">
                  No benchmark scores saved for this checkpoint yet.
                </p>
                <Button
                  onClick={() => launchBenchmark(selectedCard.model_version_id, "leaderboard_v2")}
                >
                  <Play className="h-4 w-4" /> Run Leaderboard Core Benchmarks
                </Button>
              </div>
            ) : (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {Object.entries(selectedCard.saved_benchmarks).map(([bk, b]: [string, any]) => (
                  <div
                    key={bk}
                    className="rounded-xl border border-border bg-muted/30 p-3.5 space-y-2"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-foreground">{b.label}</span>
                      <span className="font-mono font-bold text-foreground">
                        {Number(b.score).toFixed(1)}%
                        {typeof b.delta === "number" && (
                          <span
                            className={`ml-1 text-[11px] ${
                              b.delta < -2
                                ? "text-amber-700 dark:text-amber-300"
                                : b.delta > 0
                                ? "text-emerald-700 dark:text-emerald-300"
                                : "text-muted-foreground"
                            }`}
                          >
                            ({b.delta >= 0 ? `+${b.delta.toFixed(1)}` : b.delta.toFixed(1)})
                          </span>
                        )}
                      </span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-secondary">
                      <div
                        className={`h-full ${
                          b.delta < -2 ? "bg-amber-500" : "bg-emerald-600 dark:bg-emerald-400"
                        }`}
                        style={{ width: `${Math.min(Math.max(Number(b.score), 3), 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
