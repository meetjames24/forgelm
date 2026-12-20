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
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "—";
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${(bytes / 1024 ** 2).toFixed(0)} MB`;
}

function readinessVariant(tone: string): "success" | "warning" | "destructive" | "secondary" {
  if (tone === "success") return "success";
  if (tone === "warning") return "warning";
  if (tone === "destructive") return "destructive";
  return "secondary";
}

function ScoreCell({ val }: { val?: number | null }) {
  if (typeof val !== "number" || Number.isNaN(val)) {
    return <span className="text-muted-foreground">—</span>;
  }
  return <span className="font-mono font-semibold text-foreground">{val.toFixed(1)}%</span>;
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
      const preferred = cards.find((c: any) => c.benchmarks_count > 0) || cards[0];
      setSelectedId(preferred.model_version_id);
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
    () => scorecards.find((c) => c.model_version_id === selectedId) || scorecards[0] || null,
    [scorecards, selectedId]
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
      setMsg(`Scoring ${targetCard?.name || targetId}—scores save automatically to the table below.`);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setLaunching(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* CLEAN HEADER + FOCUSED ACTIONS */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold tracking-tight">4. Model Scorecards</h1>
          <p className="text-sm text-muted-foreground">
            Saved benchmark scores, parent comparisons, and Specializer Auditor verdicts for every local model.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            variant="outline"
            onClick={() => setShowBaselines((v) => !v)}
          >
            <Eye className="h-4 w-4" />
            {showBaselines ? "Hide Reference Models" : "Compare Reference Models"}
          </Button>
          <Link href="/arena">
            <Button variant="secondary">
              <Swords className="h-4 w-4" /> Blind Chat Arena
            </Button>
          </Link>
          <Button onClick={() => setShowRunner((v) => !v)}>
            <Plus className="h-4 w-4" /> {showRunner ? "Close Runner" : "Run Benchmark"}
          </Button>
        </div>
      </div>

      {msg && (
        <div className="rounded-xl border border-primary/40 bg-primary/10 px-4 py-3 text-sm font-medium">
          {msg}
        </div>
      )}

      {runningEvalJob && (
        <div className="flex items-center justify-between rounded-xl border-2 border-primary/40 bg-card p-4 text-sm">
          <div className="flex items-center gap-2.5">
            <Loader2 className="h-4 w-4 animate-spin text-primary" />
            <span>
              <strong>Benchmark Running:</strong> {runningEvalJob.name} ({runningEvalJob.current_step}/
              {runningEvalJob.total_steps})
            </span>
          </div>
          <span className="font-mono font-bold">{runningEvalJob.progress || 0}%</span>
        </div>
      )}

      {/* COLLAPSIBLE BENCHMARK RUNNER (DOES NOT CLUTTER PAGE UNLESS OPENED) */}
      {showRunner && (
        <Card className="border-2 border-primary/40">
          <CardHeader className="pb-4">
            <CardTitle>Run Industry Benchmark Suite</CardTitle>
            <CardDescription>
              Results merge permanently into the selected model&apos;s scorecard and automatically compare against its base model.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-4 md:grid-cols-3">
              <div className="space-y-1.5">
                <label className="text-sm font-semibold">Model</label>
                <select
                  value={selectedCard?.model_version_id || ""}
                  onChange={(e) => setSelectedId(e.target.value)}
                  className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  {scorecards.map((c) => (
                    <option key={c.model_version_id} value={c.model_version_id}>
                      {c.name} ({c.quant_format})
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1.5">
                <label className="text-sm font-semibold">Benchmark Suite</label>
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
                <label className="text-sm font-semibold">Evaluation Depth</label>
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

            <div className="flex items-center justify-between rounded-xl border border-border bg-muted/35 px-4 py-3 text-sm">
              <span className="text-muted-foreground">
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

      {/* PRIMARY VIEW: CLEAN HIGH-CONTRAST SCORECARDS TABLE */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle>Saved Model Readiness Matrix</CardTitle>
          <CardDescription>
            Click any model row to view its individual benchmark breakdown below.
          </CardDescription>
        </CardHeader>
        <CardContent className="p-0">
          <div className="overflow-x-auto border-t border-border">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border bg-muted/50 text-left text-xs font-bold uppercase text-muted-foreground">
                  <th className="px-6 py-3">Model</th>
                  <th className="px-3 py-3">Status</th>
                  <th className="px-3 py-3">Overall (vs Base)</th>
                  <th className="px-3 py-3">Knowledge</th>
                  <th className="px-3 py-3">Reasoning</th>
                  <th className="px-3 py-3">Code &amp; Tools</th>
                  <th className="px-3 py-3">Speed</th>
                  <th className="px-6 py-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {scorecards.map((c) => {
                  const active = c.model_version_id === selectedCard?.model_version_id;
                  const ps = c.pillar_scores || {};
                  return (
                    <tr
                      key={c.model_version_id}
                      onClick={() => {
                        setSelectedId(c.model_version_id);
                        setSelection({ versionId: c.model_version_id, versionName: c.name });
                      }}
                      className={`cursor-pointer transition-colors ${
                        active ? "bg-primary/10" : "hover:bg-muted/35"
                      }`}
                    >
                      <td className="px-6 py-3.5">
                        <div className="font-bold text-foreground">{c.name}</div>
                        <div className="text-xs text-muted-foreground">
                          {c.stage} · {c.quant_format} · {formatBytes(c.size_bytes)}
                          {c.specializer_audit && (
                            <span className="ml-2 font-semibold text-primary">
                              · Auditor: {c.specializer_audit.verdict?.replace(/_/g, " ")}
                            </span>
                          )}
                        </div>
                      </td>

                      <td className="px-3 py-3.5">
                        <Badge variant={readinessVariant(c.readiness?.tone)}>
                          {c.readiness?.label}
                        </Badge>
                      </td>

                      <td className="px-3 py-3.5">
                        {c.overall_score !== null ? (
                          <span className="font-mono font-bold">
                            {c.overall_score.toFixed(1)}%
                            {typeof c.overall_delta === "number" && (
                              <span
                                className={`ml-1.5 text-xs ${
                                  c.overall_delta < -2
                                    ? "text-red-700 dark:text-red-300"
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

                      <td className="px-3 py-3.5 font-mono text-xs font-medium">
                        {c.speed_metrics?.tokens_per_sec
                          ? `${c.speed_metrics.tokens_per_sec} tok/s`
                          : "—"}
                      </td>

                      <td className="px-6 py-3.5 text-right" onClick={(e) => e.stopPropagation()}>
                        {c.benchmarks_count === 0 ? (
                          <Button
                            size="sm"
                            variant="secondary"
                            disabled={launching || Boolean(runningEvalJob)}
                            onClick={() => launchBenchmark(c.model_version_id, "leaderboard_v2")}
                          >
                            Score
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
                            Ship <ArrowRight className="h-3.5 w-3.5" />
                          </Button>
                        )}
                      </td>
                    </tr>
                  );
                })}

                {showBaselines &&
                  (catalog?.reference_baselines || []).map((ref: any) => (
                    <tr key={ref.id} className="bg-muted/30 italic text-muted-foreground">
                      <td className="px-6 py-3">
                        <div className="font-semibold text-foreground">{ref.name}</div>
                        <div className="text-xs">{ref.tier} · Published Reference</div>
                      </td>
                      <td className="px-3 py-3">
                        <Badge variant="outline">Reference</Badge>
                      </td>
                      <td className="px-3 py-3 font-mono font-bold text-foreground">
                        {ref.overall_score.toFixed(1)}%
                      </td>
                      <td className="px-3 py-3 font-mono">{ref.pillar_scores.knowledge}%</td>
                      <td className="px-3 py-3 font-mono">{ref.pillar_scores.reasoning}%</td>
                      <td className="px-3 py-3 font-mono">{ref.pillar_scores.coding}%</td>
                      <td className="px-3 py-3">—</td>
                      <td className="px-6 py-3 text-right text-xs">Baseline</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>

      {/* CLEAN FOCUSED DETAIL FOR SELECTED MODEL */}
      {selectedCard && (
        <Card>
          <CardHeader className="pb-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <CardTitle>{selectedCard.name}</CardTitle>
                <CardDescription>
                  {selectedCard.readiness?.summary}
                  {selectedCard.quant_retention_pct
                    ? ` · Quantization Accuracy Retention: ${selectedCard.quant_retention_pct}%`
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
                <PackageOpen className="h-4 w-4" /> Distribute This Model
              </Button>
            </div>
          </CardHeader>

          <CardContent className="space-y-4">
            {selectedCard.specializer_audit && (
              <div className="flex items-start gap-2.5 rounded-xl border border-primary/40 bg-primary/10 p-4 text-sm">
                <ShieldCheck className="h-5 w-5 text-primary shrink-0 mt-0.5" />
                <div>
                  <div className="font-bold">
                    Specializer Auditor: {selectedCard.specializer_audit.verdict?.replace(/_/g, " ")}
                  </div>
                  <div className="text-xs text-muted-foreground mt-0.5">
                    {selectedCard.specializer_audit.summary}
                  </div>
                </div>
              </div>
            )}

            {selectedCard.regression_flagged && (
              <div className="flex items-center gap-2.5 rounded-xl border border-red-600/40 bg-red-500/15 p-4 text-sm text-red-900 dark:text-red-200">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>
                  <strong>Regression Warning (&gt;2.0 pt drop vs. base):</strong>{" "}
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
              <div className="rounded-xl border border-dashed border-border py-8 text-center space-y-3">
                <p className="text-sm text-muted-foreground">No saved benchmark scores yet.</p>
                <Button onClick={() => launchBenchmark(selectedCard.model_version_id, "leaderboard_v2")}>
                  <Play className="h-4 w-4" /> Run Leaderboard Core Benchmarks
                </Button>
              </div>
            ) : (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {Object.entries(selectedCard.saved_benchmarks).map(([bk, b]: [string, any]) => (
                  <div key={bk} className="rounded-xl border border-border bg-muted/30 p-3.5 space-y-2">
                    <div className="flex items-center justify-between text-sm">
                      <span className="font-bold">{b.label}</span>
                      <span className="font-mono font-bold">
                        {Number(b.score).toFixed(1)}%
                        {typeof b.delta === "number" && (
                          <span
                            className={`ml-1 text-xs ${
                              b.delta < -2
                                ? "text-red-700 dark:text-red-300"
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
                    <div className="h-2 w-full overflow-hidden rounded-full bg-secondary">
                      <div
                        className={`h-full ${b.delta < -2 ? "bg-red-500" : "bg-primary"}`}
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
