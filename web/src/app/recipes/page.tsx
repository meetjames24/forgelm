"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Activity, Check, ChevronDown, ChevronUp, Play, Sliders } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { formatDatasetDisplay, formatModelDisplay, formatParams } from "@/lib/format";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const GOAL_PRESETS = [
  {
    id: "sft_lora",
    recipeType: "sft",
    subMethod: "lora",
    title: "Instruction Fine-Tune (LoRA)",
    desc: "Teach domain knowledge, Q&A, or structured formatting with fast adapter weights.",
  },
  {
    id: "pref_dpo",
    recipeType: "preference",
    subMethod: "dpo",
    title: "Preference Alignment (DPO)",
    desc: "Shape tone, judgment, or refusal behavior from chosen vs. rejected pairs.",
  },
  {
    id: "rl_grpo",
    recipeType: "grpo",
    subMethod: "grpo",
    title: "Reinforcement Learning (GRPO)",
    desc: "Optimize verifiable math, code, or JSON accuracy with Python reward functions.",
  },
  {
    id: "merge_slerp",
    recipeType: "merge",
    subMethod: "slerp",
    title: "Weight Merge (SLERP)",
    desc: "Blend two compatible checkpoints smoothly without running gradient steps.",
  },
];

export default function RecipesPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [models, setModels] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [recipes, setRecipes] = useState<any[]>([]);

  const [goalId, setGoalId] = useState<string>("sft_lora");
  const [recipeType, setRecipeType] = useState<string>("sft");
  const [subMethod, setSubMethod] = useState<string>("lora");
  const [modelId, setModelId] = useState<string>(selection.modelId || "");
  const [datasetId, setDatasetId] = useState<string>(selection.datasetId || "");
  const [computeTarget, setComputeTarget] = useState<string>("local-mlx");
  const [maxSteps, setMaxSteps] = useState<string>("40");
  const [lr, setLr] = useState<string>("0.0002");
  const [name, setName] = useState<string>("");
  const [autoEngine, setAutoEngine] = useState<string>("mlx-tune");

  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);
  const [yamlPreview, setYamlPreview] = useState<string>("");
  const [busy, setBusy] = useState<boolean>(false);
  const [msg, setMsg] = useState<string>("");

  const reload = async () => {
    const [mRes, dRes, rRes] = await Promise.all([
      apiFetch("/api/models?pulled_only=true&limit=100"),
      apiFetch("/api/datasets"),
      apiFetch("/api/recipes"),
    ]);
    const pulled = (mRes.items || []).filter((m: any) => !/nvfp4/i.test(m.id));
    setModels(pulled);
    setDatasets(dRes);
    setRecipes(rRes);
    if (!modelId && pulled.length > 0) setModelId(pulled[0].id);
    if (!datasetId && dRes.length > 0) {
      const preferred =
        dRes.find((d: any) => /alpaca|ultrachat/i.test(d.name)) ||
        dRes.find((d: any) => d.format === "chatml" || d.format === "alpaca") ||
        dRes[0];
      setDatasetId(preferred.id);
    }
  };

  useEffect(() => {
    reload().catch(() => {});
  }, []);

  useEffect(() => {
    apiFetch(
      `/api/recipes/auto-engine?recipe_type=${recipeType}&sub_method=${subMethod}&compute_target=${computeTarget}&gpu_count=1`
    )
      .then((res) => setAutoEngine(res.auto_engine))
      .catch(() => {});
  }, [recipeType, subMethod, computeTarget]);

  const orderedDatasets = useMemo(() => {
    return [...datasets].sort((a, b) => {
      const aInst = a.format === "chatml" || a.format === "alpaca" ? 1 : 0;
      const bInst = b.format === "chatml" || b.format === "alpaca" ? 1 : 0;
      if (aInst !== bInst) return bInst - aInst;
      return (b.train_rows || 0) - (a.train_rows || 0);
    });
  }, [datasets]);

  const selectGoal = (g: (typeof GOAL_PRESETS)[number]) => {
    setGoalId(g.id);
    setRecipeType(g.recipeType);
    setSubMethod(g.subMethod);
  };

  const buildPayload = () => {
    const cleanModel = formatModelDisplay(modelId || "Model").title;
    return {
      name: name.trim() || `${cleanModel} · ${recipeType.toUpperCase()} (${subMethod})`,
      recipe_type: recipeType,
      sub_method: subMethod,
      model_id: recipeType === "pretrain" ? null : modelId,
      dataset_id: recipeType === "merge" ? null : datasetId || null,
      compute_target: computeTarget,
      hyperparams: {
        max_steps: parseInt(maxSteps, 10) || 40,
        learning_rate: parseFloat(lr) || 2e-4,
      },
    };
  };

  const handleSaveAndLaunch = async () => {
    setBusy(true);
    setMsg("");
    try {
      const rec = await apiFetch("/api/recipes", {
        method: "POST",
        body: JSON.stringify(buildPayload()),
      });
      await apiFetch("/api/jobs/launch", {
        method: "POST",
        body: JSON.stringify({ recipe_id: rec.id }),
      });
      router.push("/jobs");
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  const handlePreviewYaml = async () => {
    setBusy(true);
    try {
      const rec = await apiFetch("/api/recipes", {
        method: "POST",
        body: JSON.stringify(buildPayload()),
      });
      setYamlPreview(rec.yaml_content);
      setShowAdvanced(true);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-foreground">Train Model</h1>
          <p className="mt-0.5 text-sm text-muted-foreground">
            Choose a base model, dataset, and adaptation method—ForgeLM routes to the optimal training engine automatically.
          </p>
        </div>

        <Link href="/jobs">
          <Button variant="outline">
            <Activity className="h-4 w-4" /> Training Monitor &amp; Logs
          </Button>
        </Link>
      </div>

      {msg && (
        <div className="rounded-xl border border-rose-600/30 bg-rose-500/10 px-4 py-3 text-sm font-medium text-rose-900 dark:text-rose-200">
          {msg}
        </div>
      )}

      {/* FOCUSED TRAINING BUILDER */}
      <Card>
        <CardHeader className="pb-4">
          <CardTitle>Training Configuration</CardTitle>
          <CardDescription>
            Sensible defaults are pre-configured for Apple Silicon unified memory. Expand Advanced Options for custom hyperparameters or raw YAML.
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-6">
          <div className="grid gap-5 lg:grid-cols-2">
            {recipeType !== "pretrain" && (
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                    1. Base Model
                  </label>
                  <Link href="/models" className="text-xs font-semibold text-foreground hover:underline">
                    Browse Catalog
                  </Link>
                </div>
                <div className="space-y-2">
                  {models.map((m) => {
                    const active = modelId === m.id;
                    const disp = formatModelDisplay(m.id);
                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => {
                          setModelId(m.id);
                          setSelection({ modelId: m.id });
                        }}
                        className={`flex w-full items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-all ${
                          active
                            ? "border-primary bg-muted/60 ring-1 ring-primary"
                            : "border-border bg-card hover:bg-muted/35"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="text-sm font-semibold text-foreground truncate">
                            {disp.title}
                          </div>
                          <div className="text-xs text-muted-foreground font-mono truncate">
                            {m.id}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <Badge variant="secondary">{formatParams(m.params_b)}</Badge>
                          <Badge variant="outline">{disp.formatLabel}</Badge>
                          {active && (
                            <span className="ml-1 inline-flex h-5 w-5 items-center justify-center rounded-full bg-primary text-primary-foreground">
                              <Check className="h-3 w-3" />
                            </span>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {recipeType !== "merge" && (
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                    2. Training Dataset
                  </label>
                  <Link href="/datasets" className="text-xs font-semibold text-foreground hover:underline">
                    + Import Dataset
                  </Link>
                </div>
                <div className="space-y-2 max-h-[215px] overflow-y-auto pr-0.5">
                  {orderedDatasets.map((d) => {
                    const active = datasetId === d.id;
                    const disp = formatDatasetDisplay(d);
                    return (
                      <button
                        key={d.id}
                        type="button"
                        onClick={() => {
                          setDatasetId(d.id);
                          setSelection({ datasetId: d.id, datasetName: d.name });
                        }}
                        className={`flex w-full items-center justify-between gap-3 rounded-xl border px-3.5 py-2.5 text-left transition-all ${
                          active
                            ? "border-primary bg-muted/60 ring-1 ring-primary"
                            : "border-border bg-card hover:bg-muted/35"
                        }`}
                      >
                        <div className="min-w-0">
                          <div className="text-sm font-semibold text-foreground truncate">
                            {disp.title}
                          </div>
                          <div className="text-xs text-muted-foreground truncate">
                            {d.train_rows} train / {d.val_rows} val rows
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5 shrink-0">
                          <Badge variant="outline">{d.format}</Badge>
                          {active && (
                            <span className="ml-1 inline-flex h-5 w-5 items-center justify-center rounded-full bg-primary text-primary-foreground">
                              <Check className="h-3 w-3" />
                            </span>
                          )}
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </div>

          <div className="space-y-2">
            <label className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
              3. Adaptation Method
            </label>
            <div className="grid gap-3 sm:grid-cols-2">
              {GOAL_PRESETS.map((g) => {
                const active = goalId === g.id;
                return (
                  <button
                    key={g.id}
                    type="button"
                    onClick={() => selectGoal(g)}
                    className={`rounded-xl border p-4 text-left transition-all ${
                      active
                        ? "border-primary bg-muted/50 ring-1 ring-primary"
                        : "border-border bg-card hover:bg-muted/35"
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-sm text-foreground">{g.title}</span>
                      {active && (
                        <span className="inline-flex h-5 w-5 items-center justify-center rounded-full bg-primary text-primary-foreground">
                          <Check className="h-3 w-3" />
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-xs text-muted-foreground leading-relaxed">{g.desc}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* PROGRESSIVE DISCLOSURE FOR ADVANCED KNOBS & RAW YAML */}
          <div className="rounded-xl border border-border bg-muted/30">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-3 text-xs font-semibold text-foreground"
            >
              <span className="flex items-center gap-2">
                <Sliders className="h-3.5 w-3.5 text-muted-foreground" />
                Advanced Hyperparameters, Cloud GPU Target &amp; Versioned YAML
              </span>
              {showAdvanced ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>

            {showAdvanced && (
              <div className="space-y-4 border-t border-border p-4 bg-card rounded-b-xl">
                <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Recipe Type</label>
                    <select
                      value={recipeType}
                      onChange={(e) => setRecipeType(e.target.value)}
                      className="flex h-9 w-full rounded-lg border border-input bg-card px-2.5 text-sm"
                    >
                      <option value="sft">SFT</option>
                      <option value="preference">Preference (DPO/ORPO)</option>
                      <option value="grpo">RL (GRPO)</option>
                      <option value="pretrain">Pretrain from Scratch</option>
                      <option value="cpt">Continued Pretraining</option>
                      <option value="distill">Distillation</option>
                      <option value="merge">Weight Merge</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Sub-Method</label>
                    <select
                      value={subMethod}
                      onChange={(e) => setSubMethod(e.target.value)}
                      className="flex h-9 w-full rounded-lg border border-input bg-card px-2.5 text-sm"
                    >
                      <option value="lora">LoRA (16-bit)</option>
                      <option value="qlora">QLoRA (4-bit)</option>
                      <option value="full">Full Weights</option>
                      <option value="dpo">DPO</option>
                      <option value="orpo">ORPO</option>
                      <option value="grpo">GRPO</option>
                      <option value="slerp">SLERP Merge</option>
                      <option value="ties">TIES Merge</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Training Steps</label>
                    <Input
                      className="h-9"
                      value={maxSteps}
                      onChange={(e) => setMaxSteps(e.target.value)}
                    />
                  </div>

                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Learning Rate</label>
                    <Input className="h-9" value={lr} onChange={(e) => setLr(e.target.value)} />
                  </div>
                </div>

                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Compute Target</label>
                    <select
                      value={computeTarget}
                      onChange={(e) => setComputeTarget(e.target.value)}
                      className="flex h-9 w-full rounded-lg border border-input bg-card px-2.5 text-sm"
                    >
                      <option value="local-mlx">This Apple Silicon Mac (Free · Local Metal)</option>
                      <option value="cloud-skypilot">Cloud GPU via SkyPilot (Budget-Gated)</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Run Label (Optional)</label>
                    <Input
                      className="h-9"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder="Auto-named from model & method"
                    />
                  </div>
                </div>

                <div className="space-y-2">
                  <Button size="sm" variant="outline" onClick={handlePreviewYaml} disabled={busy}>
                    Generate Versioned YAML Preview
                  </Button>
                  {yamlPreview && (
                    <pre className="max-h-56 overflow-auto rounded-lg border border-border bg-muted/40 p-3 font-mono text-xs text-foreground">
                      {yamlPreview}
                    </pre>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* PRIMARY ACTION FOOTER */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-border pt-4">
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <span>Auto-Selected Engine:</span>
              <Badge variant="secondary">{autoEngine}</Badge>
              <span>·</span>
              <span>
                {computeTarget === "local-mlx"
                  ? "Local Metal GPU ($0.00)"
                  : "SkyPilot Cloud (Requires confirmation)"}
              </span>
            </div>

            <Button size="lg" onClick={handleSaveAndLaunch} disabled={busy}>
              <Play className="h-4 w-4" />
              {busy ? "Launching..." : "Start Training Run"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* CLEAN SAVED RECIPES LIST */}
      {recipes.length > 0 && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle>Saved Recipes ({recipes.length})</CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <div className="divide-y divide-border border-t border-border">
              {recipes.slice(0, 6).map((r) => (
                <div
                  key={r.id}
                  className="flex items-center justify-between px-6 py-3 text-sm hover:bg-muted/30"
                >
                  <div className="flex items-center gap-2.5">
                    <span className="font-semibold text-foreground">{r.name}</span>
                    <Badge variant="outline">
                      {r.recipe_type}/{r.sub_method}
                    </Badge>
                    <span className="text-xs text-muted-foreground">
                      v{r.version} · {r.auto_engine}
                    </span>
                  </div>
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={async () => {
                      await apiFetch("/api/jobs/launch", {
                        method: "POST",
                        body: JSON.stringify({ recipe_id: r.id }),
                      });
                      router.push("/jobs");
                    }}
                  >
                    Re-Run
                  </Button>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
