"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { Activity, ChevronDown, ChevronUp, Play, Sliders } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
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
    desc: "Teach domain knowledge, Q&A, or strict formatting (fast & memory-efficient).",
  },
  {
    id: "pref_dpo",
    recipeType: "preference",
    subMethod: "dpo",
    title: "Preference Alignment (DPO)",
    desc: "Tune tone, judgment, or refusal boundaries using chosen-vs-rejected pairs.",
  },
  {
    id: "rl_grpo",
    recipeType: "grpo",
    subMethod: "grpo",
    title: "Reinforcement Learning (GRPO)",
    desc: "Train verifiable math, code, or JSON accuracy with Python reward functions.",
  },
  {
    id: "merge_slerp",
    recipeType: "merge",
    subMethod: "slerp",
    title: "Weight Merge (SLERP)",
    desc: "Blend two compatible checkpoints without GPU training steps.",
  },
];

export default function RecipesPage() {
  const router = useRouter();
  const { selection } = useWorkflow();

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
    const pulled = mRes.items || [];
    setModels(pulled);
    setDatasets(dRes);
    setRecipes(rRes);
    if (!modelId && pulled.length > 0) setModelId(pulled[0].id);
    if (!datasetId && dRes.length > 0) setDatasetId(dRes[0].id);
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

  const selectGoal = (g: (typeof GOAL_PRESETS)[number]) => {
    setGoalId(g.id);
    setRecipeType(g.recipeType);
    setSubMethod(g.subMethod);
  };

  const buildPayload = () => {
    const shortModel = (modelId || "model").split("/").pop();
    return {
      name: name.trim() || `${shortModel} ${recipeType.toUpperCase()} (${subMethod})`,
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
          <h1 className="text-2xl font-extrabold tracking-tight">3. Train Model</h1>
          <p className="text-sm text-muted-foreground">
            Pick your base model, dataset, and goal—ForgeLM selects the optimal engine automatically.
          </p>
        </div>

        <Link href="/jobs">
          <Button variant="outline">
            <Activity className="h-4 w-4 text-primary" /> Live &amp; Completed Runs
          </Button>
        </Link>
      </div>

      {msg && (
        <div className="rounded-xl border border-red-600/40 bg-red-500/15 px-4 py-3 text-sm font-medium text-red-900 dark:text-red-200">
          {msg}
        </div>
      )}

      {/* SINGLE FOCUSED TRAINING CARD */}
      <Card>
        <CardHeader className="pb-4">
          <CardTitle>Configure Training Run</CardTitle>
          <CardDescription>
            Standard defaults work cleanly out of the box. Open Advanced Options below only if you want custom hyperparameters or raw YAML.
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-5">
          <div className="grid gap-4 md:grid-cols-2">
            {recipeType !== "pretrain" && (
              <div className="space-y-1.5">
                <label className="text-sm font-semibold">1. Base Model</label>
                <select
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id} ({m.params_b}B)
                    </option>
                  ))}
                </select>
              </div>
            )}

            {recipeType !== "merge" && (
              <div className="space-y-1.5">
                <label className="text-sm font-semibold">2. Training Dataset</label>
                <select
                  value={datasetId}
                  onChange={(e) => setDatasetId(e.target.value)}
                  className="flex h-10 w-full rounded-lg border border-input bg-card px-3 text-sm font-medium"
                >
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.name} ({d.train_rows} train / {d.val_rows} val · {d.format})
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          <div className="space-y-2">
            <label className="text-sm font-semibold">3. Training Goal</label>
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
                        ? "border-2 border-primary bg-primary/10 shadow-sm"
                        : "border-border bg-muted/25 hover:bg-muted/50"
                    }`}
                  >
                    <div className="font-bold text-sm text-foreground">{g.title}</div>
                    <p className="mt-1 text-xs text-muted-foreground">{g.desc}</p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* PROGRESSIVE DISCLOSURE FOR ADVANCED KNOBS & RAW YAML */}
          <div className="rounded-xl border border-border bg-muted/25">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-3 text-sm font-semibold text-foreground"
            >
              <span className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-muted-foreground" />
                Advanced Options &amp; Raw YAML (Steps, Learning Rate, Cloud GPU, Pretrain/Distill)
              </span>
              {showAdvanced ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>

            {showAdvanced && (
              <div className="space-y-4 border-t border-border p-4">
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
                      <option value="local-mlx">This Apple Silicon Mac ($0.00)</option>
                      <option value="cloud-skypilot">Cloud GPU via SkyPilot (Budget-Gated)</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Custom Run Label (Optional)</label>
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
                    <pre className="max-h-56 overflow-auto rounded-lg border border-border bg-card p-3 font-mono text-xs text-foreground">
                      {yamlPreview}
                    </pre>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* PRIMARY ACTION FOOTER */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-border pt-4">
            <div className="text-sm">
              Selected Engine: <Badge variant="secondary">{autoEngine}</Badge>{" "}
              <span className="text-muted-foreground ml-1">
                ({computeTarget === "local-mlx" ? "Free on local Metal GPU" : "Requires budget confirmation"})
              </span>
            </div>

            <Button size="lg" onClick={handleSaveAndLaunch} disabled={busy}>
              <Play className="h-4 w-4" />
              {busy ? "Launching..." : "Start Training"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {/* COMPACT SAVED RECIPES LIST (ONLY IF ANY EXIST, MAX 5) */}
      {recipes.length > 0 && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm">Recent Saved Recipes</CardTitle>
          </CardHeader>
          <CardContent className="p-0">
            <div className="divide-y divide-border border-t border-border">
              {recipes.slice(0, 5).map((r) => (
                <div
                  key={r.id}
                  className="flex items-center justify-between px-6 py-3 text-sm hover:bg-muted/30"
                >
                  <div>
                    <span className="font-semibold">{r.name}</span>
                    <span className="ml-2 text-xs text-muted-foreground">
                      v{r.version} · {r.recipe_type}/{r.sub_method} · {r.auto_engine}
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
