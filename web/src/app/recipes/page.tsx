"use client";

import React, { useEffect, useState } from "react";
import { ArrowRight, Cpu, Play, Save } from "lucide-react";
import { useRouter } from "next/navigation";
import { apiFetch } from "@/lib/api";
import { useWorkflow } from "@/lib/workflow-context";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";

const RECIPE_TYPES = [
  { value: "sft", label: "Supervised Fine-Tuning (SFT — Teach instructions / Q&A)" },
  { value: "preference", label: "Preference Tuning (DPO / ORPO / KTO / SimPO)" },
  { value: "grpo", label: "Reinforcement Learning (GRPO with Python Reward)" },
  { value: "cpt", label: "Continued Pretraining (CPT — Learn raw domain documents)" },
  { value: "distill", label: "Distillation (Teacher Model → Student SFT)" },
  { value: "pretrain", label: "Pretrain from Scratch (LitGPT 10M–1B, no base model)" },
  { value: "merge", label: "Weight Merging (Linear / SLERP / TIES / DARE)" },
];

const SUB_METHODS: Record<string, string[]> = {
  pretrain: ["full"],
  cpt: ["lora", "qlora", "full"],
  sft: ["lora", "qlora", "full"],
  preference: ["dpo", "orpo", "kto", "simpo"],
  grpo: ["grpo"],
  distill: ["lora", "qlora"],
  merge: ["slerp", "linear", "ties", "dare"],
};

export default function RecipesPage() {
  const router = useRouter();
  const { selection, setSelection } = useWorkflow();

  const [recipes, setRecipes] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);

  const [name, setName] = useState("");
  const [recipeType, setRecipeType] = useState("sft");
  const [subMethod, setSubMethod] = useState("lora");
  const [modelId, setModelId] = useState(selection.modelId || "HuggingFaceTB/SmolLM2-135M");
  const [datasetId, setDatasetId] = useState(selection.datasetId || "");
  const [computeTarget, setComputeTarget] = useState("local-mlx");
  const [gpuCount, setGpuCount] = useState("1");
  const [autoEngine, setAutoEngine] = useState("mlx-tune");
  const [engineOverride, setEngineOverride] = useState("");
  const [maxSteps, setMaxSteps] = useState("40");
  const [lr, setLr] = useState("0.0002");
  const [sizePreset, setSizePreset] = useState("10M");
  const [customTokenizer, setCustomTokenizer] = useState(true);
  const [rewardName, setRewardName] = useState("exact_match");
  const [rewardCode, setRewardCode] = useState("");

  const [selectedRecipe, setSelectedRecipe] = useState<any>(null);
  const [yamlDraft, setYamlDraft] = useState("");
  const [msg, setMsg] = useState("");

  const reload = async () => {
    const [r, m, d] = await Promise.all([
      apiFetch("/api/recipes"),
      apiFetch("/api/models?pulled_only=true&limit=200"),
      apiFetch("/api/datasets"),
    ]);
    setRecipes(r);
    setModels(m.items || []);
    const cleanDs = (d || []).filter((x: any) => !String(x.name).includes("Test"));
    setDatasets(cleanDs);
    if (!datasetId && cleanDs.length > 0) {
      const picked = selection.datasetId
        ? cleanDs.find((x: any) => x.id === selection.datasetId) || cleanDs[0]
        : cleanDs[0];
      setDatasetId(picked.id);
    }
  };

  useEffect(() => {
    if (selection.modelId) setModelId(selection.modelId);
    if (selection.datasetId) setDatasetId(selection.datasetId);
  }, [selection.modelId, selection.datasetId]);

  useEffect(() => {
    const shortModel = (modelId || "scratch").split("/").pop();
    setName(`${shortModel} ${recipeType.toUpperCase()} (${subMethod})`);
  }, [modelId, recipeType, subMethod]);

  useEffect(() => {
    reload().catch(() => {});
  }, []);

  useEffect(() => {
    const allowed = SUB_METHODS[recipeType] || ["lora"];
    if (!allowed.includes(subMethod)) setSubMethod(allowed[0]);
  }, [recipeType, subMethod]);

  useEffect(() => {
    apiFetch(
      `/api/recipes/auto-engine?recipe_type=${recipeType}&sub_method=${subMethod}&compute_target=${computeTarget}&gpu_count=${gpuCount}`
    )
      .then((res) => setAutoEngine(res.auto_engine))
      .catch(() => {});
  }, [recipeType, subMethod, computeTarget, gpuCount]);

  const buildRecipePayload = () => {
    const hp: any = {
      max_steps: parseInt(maxSteps, 10) || 40,
      learning_rate: parseFloat(lr) || 2e-4,
      gpu_count: parseInt(gpuCount, 10) || 1,
    };
    if (recipeType === "pretrain") {
      hp.size_preset = sizePreset;
      hp.custom_tokenizer = customTokenizer;
    }
    if (recipeType === "grpo") {
      hp.reward_name = rewardName;
      hp.reward_code = rewardCode;
    }
    return {
      name: name || "Custom Training Recipe",
      recipe_type: recipeType,
      sub_method: subMethod,
      model_id: recipeType === "pretrain" ? null : modelId,
      dataset_id: datasetId || null,
      compute_target: computeTarget,
      engine_override: engineOverride || null,
      hyperparams: hp,
    };
  };

  const handleCreateOnly = async () => {
    setMsg("");
    try {
      const rec = await apiFetch("/api/recipes", {
        method: "POST",
        body: JSON.stringify(buildRecipePayload()),
      });
      setSelectedRecipe(rec);
      setYamlDraft(rec.yaml_content);
      setSelection({ recipeId: rec.id, recipeName: rec.name });
      setMsg(`Saved recipe "${rec.name}" (v${rec.version}). Review YAML on the right or click Launch!`);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const handleCreateAndLaunch = async () => {
    setMsg("");
    try {
      const rec = await apiFetch("/api/recipes", {
        method: "POST",
        body: JSON.stringify(buildRecipePayload()),
      });
      setSelection({ recipeId: rec.id, recipeName: rec.name });
      await apiFetch("/api/jobs/launch", {
        method: "POST",
        body: JSON.stringify({ recipe_id: rec.id }),
      });
      router.push("/jobs");
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const handleSaveYaml = async () => {
    if (!selectedRecipe) return;
    try {
      const rec = await apiFetch(`/api/recipes/${selectedRecipe.id}`, {
        method: "PUT",
        body: JSON.stringify({ yaml_content: yamlDraft }),
      });
      setSelectedRecipe(rec);
      setYamlDraft(rec.yaml_content);
      setMsg(`Saved version v${rec.version} of ${rec.name}.`);
      await reload();
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  const handleLaunch = async (recipeId: string) => {
    try {
      await apiFetch("/api/jobs/launch", {
        method: "POST",
        body: JSON.stringify({ recipe_id: recipeId }),
      });
      router.push("/jobs");
    } catch (e: any) {
      setMsg(e.message);
    }
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-primary/30 bg-primary/5 p-4">
        <div className="text-xs font-bold uppercase tracking-wider text-primary">
          Recipes · Configure Training Method &amp; Launch
        </div>
        <h1 className="mt-1 text-xl font-bold tracking-tight">
          Pre-filled with Your Model &amp; Dataset — Choose Method &amp; Launch
        </h1>
        <p className="mt-1 text-xs text-muted-foreground max-w-3xl">
          ForgeLM automatically picks the right engine (<strong>mlx-tune</strong> on your M1 Mac,{" "}
          <strong>Unsloth</strong> on 1 rented GPU, <strong>LLaMA-Factory</strong> on multi-GPU, or{" "}
          <strong>LitGPT</strong> for scratch pretraining). Click{" "}
          <strong>Save &amp; Launch Training → Step 4</strong> to begin immediately.
        </p>
      </div>

      {msg && (
        <div className="rounded-lg border border-primary/30 bg-primary/10 px-4 py-2 text-xs">
          {msg}
        </div>
      )}

      <div className="grid gap-6 xl:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Guided Recipe Builder</CardTitle>
            <CardDescription>Carries forward your selected Model and Dataset</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3.5 text-xs">
            <div>
              <label className="text-muted-foreground font-medium">1. What kind of training?</label>
              <select
                value={recipeType}
                onChange={(e) => setRecipeType(e.target.value)}
                className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-2"
              >
                {RECIPE_TYPES.map((t) => (
                  <option key={t.value} value={t.value}>
                    {t.label}
                  </option>
                ))}
              </select>
            </div>

            {recipeType === "pretrain" ? (
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-muted-foreground font-medium">2. Scratch Model Size</label>
                  <select
                    value={sizePreset}
                    onChange={(e) => setSizePreset(e.target.value)}
                    className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-2"
                  >
                    {["10M", "30M", "125M", "350M", "1B"].map((s) => (
                      <option key={s} value={s}>
                        {s} parameters
                      </option>
                    ))}
                  </select>
                </div>
                <label className="flex items-center gap-2 pt-5">
                  <input
                    type="checkbox"
                    checked={customTokenizer}
                    onChange={(e) => setCustomTokenizer(e.target.checked)}
                  />
                  Train Custom BPE Tokenizer on Dataset
                </label>
              </div>
            ) : (
              <div>
                <label className="text-muted-foreground font-medium">
                  2. Base Model (Ready on Your Mac)
                </label>
                <select
                  value={modelId}
                  onChange={(e) => {
                    setModelId(e.target.value);
                    setSelection({ modelId: e.target.value });
                  }}
                  className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-2"
                >
                  {models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id} ({m.params_b}B · Ready on Disk)
                    </option>
                  ))}
                  {!models.some((m) => m.id === modelId) && modelId && (
                    <option value={modelId}>{modelId} (Pull on Step 1 first for local runs)</option>
                  )}
                </select>
              </div>
            )}

            <div>
              <label className="text-muted-foreground font-medium">3. Training Dataset</label>
              <select
                value={datasetId}
                onChange={(e) => setDatasetId(e.target.value)}
                className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-2"
              >
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.format} · {d.train_rows} train / {d.val_rows} val rows)
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="text-muted-foreground font-medium">Method</label>
                <select
                  value={subMethod}
                  onChange={(e) => setSubMethod(e.target.value)}
                  className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-2"
                >
                  {(SUB_METHODS[recipeType] || ["lora"]).map((m) => (
                    <option key={m} value={m}>
                      {m.toUpperCase()}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-muted-foreground font-medium">Where to Run</label>
                <select
                  value={computeTarget}
                  onChange={(e) => setComputeTarget(e.target.value)}
                  className="mt-1 flex h-9 w-full rounded-md border border-input bg-background px-2"
                >
                  <option value="local-mlx">This M1 Mac ($0.00)</option>
                  <option value="cloud-skypilot">Cloud GPU (SkyPilot)</option>
                </select>
              </div>
              <div>
                <label className="text-muted-foreground font-medium">Cloud GPUs</label>
                <Input
                  className="mt-1"
                  value={gpuCount}
                  onChange={(e) => setGpuCount(e.target.value)}
                  disabled={computeTarget === "local-mlx"}
                />
              </div>
            </div>

            <div className="rounded-md border border-primary/30 bg-primary/5 p-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-primary" />
                <span>
                  Selected Engine: <strong className="text-primary">{engineOverride || autoEngine}</strong>{" "}
                  <span className="text-muted-foreground">({engineOverride ? "manual" : "auto"})</span>
                </span>
              </div>
              <select
                value={engineOverride}
                onChange={(e) => setEngineOverride(e.target.value)}
                className="h-7 rounded border border-input bg-background px-2 text-xs"
              >
                <option value="">Auto ({autoEngine})</option>
                <option value="mlx-tune">Override: mlx-tune</option>
                <option value="litgpt">Override: litgpt</option>
                <option value="unsloth">Override: unsloth</option>
                <option value="llama-factory">Override: llama-factory</option>
                <option value="axolotl">Override: axolotl</option>
                <option value="mergekit">Override: mergekit</option>
              </select>
            </div>

            <div className="grid grid-cols-3 gap-3">
              <div>
                <label className="text-muted-foreground font-medium">Recipe Label</label>
                <Input className="mt-1" value={name} onChange={(e) => setName(e.target.value)} />
              </div>
              <div>
                <label className="text-muted-foreground font-medium">Training Steps</label>
                <Input className="mt-1" value={maxSteps} onChange={(e) => setMaxSteps(e.target.value)} />
              </div>
              <div>
                <label className="text-muted-foreground font-medium">Learning Rate</label>
                <Input className="mt-1" value={lr} onChange={(e) => setLr(e.target.value)} />
              </div>
            </div>

            {recipeType === "grpo" && (
              <div className="space-y-2 border-t border-border pt-2">
                <label className="text-muted-foreground font-medium">GRPO Python Reward Function</label>
                <select
                  value={rewardName}
                  onChange={(e) => setRewardName(e.target.value)}
                  className="flex h-8 w-full rounded-md border border-input bg-background px-2"
                >
                  <option value="exact_match">exact_match (built-in)</option>
                  <option value="xml_reasoning_tags">xml_reasoning_tags (&lt;think&gt;/&lt;answer&gt;)</option>
                  <option value="clinical_abstention">clinical_abstention (medical safety escalation)</option>
                </select>
                <textarea
                  rows={3}
                  placeholder="Optional custom Python: def reward_fn(prompts, completions, **kw): return [1.0]*len(completions)"
                  value={rewardCode}
                  onChange={(e) => setRewardCode(e.target.value)}
                  className="w-full rounded-md border border-input bg-background p-2 font-mono text-xs"
                />
              </div>
            )}

            <div className="flex flex-wrap gap-2 pt-2">
              <Button onClick={handleCreateAndLaunch} size="sm">
                <Play className="h-3.5 w-3.5" /> Save &amp; Launch Training → Step 4{" "}
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
              <Button onClick={handleCreateOnly} size="sm" variant="secondary">
                Preview YAML First
              </Button>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-base">
              Advanced Raw YAML Editor{" "}
              {selectedRecipe && (
                <Badge variant="outline" className="ml-2">
                  {selectedRecipe.id} · v{selectedRecipe.version}
                </Badge>
              )}
            </CardTitle>
            <CardDescription>
              Every edit increments the recipe version number for full experiment provenance
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <textarea
              rows={17}
              value={yamlDraft}
              onChange={(e) => setYamlDraft(e.target.value)}
              placeholder="Click 'Preview YAML First' or select any saved recipe card below to edit raw YAML..."
              className="w-full rounded-md border border-input bg-zinc-950 p-3 font-mono text-xs text-emerald-300"
            />
            <div className="flex gap-2">
              <Button size="sm" variant="secondary" disabled={!selectedRecipe} onClick={handleSaveYaml}>
                <Save className="h-3.5 w-3.5" /> Save New YAML Version
              </Button>
              {selectedRecipe && (
                <Button size="sm" onClick={() => handleLaunch(selectedRecipe.id)}>
                  <Play className="h-3.5 w-3.5" /> Launch This Recipe → Step 4
                </Button>
              )}
            </div>
          </CardContent>
        </Card>
      </div>

      {recipes.length > 0 && (
        <div className="space-y-2">
          <h2 className="text-xs font-bold uppercase tracking-wider text-muted-foreground">
            Saved Recipes ({recipes.length})
          </h2>
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {recipes.slice(0, 9).map((r) => (
              <Card
                key={r.id}
                className="cursor-pointer hover:border-primary/50"
                onClick={() => {
                  setSelectedRecipe(r);
                  setYamlDraft(r.yaml_content);
                }}
              >
                <CardHeader className="pb-2">
                  <div className="flex items-center justify-between">
                    <CardTitle className="text-sm">{r.name}</CardTitle>
                    <Badge variant="outline">v{r.version}</Badge>
                  </div>
                  <CardDescription>
                    {r.recipe_type}/{r.sub_method} · {r.engine_override || `${r.auto_engine} (auto)`} ·{" "}
                    {r.compute_target}
                  </CardDescription>
                </CardHeader>
                <CardContent className="flex items-center justify-between pt-2 text-xs">
                  <span className="text-muted-foreground truncate">{r.model_id || "scratch"}</span>
                  <Button
                    size="sm"
                    className="h-7"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleLaunch(r.id);
                    }}
                  >
                    <Play className="h-3 w-3" /> Launch
                  </Button>
                </CardContent>
              </Card>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
