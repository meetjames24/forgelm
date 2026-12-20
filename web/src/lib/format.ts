/**
 * Human-friendly formatting helpers so raw Hugging Face repo slugs,
 * float parameter counts, and internal stage suffixes render cleanly.
 */

export function formatParams(paramsB?: number | null): string {
  if (paramsB === null || paramsB === undefined || Number.isNaN(Number(paramsB)) || Number(paramsB) <= 0) {
    return "—";
  }
  const b = Number(paramsB);
  if (b < 0.95) {
    const m = Math.round(b * 1000);
    if (m >= 100) return `${Math.round(m / 5) * 5}M`;
    return `${m}M`;
  }
  if (b < 10) {
    const rounded1 = Math.round(b * 10) / 10;
    return Number.isInteger(rounded1) ? `${rounded1.toFixed(0)}B` : `${rounded1.toFixed(1)}B`;
  }
  return `${Math.round(b)}B`;
}

export function formatBytes(bytes?: number | null): string {
  if (!bytes || bytes <= 0) return "—";
  const gb = bytes / 1024 ** 3;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / 1024 ** 2;
  return `${mb >= 10 ? mb.toFixed(0) : mb.toFixed(1)} MB`;
}

export function formatFormatLabel(fmt?: string | null): string {
  if (!fmt) return "BF16";
  const lower = fmt.toLowerCase();
  if (lower === "mlx-4bit") return "MLX 4-bit";
  if (lower === "mlx-8bit") return "MLX 8-bit";
  if (lower.startsWith("gguf-")) return `GGUF ${fmt.slice(5)}`;
  if (lower === "bf16") return "BF16";
  if (lower === "fp16") return "FP16";
  if (lower.includes("nvfp4")) return "NVFP4 (NVIDIA)";
  return fmt;
}

export interface CleanModelDisplay {
  title: string;
  subtitle: string;
  formatLabel: string;
  isNvidiaOnly: boolean;
}

export function formatModelDisplay(
  rawNameOrId?: string | null,
  opts?: { modelId?: string | null; stage?: string | null; quantFormat?: string | null }
): CleanModelDisplay {
  const raw = String(rawNameOrId || opts?.modelId || "Model").trim();
  const isNvidiaOnly = /nvfp4/i.test(raw) || /nvfp4/i.test(opts?.modelId || "");

  // Extract bracketed quant suffix like [gguf-Q4_K_M] or [mlx-4bit]
  let cleaned = raw;
  let bracketQuant = "";
  const bracketMatch = cleaned.match(/\[([^\]]+)\]\s*$/);
  if (bracketMatch) {
    bracketQuant = bracketMatch[1];
    cleaned = cleaned.slice(0, bracketMatch.index).trim();
  }

  // Strip trailing parenthetical stage tags like (base), (sft), (Local Mac), (pretrain)
  cleaned = cleaned.replace(/\s*\((base|sft|pretrain|merge|quant|local mac|dpo|grpo)\)\s*$/i, "").trim();

  // Detect Merged [SLERP] prefix
  let mergeTag = "";
  const mergeMatch = cleaned.match(/^Merged\s*\[([^\]]+)\]\s*(.+)$/i);
  if (mergeMatch) {
    mergeTag = `${mergeMatch[1].toUpperCase()} Merge`;
    cleaned = mergeMatch[2].trim();
  }

  let org = "";
  let baseTitle = cleaned;
  if (cleaned.includes("/")) {
    const [o, rest] = cleaned.split("/", 2);
    org = o === "local" ? "Local Scratch" : o;
    baseTitle = rest;
  } else if (opts?.modelId && opts.modelId.includes("/")) {
    const [o] = opts.modelId.split("/", 2);
    org = o === "local" ? "Local Scratch" : o;
  }

  // Humanize common tokens while preserving model version numbers
  let pretty = baseTitle
    .replace(/-MLX-4bit$/i, "")
    .replace(/-MLX-8bit$/i, "")
    .replace(/-NVFP4$/i, "")
    .replace(/-it(?=-|$)/gi, " Instruct")
    .replace(/-/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  if (/^gemma /i.test(pretty)) {
    pretty = pretty.replace(/^gemma/i, "Gemma");
  }
  if (/^tinystories/i.test(pretty)) {
    pretty = pretty
      .replace(/^tinystories/i, "TinyStories")
      .replace(/\b(\d+)m\b/gi, "$1M")
      .replace(/\bscratch\b/gi, "Scratch");
  }

  if (mergeTag) {
    pretty = `${pretty} · ${mergeTag}`;
  }

  const fmtSource =
    bracketQuant ||
    opts?.quantFormat ||
    (/mlx-4bit/i.test(raw) ? "mlx-4bit" : isNvidiaOnly ? "NVFP4" : "bf16");

  const stageMap: Record<string, string> = {
    base: "Base Model",
    sft: "Fine-Tuned (LoRA)",
    pretrain: "Pretrained from Scratch",
    merge: "Merged Checkpoint",
    quant: "Compiled Release",
  };
  const stageLabel = opts?.stage ? stageMap[opts.stage] || opts.stage : "";
  const subtitle = [org, stageLabel].filter(Boolean).join(" · ") || "Local Model";

  return {
    title: pretty,
    subtitle,
    formatLabel: formatFormatLabel(fmtSource),
    isNvidiaOnly,
  };
}

export interface CleanDatasetDisplay {
  title: string;
  source: string;
  split: string;
}

const KNOWN_DATASET_TITLES: Record<string, string> = {
  "yahma/alpaca-cleaned": "Alpaca Cleaned (Instruction SFT)",
  "HuggingFaceH4/ultrachat_200k": "UltraChat 200k (Multi-Turn Chat)",
  "roneneldan/TinyStories": "TinyStories (Pretraining Narrative)",
};

export function formatDatasetDisplay(ds: {
  name?: string;
  source_ref?: string | null;
  source_type?: string | null;
}): CleanDatasetDisplay {
  const rawName = String(ds?.name || "Dataset").trim();
  const splitMatch = rawName.match(
    /\((train|train_sft|train_prefs|test|validation|valid|dev|main|default(?:\/train)?)\)\s*$/i
  );
  const split = splitMatch ? splitMatch[1] : "train";
  const stripped = splitMatch ? rawName.slice(0, splitMatch.index).trim() : rawName;

  if (KNOWN_DATASET_TITLES[stripped]) {
    return {
      title: KNOWN_DATASET_TITLES[stripped],
      source: stripped,
      split,
    };
  }
  if (ds?.source_ref && KNOWN_DATASET_TITLES[ds.source_ref]) {
    return {
      title: KNOWN_DATASET_TITLES[ds.source_ref],
      source: ds.source_ref,
      split,
    };
  }

  if (stripped.includes("/")) {
    const [org, repo] = stripped.split("/", 2);
    const prettyRepo = repo
      .replace(/[-_]+/g, " ")
      .replace(/\b([a-z])/g, (m) => m.toUpperCase());
    return {
      title: prettyRepo,
      source: `${org}/${repo}`,
      split,
    };
  }

  const rawRef = String(ds?.source_ref || "");
  let cleanSource = rawRef;
  if (rawRef.startsWith("synthesized:")) {
    const teacherName = rawRef.replace(/^synthesized:(?:lmstudio:|mlx:|openai:|builtin:)?/i, "");
    cleanSource = `Teacher: ${teacherName}`;
  } else if (rawRef.startsWith("blend:")) {
    cleanSource = "Blended Specialist + Anchor Mix";
  } else if (rawRef.startsWith("/") || rawRef.includes(".runtime")) {
    cleanSource = "Local Workspace Bundle";
  } else if (!rawRef) {
    cleanSource = ds?.source_type === "local" ? "Local Files" : "Hugging Face";
  }

  return {
    title: stripped,
    source: cleanSource,
    split,
  };
}

export function formatMetricName(metric?: string | null): string {
  if (!metric) return "Token F1";
  const map: Record<string, string> = {
    macro_f1: "Macro-F1",
    token_f1: "Token F1",
    exact_match: "Exact Match",
    accuracy: "Accuracy",
  };
  return map[metric.toLowerCase()] || metric.replace(/_/g, " ").toUpperCase();
}
