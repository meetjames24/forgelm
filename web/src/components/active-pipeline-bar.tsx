"use client";

import React from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { ChevronRight } from "lucide-react";
import { useWorkflow } from "@/lib/workflow-context";
import { formatDatasetDisplay, formatModelDisplay } from "@/lib/format";
import { cn } from "@/lib/utils";

const STEPS = [
  { step: 1, href: "/models", label: "Model" },
  { step: 2, href: "/datasets", label: "Dataset" },
  { step: 3, href: "/recipes", label: "Train" },
  { step: 4, href: "/evals", label: "Scorecard" },
  { step: 5, href: "/exports", label: "Distribute" },
];

export function ActivePipelineBar() {
  const pathname = usePathname();
  const { selection } = useWorkflow();

  const isFoundryRoute = STEPS.some(
    (s) =>
      pathname === s.href ||
      (s.href === "/recipes" && pathname?.startsWith("/jobs")) ||
      (s.href === "/evals" && pathname?.startsWith("/arena"))
  );

  if (!isFoundryRoute) return null;

  const modelTitle = selection.modelId
    ? formatModelDisplay(selection.modelId).title
    : "";
  const datasetTitle = selection.datasetName
    ? formatDatasetDisplay({ name: selection.datasetName }).title.split("(")[0].trim()
    : "";

  const activeIdx = STEPS.findIndex(
    (s) =>
      pathname === s.href ||
      (s.href === "/recipes" && pathname?.startsWith("/jobs")) ||
      (s.href === "/evals" && pathname?.startsWith("/arena"))
  );

  return (
    <div className="mb-5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-card px-3.5 py-2 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
      <div className="flex flex-wrap items-center gap-1 text-xs">
        {STEPS.map((s, idx) => {
          const active = idx === activeIdx;
          const summary =
            s.step === 1 && modelTitle
              ? modelTitle
              : s.step === 2 && datasetTitle
              ? datasetTitle
              : "";
          return (
            <React.Fragment key={s.href}>
              <Link
                href={s.href}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 transition-colors",
                  active
                    ? "bg-primary text-primary-foreground font-semibold"
                    : "text-muted-foreground hover:bg-muted hover:text-foreground font-medium"
                )}
              >
                <span
                  className={cn(
                    "inline-flex h-4 w-4 items-center justify-center rounded-full text-[10px] font-bold",
                    active
                      ? "bg-primary-foreground/20 text-primary-foreground"
                      : "bg-muted text-foreground/75"
                  )}
                >
                  {s.step}
                </span>
                <span>{s.label}</span>
                {summary && !active && (
                  <span className="max-w-[130px] truncate rounded bg-muted px-1.5 py-0.5 text-[11px] font-semibold text-foreground">
                    {summary}
                  </span>
                )}
              </Link>
              {idx < STEPS.length - 1 && (
                <ChevronRight className="h-3.5 w-3.5 text-muted-foreground/50 shrink-0" />
              )}
            </React.Fragment>
          );
        })}
      </div>

      <Link
        href="/specialize"
        className="text-xs font-semibold text-indigo-600 dark:text-indigo-400 hover:underline px-2"
      >
        Switch to Guided Autopilot →
      </Link>
    </div>
  );
}
