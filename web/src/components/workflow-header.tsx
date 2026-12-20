"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowRight, AlertCircle, Loader2 } from "lucide-react";
import { apiFetch } from "@/lib/api";

export function WorkflowHeader() {
  const [activity, setActivity] = useState<any>(null);

  useEffect(() => {
    let mounted = true;
    const poll = async () => {
      try {
        const res = await apiFetch("/api/activity");
        if (mounted) setActivity(res);
      } catch {
        // ignore
      }
    };
    poll();
    const timer = setInterval(poll, 2000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const activeJobs: any[] = activity?.active_jobs || [];
  const runningJobs = activeJobs.filter(
    (j) => j.status === "running" || j.status === "queued"
  );
  const confirmJobs = activeJobs.filter((j) => j.status === "awaiting_confirm");

  if (runningJobs.length === 0 && confirmJobs.length === 0) {
    return null;
  }

  if (runningJobs.length > 0) {
    const rawProg = runningJobs[0].progress || 0.04;
    const pct = rawProg <= 1 ? Math.round(rawProg * 100) : Math.min(Math.round(rawProg), 100);
    return (
      <div className="mb-6 rounded-xl border-2 border-primary/50 bg-card p-4 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 text-sm">
            <Loader2 className="h-4 w-4 animate-spin text-primary shrink-0" />
            <div>
              <span className="font-bold text-primary mr-2">Active Task:</span>
              <span className="font-medium text-foreground">{runningJobs[0].human}</span>
              {runningJobs.length > 1 && (
                <span className="ml-2 text-xs text-muted-foreground">
                  (+{runningJobs.length - 1} queued)
                </span>
              )}
            </div>
          </div>
          <Link
            href="/jobs"
            className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-3.5 py-1.5 text-xs font-semibold text-primary-foreground hover:opacity-95"
          >
            Open Live Monitor <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
        <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-secondary">
          <div
            className="h-full bg-primary transition-all duration-500"
            style={{ width: `${Math.max(pct, 4)}%` }}
          />
        </div>
      </div>
    );
  }

  return (
    <div className="mb-6 flex items-center justify-between rounded-xl border border-amber-600/40 bg-amber-500/15 px-4 py-3 text-sm text-amber-900 dark:text-amber-200">
      <div className="flex items-center gap-2">
        <AlertCircle className="h-4 w-4 shrink-0" />
        <span className="font-medium">
          {confirmJobs.length} staged cloud GPU run is awaiting your budget approval ($0.00 spent).
        </span>
      </div>
      <Link href="/jobs" className="font-bold underline">
        Review →
      </Link>
    </div>
  );
}
