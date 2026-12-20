"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BarChart3,
  Boxes,
  Database,
  Moon,
  PackageOpen,
  Settings,
  Sliders,
  Sparkles,
  Sun,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { apiFetch } from "@/lib/api";

const FOUNDRY_NAV = [
  { href: "/models", step: "1", label: "Models", sub: "Local & Hugging Face", icon: Boxes },
  { href: "/datasets", step: "2", label: "Datasets", sub: "Import & Hygiene", icon: Database },
  { href: "/recipes", step: "3", label: "Train", sub: "LoRA, DPO & GRPO", icon: Sliders },
  { href: "/evals", step: "4", label: "Scorecards", sub: "Benchmarks & Arena", icon: BarChart3 },
  { href: "/exports", step: "5", label: "Distribute", sub: "GGUF, LM Studio & HF", icon: PackageOpen },
];

export function Sidebar() {
  const pathname = usePathname();
  const [status, setStatus] = useState<any>(null);
  const [theme, setTheme] = useState<"light" | "dark">("light");

  useEffect(() => {
    const saved = (typeof window !== "undefined" && localStorage.getItem("forgelm-theme")) as
      | "light"
      | "dark"
      | null;
    const initial = saved === "dark" ? "dark" : "light";
    setTheme(initial);
    document.documentElement.classList.toggle("dark", initial === "dark");
  }, []);

  const toggleTheme = () => {
    const next = theme === "light" ? "dark" : "light";
    setTheme(next);
    localStorage.setItem("forgelm-theme", next);
    document.documentElement.classList.toggle("dark", next === "dark");
  };

  useEffect(() => {
    let mounted = true;
    const load = async () => {
      try {
        const s = await apiFetch("/api/status");
        if (mounted) setStatus(s);
      } catch {
        if (mounted) setStatus(null);
      }
    };
    load();
    const timer = setInterval(load, 8000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, []);

  const servicesUp = status
    ? Object.values(status.services || {}).filter((s: any) => s.status === "up").length
    : 0;
  const servicesTotal = status ? Object.keys(status.services || {}).length : 6;

  const isNavActive = (href: string) => {
    if (pathname === href) return true;
    if (href === "/recipes" && pathname?.startsWith("/jobs")) return true;
    if (href === "/evals" && pathname?.startsWith("/arena")) return true;
    return href !== "/" && Boolean(pathname?.startsWith(href));
  };

  const specActive = pathname === "/specialize";

  return (
    <aside className="flex h-screen w-60 shrink-0 flex-col border-r border-border bg-card">
      <div className="flex items-center gap-2.5 border-b border-border px-4 py-4">
        <img
          src="/logo-mark.png"
          alt="ForgeLM"
          className="h-8 w-8 shrink-0 rounded-lg object-cover ring-1 ring-black/10 dark:ring-white/15"
        />
        <div className="min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="text-[15px] font-bold tracking-tight text-foreground">
              ForgeLM
            </span>
            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono text-[10px] font-bold text-emerald-700 dark:text-emerald-300">
              v0.2
            </span>
          </div>
          <div className="text-[11px] text-muted-foreground truncate">
            Local AI Model Foundry
          </div>
        </div>
      </div>

      <nav className="flex-1 space-y-5 overflow-y-auto px-3 py-4">
        <div className="space-y-1">
          <div className="px-2.5 pb-1 text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
            Autopilot
          </div>
          <Link
            href="/specialize"
            className={cn(
              "flex items-center gap-2.5 rounded-lg px-3 py-2.5 transition-all",
              specActive
                ? "bg-primary text-primary-foreground shadow-sm"
                : "border border-indigo-500/20 bg-indigo-500/[0.06] text-foreground hover:bg-indigo-500/[0.12]"
            )}
          >
            <Sparkles
              className={cn(
                "h-4 w-4 shrink-0",
                specActive ? "text-primary-foreground" : "text-indigo-600 dark:text-indigo-400"
              )}
            />
            <div className="min-w-0">
              <div className="text-[13px] font-semibold leading-tight">Specialize</div>
              <div
                className={cn(
                  "text-[11px] truncate",
                  specActive ? "text-primary-foreground/80" : "text-muted-foreground"
                )}
              >
                APO, LoRA &amp; Auditor
              </div>
            </div>
          </Link>
        </div>

        <div className="space-y-0.5">
          <div className="px-2.5 pb-1 text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
            Foundry Pipeline
          </div>
          {FOUNDRY_NAV.map((item) => {
            const Icon = item.icon;
            const active = isNavActive(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={cn(
                  "flex items-center gap-2.5 rounded-lg px-3 py-2 transition-all",
                  active
                    ? "bg-primary text-primary-foreground shadow-sm"
                    : "text-foreground/85 hover:bg-muted hover:text-foreground"
                )}
              >
                <Icon
                  className={cn(
                    "h-4 w-4 shrink-0",
                    active ? "text-primary-foreground" : "text-muted-foreground"
                  )}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between">
                    <span className="text-[13px] font-semibold leading-tight">
                      {item.label}
                    </span>
                    <span
                      className={cn(
                        "font-mono text-[10px]",
                        active ? "text-primary-foreground/75" : "text-muted-foreground/75"
                      )}
                    >
                      0{item.step}
                    </span>
                  </div>
                  <div
                    className={cn(
                      "text-[11px] truncate",
                      active ? "text-primary-foreground/75" : "text-muted-foreground"
                    )}
                  >
                    {item.sub}
                  </div>
                </div>
              </Link>
            );
          })}
        </div>
      </nav>

      <div className="space-y-2 border-t border-border p-3">
        <div className="flex items-center gap-1.5">
          <Link
            href="/settings"
            className={cn(
              "flex flex-1 items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-semibold transition-colors",
              pathname?.startsWith("/settings")
                ? "border-primary bg-primary text-primary-foreground"
                : "border-border bg-muted/50 text-foreground hover:bg-accent"
            )}
          >
            <Settings className="h-3.5 w-3.5" />
            Setup &amp; Keys
          </Link>

          <button
            type="button"
            onClick={toggleTheme}
            title={theme === "light" ? "Switch to Dark Mode" : "Switch to Light Mode"}
            className="flex items-center gap-1 rounded-lg border border-border bg-muted/50 px-2.5 py-1.5 text-xs font-semibold text-foreground hover:bg-accent"
          >
            {theme === "light" ? (
              <>
                <Moon className="h-3.5 w-3.5" /> Dark
              </>
            ) : (
              <>
                <Sun className="h-3.5 w-3.5" /> Light
              </>
            )}
          </button>
        </div>

        <Link
          href="/jobs"
          className="flex items-center justify-between rounded-lg border border-border bg-muted/40 px-2.5 py-1.5 text-xs hover:bg-accent"
        >
          <span className="flex items-center gap-1.5 font-medium text-muted-foreground">
            <span
              className={cn(
                "h-2 w-2 rounded-full",
                status?.ok ? "bg-emerald-500" : "bg-amber-500"
              )}
            />
            Runtime
          </span>
          <span className="font-mono text-[11px] font-semibold text-foreground">
            {servicesUp}/{servicesTotal} Online
          </span>
        </Link>
      </div>
    </aside>
  );
}
