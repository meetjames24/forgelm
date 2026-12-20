import type { Metadata } from "next";
import "./globals.css";
import { Sidebar } from "@/components/sidebar";
import { WorkflowProvider } from "@/lib/workflow-context";
import { WorkflowHeader } from "@/components/workflow-header";
import { ActivePipelineBar } from "@/components/active-pipeline-bar";

export const metadata: Metadata = {
  title: "ForgeLM — Open-Source AI Model Foundry",
  description:
    "Specialize, fine-tune, benchmark, compile, and distribute open-weight LLMs across Apple Silicon MLX, SkyPilot Cloud GPUs, LM Studio, Ollama, and Hugging Face.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="flex h-screen overflow-hidden bg-background text-foreground">
        <WorkflowProvider>
          <Sidebar />
          <main className="flex-1 overflow-y-auto">
            <div className="mx-auto max-w-5xl px-7 py-6">
              <ActivePipelineBar />
              <WorkflowHeader />
              {children}
            </div>
          </main>
        </WorkflowProvider>
      </body>
    </html>
  );
}
