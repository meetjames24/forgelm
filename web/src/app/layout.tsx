import type { Metadata } from "next";
import "./globals.css";
import { Sidebar } from "@/components/sidebar";
import { WorkflowProvider } from "@/lib/workflow-context";
import { WorkflowHeader } from "@/components/workflow-header";

export const metadata: Metadata = {
  title: "ForgeLM — Open-Source AI Model Foundry",
  description:
    "Train, benchmark, compile, and ship your own open-weight LLMs across Apple Silicon MLX, Unsloth, LLaMA-Factory, LitGPT, SkyPilot, LM Studio, Ollama, and Hugging Face.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="flex h-screen overflow-hidden bg-background text-foreground">
        <WorkflowProvider>
          <Sidebar />
          <main className="flex-1 overflow-y-auto p-6">
            <WorkflowHeader />
            {children}
          </main>
        </WorkflowProvider>
      </body>
    </html>
  );
}
