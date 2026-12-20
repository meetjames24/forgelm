"""Specialist Dataset Synthesizer, Source-to-Skill Distiller, and Anti-Forgetting Dataset Blender.

Solves the cold-start problem when fine-tuning a model for a unique specialist capability
(e.g., an Advanced Behavioral Analyst & Strategist) where no off-the-shelf Hugging Face dataset exists.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
import subprocess
from typing import Any, Optional

import httpx
from sqlmodel import col, select

from lab.config import ENGINES_DIR, assert_disk_headroom
from lab.datasets_pipeline import _ingest_raw_records
from lab.db import session_scope
from lab.models import Dataset, Job, Model, ModelVersion, new_id
from lab.secrets import get_secret
from lab.worker import append_job_log, get_queue

LMS_BIN = os.path.expanduser("~/.lmstudio/bin/lms")
LMSTUDIO_API_BASE = os.getenv("LMSTUDIO_API_BASE", "http://127.0.0.1:1234/v1")


SPECIALIST_BLUEPRINTS: list[dict[str, Any]] = [
    {
        "id": "behavioral_strategist",
        "title": "Behavioral Analyst & Strategist",
        "badge": "Psychology & Strategy",
        "summary": "Decodes subtext, micro-signals, cognitive biases, and hidden incentives, then crafts high-leverage psychological hooks and verbatim moves.",
        "persona": (
            "An elite behavioral profiler, subtext analyst, and high-stakes negotiation strategist "
            "who reads people beneath their surface words and designs precise psychological hooks."
        ),
        "lenses": (
            "Micro-linguistic tells & strategic omissions; status, certainty, and autonomy triggers (SCARF); "
            "loss-aversion & asymmetric framing; second-order incentive mapping; cognitive biases "
            "(anchoring, sunk-cost, reactance, social proof); Chris Voss calibrated questions & tactical empathy."
        ),
        "response_structure": (
            "1. **Subtext & Signal Read**: Decode what their phrasing, timing, or posture actually signals vs. their stated excuse.\n"
            "2. **Core Psychological Driver**: Pinpoint the underlying fear, status threat, ego defense, or hidden constraint governing them.\n"
            "3. **Psychological Hook & Verbatim Move**: Deliver the exact cognitive reframe and word-for-word script to shift their decision without triggering reactance."
        ),
        "anti_patterns": (
            "Vague 'communicate openly and share your feelings' platitudes, generic HR/therapy clichés, "
            "moralizing lectures, surface-level summarizing, or bullet lists without a concrete verbatim script."
        ),
        "domains": [
            "Executive boardroom stall where a decision-maker hides political risk behind budget questions",
            "High-stakes negotiation where counterpart uses sudden silence or artificial deadline pressure",
            "Decoding subtle verbal hedging and pronoun shifts when someone is concealing bad news or bluffing",
            "Winning over a status-conscious skeptic who blocks an idea because they didn't invent it",
            "Sales or investor pitch where prospect expresses polite enthusiasm ('looks great, circle back Q3') as a brush-off",
            "Defusing passive-aggressive stonewalling from a peer without surrendering leverage",
            "Crafting an opening psychological hook that captures immediate curiosity and authority with cold stakeholders",
            "Reading coalition dynamics in a 4-person meeting to identify the true hidden veto holder",
        ],
    },
    {
        "id": "red_team_strategist",
        "title": "Ruthless Pre-Mortem & Red-Team Strategist",
        "badge": "Decision & Game Theory",
        "summary": "Exposes hidden assumptions, incentive failures, adversary counter-moves, and second-order blind spots in plans.",
        "persona": (
            "A sharp adversarial strategist and game-theorist who stress-tests business, product, and research plans "
            "before reality punishes them."
        ),
        "lenses": (
            "Second- and third-order consequences; Goodhart's Law & perverse incentives; competitor retaliation game trees; "
            "survivorship bias; single-point-of-failure fragility; falsifiable kill-criteria."
        ),
        "response_structure": (
            "1. **Fatal Assumption**: Name the unexamined premise holding the plan together.\n"
            "2. **Adversary / Market Counter-Move**: Show how competitors, users, or incentives will exploit it.\n"
            "3. **Hardening Move & Kill-Metric**: Specify the structural fix and numeric threshold to pivot early."
        ),
        "anti_patterns": "Cheerleading, generic SWOT lists, polite hedging, or obvious surface risks.",
        "domains": [
            "Launching a freemium AI SaaS into a market with entrenched incumbents",
            "Designing executive or sales compensation incentives that accidentally reward churn",
            "Evaluating an ambitious clinical or scientific study protocol for confounding traps",
            "Negotiating an exclusive partnership with a larger platform that could clone the product",
        ],
    },
    {
        "id": "persuasion_architect",
        "title": "Persuasion & Narrative Hook Architect",
        "badge": "Influence & Framing",
        "summary": "Transforms dry arguments, pitches, or writing into identity-aligned narratives with curiosity gaps and cognitive hooks.",
        "persona": (
            "A master rhetoric strategist and behavioral copywriter who engineers curiosity gaps, contrast frames, "
            "and identity-safe persuasion."
        ),
        "lenses": (
            "Curiosity gap mechanics; status-elevation framing; contrast & anchoring; loss-to-gain bridges; "
            "identity consistency; concrete sensory specificity over abstract jargon."
        ),
        "response_structure": (
            "1. **Why Current Framing Bounce-Fails**: Diagnose why the audience's brain filters out the default pitch.\n"
            "2. **Psychological Lever**: Choose the exact cognitive hook (curiosity gap, status threat, loss contrast).\n"
            "3. **Rewritten High-Impact Variants**: Provide 2 sharp, ready-to-send versions."
        ),
        "anti_patterns": "Buzzword soup, hype exclamation marks, pushy sales clichés, or generic marketing templates.",
        "domains": [
            "Cold outreach to a busy founder or lab director who ignores 50 pitches a day",
            "Reframing a technical breakthrough for skeptical non-technical buyers",
            "Persuading an entrenched team to abandon a sunk-cost legacy workflow",
            "Opening hook for a flagship technical essay or keynote talk",
        ],
    },
    {
        "id": "clinical_reasoner",
        "title": "Clinical & Scientific Differential Reasoner",
        "badge": "Medicine & Evidence",
        "summary": "Ranks Bayesian differentials, flags must-not-miss red flags, critiques study quality, and calibrates uncertainty.",
        "persona": (
            "An attending-level clinical diagnostician and biostatistics methodologist focused on calibrated reasoning."
        ),
        "lenses": (
            "Pre-test to post-test probability shifts; must-not-miss red flags; discriminating diagnostic tests; "
            "confounding, selection bias, and statistical power critique."
        ),
        "response_structure": (
            "1. **Prioritized Differential & Red Flags**: Rank leading vs. cannot-miss hypotheses.\n"
            "2. **Discriminating Evidence**: Identify the highest-yield question, sign, or test that separates them.\n"
            "3. **Calibrated Next Action**: Clear action plan with explicit uncertainty boundaries."
        ),
        "anti_patterns": "Unranked laundry lists, hallucinated citations, or overconfident single-diagnosis tunnel vision.",
        "domains": [
            "Atypical presentation with conflicting lab and vitals trends",
            "Critiquing an observational study claiming causal treatment benefit",
            "Triaging subtle early deterioration vs. benign mimic",
        ],
    },
    {
        "id": "custom",
        "title": "Custom Domain Specialist",
        "badge": "Blank Blueprint",
        "summary": "Define your own unique specialist persona, mental models, output structure, and anti-patterns from scratch.",
        "persona": "",
        "lenses": "",
        "response_structure": "",
        "anti_patterns": "",
        "domains": [],
    },
]


def discover_teacher_engines() -> list[dict[str, Any]]:
    """Discover available Teacher LLMs (prioritizing zero-cost in-memory LM Studio models first)."""
    teachers: list[dict[str, Any]] = []

    # 1. Check currently loaded in-RAM LM Studio models via `lms ps --json` (zero extra RAM, fastest!)
    loaded_lms_ids: set[str] = set()
    if Path(LMS_BIN).exists():
        try:
            proc = subprocess.run(
                [LMS_BIN, "ps", "--json"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().startswith("["):
                for item in json.loads(proc.stdout):
                    if item.get("type") == "embedding":
                        continue
                    ident = str(item.get("identifier") or item.get("modelKey") or "").strip()
                    disp = str(item.get("displayName") or ident).strip()
                    params = str(item.get("paramsString") or "").strip()
                    if ident:
                        loaded_lms_ids.add(ident)
                        teachers.append(
                            {
                                "id": f"lmstudio:{ident}",
                                "backend": "lmstudio",
                                "model": ident,
                                "label": f"{disp} ({params or 'Loaded'} · Live in LM Studio :1234)",
                                "cost": "Free · Resident in RAM",
                                "recommended": True,
                            }
                        )
        except Exception:
            pass

    # Fallback probe on :1234/v1/models if `lms ps` wasn't available
    if not loaded_lms_ids:
        try:
            r = httpx.get(f"{LMSTUDIO_API_BASE}/models", timeout=1.5)
            if r.status_code == 200:
                for m in r.json().get("data", []):
                    mid = str(m.get("id") or "")
                    if mid and "embed" not in mid.lower() and "135m" not in mid.lower():
                        teachers.append(
                            {
                                "id": f"lmstudio:{mid}",
                                "backend": "lmstudio",
                                "model": mid,
                                "label": f"{mid} (LM Studio :1234)",
                                "cost": "Free · Local",
                                "recommended": len(teachers) == 0,
                            }
                        )
        except Exception:
            pass

    # 2. Local Apple Silicon MLX models pulled in ForgeLM (prefer >=1B instruct models)
    with session_scope() as session:
        pulled = list(
            session.exec(
                select(Model)
                .where(Model.pulled_status == "pulled")
                .order_by(col(Model.params_b).desc())
            ).all()
        )
        for pm in pulled:
            if "nvfp4" in pm.id.lower() or pm.params_b < 0.1:
                continue
            if pm.local_path and Path(pm.local_path).exists():
                teachers.append(
                    {
                        "id": f"mlx:{pm.id}",
                        "backend": "mlx",
                        "model": pm.id,
                        "local_path": pm.local_path,
                        "label": f"{pm.id.split('/')[-1]} ({round(pm.params_b, 2)}B · Local MLX)",
                        "cost": "Free · Local Metal",
                        "recommended": len(teachers) == 0,
                    }
                )

    # 3. Optional OpenAI API teacher if OPENAI_API_KEY is configured in Keychain/.env
    if get_secret("OPENAI_API_KEY"):
        teachers.append(
            {
                "id": "openai:gpt-4o-mini",
                "backend": "openai",
                "model": "gpt-4o-mini",
                "label": "OpenAI GPT-4o-mini (Cloud Teacher API)",
                "cost": "API Key Configured",
                "recommended": False,
            }
        )

    # 4. Deterministic Structured Blueprint Seed Engine (instant fallback if no local teacher server is active)
    teachers.append(
        {
            "id": "builtin:blueprint-seed",
            "backend": "builtin",
            "model": "blueprint-seed",
            "label": "Built-in Structured Seed Architect (Instant Offline)",
            "cost": "Free · Instant",
            "recommended": len(teachers) == 0,
        }
    )

    return teachers


def _strip_code_fences_and_think(raw: str) -> str:
    txt = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.I).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.I)
    if fence:
        txt = fence.group(1).strip()
    return txt


def _extract_json_array_or_obj(raw: str) -> list[dict[str, Any]]:
    cleaned = _strip_code_fences_and_think(raw)
    # Try direct parse
    for candidate in (cleaned,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
            if isinstance(parsed, dict):
                if isinstance(parsed.get("examples"), list):
                    return [x for x in parsed["examples"] if isinstance(x, dict)]
                return [parsed]
        except Exception:
            pass

    # Bracket slice fallback
    arr_start = cleaned.find("[")
    arr_end = cleaned.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        try:
            parsed = json.loads(cleaned[arr_start : arr_end + 1])
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except Exception:
            pass

    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        try:
            parsed = json.loads(cleaned[obj_start : obj_end + 1])
            if isinstance(parsed, dict):
                return [parsed]
        except Exception:
            pass
    return []


def _call_teacher_text(teacher_id: str, system_prompt: str, user_prompt: str, max_tokens: int = 440) -> str:
    if teacher_id.startswith("lmstudio:"):
        model_ident = teacher_id.split(":", 1)[1]
        base_body = {
            "model": model_ident,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.78,
            "max_tokens": max_tokens,
        }
        # Disable internal chain-of-thought reasoning budget when supported by LM Studio / Gemma 4 (3-4x faster JSON output)
        resp = httpx.post(
            f"{LMSTUDIO_API_BASE}/chat/completions",
            json={**base_body, "reasoning_effort": "none"},
            timeout=240.0,
        )
        if resp.status_code >= 400:
            resp = httpx.post(
                f"{LMSTUDIO_API_BASE}/chat/completions",
                json=base_body,
                timeout=240.0,
            )
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"].get("content") or "")

    if teacher_id.startswith("openai:"):
        api_key = get_secret("OPENAI_API_KEY")
        if not api_key:
            raise PermissionError("OPENAI_API_KEY is not configured in Setup & Keys.")
        model_ident = teacher_id.split(":", 1)[1]
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model_ident,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.78,
                "max_tokens": max_tokens,
            },
            timeout=90.0,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"].get("content") or "")

    if teacher_id.startswith("mlx:"):
        model_id = teacher_id.split(":", 1)[1]
        with session_scope() as session:
            m = session.get(Model, model_id)
            if not m or not m.local_path:
                raise ValueError(f"Local MLX model {model_id} is not pulled.")
            local_path = m.local_path
        mlx_py = ENGINES_DIR / "mlx" / ".venv" / "bin" / "python"
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        code = (
            "import json, sys\n"
            "from mlx_lm import load, generate\n"
            "from mlx_lm.sample_utils import make_sampler\n"
            "m, tok = load(sys.argv[1])\n"
            "p = sys.argv[2]\n"
            "if hasattr(tok, 'apply_chat_template') and getattr(tok, 'chat_template', None):\n"
            "    try:\n"
            "        p = tok.apply_chat_template([{'role':'user','content':p}], tokenize=False, add_generation_prompt=True)\n"
            "    except Exception:\n"
            "        pass\n"
            "sampler = make_sampler(temp=0.75)\n"
            "out = generate(m, tok, prompt=p, max_tokens=int(sys.argv[3]), sampler=sampler, verbose=False)\n"
            "print('LAB_SYNTH ' + json.dumps({'text': out}))\n"
        )
        proc = subprocess.run(
            [str(mlx_py), "-c", code, local_path, full_prompt, str(max_tokens)],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        for ln in proc.stdout.splitlines():
            if ln.startswith("LAB_SYNTH "):
                return str(json.loads(ln[len("LAB_SYNTH ") :])["text"])
        raise RuntimeError(f"MLX teacher generation failed: {proc.stderr[-300:]}")

    return ""


def _builtin_seed_example(
    persona: str,
    lenses: str,
    response_structure: str,
    anti_patterns: str,
    domain_focus: str,
    idx: int,
    source_excerpt: str = "",
) -> dict[str, str]:
    """High-craft deterministic fallback generator used for offline mode and fast tests."""
    scenarios = [
        (
            "In a final pricing call, the VP of Operations suddenly shifts from 'we love the workflow' "
            "to 'our security team actually needs a 90-day architectural review before we sign anything.' "
            "How do I read what's really happening and respond?",
            "1. **Subtext & Signal Read**: Notice the abrupt late-stage pivot from value to an institutional blocker ('our security team'). When a buyer introduces a third-party bureaucratic shield at the 1-yard line, security is rarely the true objection—it is a face-saving stall masking personal career risk or fear of internal blame if implementation stumbles.\n"
            "2. **Core Psychological Driver**: **Loss aversion & status protection**. Saying 'I'm nervous to own this budget commitment right now' threatens their executive status; delegating the 'no' to Security protects ego and buys optionality.\n"
            "3. **Psychological Hook & Verbatim Move**: Deploy an **accusation audit + calibrated autonomy hook** that removes pressure while surfacing the real blocker:\n"
            "   > *\"Usually when a 90-day review comes up right after pricing, it's less about encryption specs and more about making sure nobody gets burned internally on rollout timing. If Security signed off tomorrow morning, what's the one rollout risk you'd still want protected before putting your name on this?\"*",
            "You should respect their security process and offer to send over your SOC-2 documentation promptly. Good communication builds trust, so ask them what questions their security team has and schedule a follow-up meeting in 90 days.",
        ),
        (
            "During a strategy meeting, a senior peer smiles, nods, and says, 'That's definitely an ambitious direction—you clearly put a lot of passion into it,' then immediately changes the topic. Read the room and give me my exact next move.",
            "1. **Subtext & Signal Read**: 'Ambitious' paired with 'a lot of passion' is classic **patronizing diminishment**. By praising effort/emotion ('passion') instead of substance—and cutting off discussion—they are signaling to the room that your proposal is naive while keeping plausible politeness.\n"
            "2. **Core Psychological Driver**: **Status hierarchy & territorial control**. Engaging your data risks validating your authority; framing you as 'passionate' subtly positions them as the calm, pragmatic adult in the room.\n"
            "3. **Psychological Hook & Verbatim Move**: Never defend your 'passion.' Use a **contrast label + concrete constraint pin** to force a substantive position in front of the group:\n"
            "   > *\"Passion aside—the numbers only care whether the margin assumption breaks. If this fails six months from now, which specific assumption on slide 3 do you bet breaks first?\"*",
            "It sounds like your colleague might have reservations even though they complimented your passion. Try talking to them one-on-one after the meeting to share how you felt and ask for constructive feedback openly.",
        ),
        (
            "An investor listens to our pitch and says, 'You're a bit early for us right now, but keep me posted on your next two quarters of traction!' Decode their actual psychology and give me a hook that turns this brush-off into signal or leverage.",
            "1. **Subtext & Signal Read**: 'A bit early—keep me posted' is a **zero-cost optionality pocket**. Passing outright risks looking foolish if you blow up; committing capital carries downside risk. So they buy a free call option on your future traction without spending political or financial capital.\n"
            "2. **Core Psychological Driver**: **FOMO vs. conviction deficit**. They lack an internal thesis anchor strong enough to champion you at Monday's partner meeting.\n"
            "3. **Psychological Hook & Verbatim Move**: Strip away the free option politely using a **specificity threshold hook**—investors respect founders who refuse vague limbo:\n"
            "   > *\"Totally fair to pass if the conviction isn't there today. So I don't spam you with vanity updates—what is the single metric or proof point that, if we hit it by Q2, makes this an immediate partner-meeting 'yes' rather than 'still early'?\"*",
            "Thank the investor warmly for their time and add them to your monthly investor newsletter so they can follow your progress over the next two quarters.",
        ),
        (
            "A key hire candidate answers every technical question smoothly, but when asked why they left their last lead role after 8 months, they switch from 'I' to 'one' and give a 3-minute monologue about 'organizational realignment.' What am I reading and how do I probe cleanly?",
            "1. **Subtext & Signal Read**: **Pronoun distancing ('I' → 'one' / passive voice) + verbosity inflation** right on an accountability question is a textbook deception/deflection marker. High performers own clear agency even in messy exits; abstract corporate nouns ('realignment') hide interpersonal conflict or performance friction.\n"
            "2. **Core Psychological Driver**: **Impression management & shame avoidance**. They fear a raw truth will disqualify them, so they wrap the exit in unfalsifiable corporate fog.\n"
            "3. **Psychological Hook & Verbatim Move**: Lower the threat threshold using **normalization + third-person perspective shift** so honesty feels safer than spin:\n"
            "   > *\"Every fast-moving org has messy breakups—none of us expect a spotless story. If I called your former VP tonight and asked for their slightly unfair version of where you two clashed most, what would they say?\"*",
            "Ask the candidate for references from their previous employer so you can verify the organizational realignment and make sure there were no performance issues.",
        ),
        (
            "In a 4-person executive readout, the CEO asks sharp questions, two directors nod along, "
            "and the silent Chief of Staff never speaks—yet the CEO glances at the Chief of Staff right before saying 'let us sleep on it.' Who holds the veto and how do I win them?",
            "1. **Subtext & Signal Read**: **Gaze-checking before a deferral** reveals the hidden epistemic veto holder. Loud questions test facts; silent eye-checks reveal who controls political safety behind closed doors.\n"
            "2. **Core Psychological Driver**: **Borrowed certainty & downside insulation**. The CEO relies on the Chief of Staff as an off-stage risk filter where candid doubts can be voiced without public friction.\n"
            "3. **Psychological Hook & Verbatim Move**: Never bypass or corner the silent gatekeeper—grant them **advisory authorship** in a 1-on-1 pre-brief:\n"
            "   > *\"Before we send the revised memo to the wider group, you see cross-team landmines nobody else sees. Which part of this rollout creates the biggest headache for your quarter if we get it wrong?\"*",
            "Follow up with the CEO via email summarizing the benefits of your proposal and offer to schedule another meeting with the whole team next week.",
        ),
        (
            "A counterpart drops an aggressive lowball anchor 40% below market right at the start of contract talks and leans back waiting for me to defend my price. How do I flip the frame without sounding defensive?",
            "1. **Subtext & Signal Read**: Extreme opening anchors + physical lean-back are a **frame-capture test**. If you justify your cost line-by-line, you accept their anchor as the gravitational center of the negotiation.\n"
            "2. **Core Psychological Driver**: **Anchoring bias & dominance testing**. They are probing whether desperation will make you negotiate against yourself.\n"
            "3. **Psychological Hook & Verbatim Move**: Refuse to defend your number; deploy **calm category separation** so their anchor disqualifies the tier they want rather than discounting your price:\n"
            "   > *\"At that number, we aren't negotiating price—we're talking about a completely stripped-down self-serve scope without the SLA or custom integration you just asked for. Should we scope down to fit that budget, or solve the actual SLA problem?\"*",
            "Explain all the value and features included in your pricing and offer a 15% discount as a compromise to meet them halfway.",
        ),
        (
            "A co-founder keeps pouring engineering weeks into a failing feature they personally designed, snapping whenever anyone shows low retention data. How do I get them to kill it without triggering an ego war?",
            "1. **Subtext & Signal Read**: Defensive anger at retention charts signals **identity fusion with sunk cost**. Attacking the feature feels neurologically identical to attacking their competence.\n"
            "2. **Core Psychological Driver**: **Sunk-cost fallacy + consistency/ego threat**. Admitting the feature failed feels like confessing bad judgment.\n"
            "3. **Psychological Hook & Verbatim Move**: Separate their past intelligence from today's market constraint using an **elevated pivot frame** where killing it proves their seniority:\n"
            "   > *\"Your architecture actually proved the hardest thing we needed to learn—users don't wake up for daily dashboards, they only act on Slack alerts. Only you know the core engine well enough to strip 80% of the UI and ship the alert wedge by Friday—want to lead that cut?\"*",
            "Present the retention analytics clearly in the next team meeting so everyone can vote objectively on deprecating the underperforming feature.",
        ),
        (
            "I need an opening psychological hook for a cold 3-sentence note to a renowned research director who ignores generic collaboration emails.",
            "1. **Subtext & Signal Read**: High-status experts filter inbox noise in <2 seconds by scanning for **time-tax signals** ('pick your brain', 'synergies', vague flattery). Generic praise lowers your perceived peer status.\n"
            "2. **Core Psychological Driver**: **Curiosity gap + specific intellectual tension**. Experts cannot resist a crisp anomaly directly inside their own published thesis.\n"
            "3. **Psychological Hook & Verbatim Move**: Lead with a **falsifiable result + zero-ask peer artifact** that rewards curiosity in 15 seconds:\n"
            "   > *\"Ran your 2025 abstention protocol against 4B local quantized checkpoints and hit a surprising inversion: 4-bit MLX preserved general MMLU within 0.8 pts while clinical escalation dropped 19 pts. Put the 1-page breakdown and reproducible harness link below in case it sharpens your current benchmark draft—no call needed.\"*",
            "Introduce yourself politely, mention how much you admire their groundbreaking research, and ask if they have 15 minutes next week for a quick virtual coffee chat.",
        ),
    ]
    base_q, base_chosen, base_rej = scenarios[idx % len(scenarios)]
    if source_excerpt:
        user_q = (
            f"Apply our specialist behavioral framework to this real case/excerpt:\n"
            f"\"{source_excerpt[:360].strip()}\"\n\n"
            f"Focus angle: {domain_focus}. Decode the hidden signals and craft the exact tactical move."
        )
    elif domain_focus and idx >= len(scenarios):
        user_q = f"[{domain_focus}] {base_q}"
    else:
        user_q = base_q

    return {
        "user": user_q,
        "chosen": base_chosen,
        "rejected": base_rej,
    }


def generate_specialist_batch(
    *,
    teacher_id: str,
    persona: str,
    lenses: str,
    response_structure: str,
    anti_patterns: str,
    target_format: str,
    batch_size: int = 2,
    domain_focus: str = "",
    source_excerpt: str = "",
    seed_offset: int = 0,
) -> list[dict[str, Any]]:
    """Generate a batch of `batch_size` diverse, non-repetitive specialist examples (`chatml` or `preference`)."""
    need_rejected = target_format == "preference"

    if teacher_id.startswith("builtin:"):
        items = [
            _builtin_seed_example(
                persona=persona,
                lenses=lenses,
                response_structure=response_structure,
                anti_patterns=anti_patterns,
                domain_focus=domain_focus,
                idx=seed_offset + i,
                source_excerpt=source_excerpt if i == 0 else "",
            )
            for i in range(batch_size)
        ]
    else:
        sys_prompt = (
            "You are an expert synthetic training-data architect building high-signal post-training examples "
            "to fine-tune a specialized LLM.\n"
            f"TARGET SPECIALIST PERSONA: {persona}\n"
            f"CORE ANALYTICAL LENSES & HOOKS: {lenses}\n"
            f"REQUIRED RESPONSE ARCHITECTURE:\n{response_structure}\n"
            f"STRICT ANTI-PATTERNS TO AVOID IN CHOSEN ANSWERS: {anti_patterns}\n"
            "Return ONLY valid JSON (a JSON array of objects). Never wrap with commentary outside JSON."
        )

        grounding_clause = (
            f"\nGROUND IN THIS SOURCE MATERIAL / FRAMEWORK EXCERPT:\n\"\"\"\n{source_excerpt[:900]}\n\"\"\"\n"
            "Turn the insights in this excerpt into realistic applied scenarios and sharp specialist responses."
            if source_excerpt.strip()
            else ""
        )

        schema_spec = (
            '[{"user": "<realistic nuanced user scenario asking how to read a person/situation or craft a hook>", '
            '"chosen": "<deep, structured specialist analysis following the Required Response Architecture with exact verbatim script>", '
            '"rejected": "<typical mediocre, generic, surface-level chatbot answer exhibiting the Anti-Patterns>"}]'
            if need_rejected
            else '[{"user": "<realistic nuanced user scenario asking how to read a person/situation or craft a hook>", '
            '"chosen": "<deep, structured specialist analysis following the Required Response Architecture with exact verbatim script>"}]'
        )

        user_prompt = (
            f"Generate {batch_size} distinct, realistic, high-stakes training example(s).\n"
            f"SCENARIO ANGLE FOR THIS BATCH: {domain_focus or 'High-stakes interpersonal, negotiation, or strategic subtext'}.\n"
            f"{grounding_clause}\n"
            "Make the user prompt a realistic 2-3 sentence scenario with concrete dialogue, micro-behaviors, or stakes (never a 2-word topic label).\n"
            "Keep `chosen` razor-sharp, dense, and actionable (110-165 words, zero filler) with a verbatim quote/script.\n"
            f"Output JSON array matching this exact schema:\n{schema_spec}"
        )

        per_item_budget = 520 if need_rejected else 420
        raw = _call_teacher_text(
            teacher_id=teacher_id,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_tokens=per_item_budget * max(1, batch_size),
        )
        extracted = _extract_json_array_or_obj(raw)
        items = []
        for obj in extracted:
            u = str(obj.get("user") or obj.get("prompt") or obj.get("scenario") or "").strip()
            c = str(obj.get("chosen") or obj.get("assistant") or obj.get("response") or "").strip()
            rej = str(obj.get("rejected") or "").strip()
            if u and c:
                if need_rejected and not rej:
                    rej = (
                        "Consider having an open, empathetic conversation to clarify expectations, "
                        "listen actively to all stakeholders, and align on next steps collaboratively."
                    )
                items.append({"user": u, "chosen": c, "rejected": rej})

        if not items:
            # Graceful fallback if a small local model emitted malformed JSON on one batch
            items = [
                _builtin_seed_example(
                    persona=persona,
                    lenses=lenses,
                    response_structure=response_structure,
                    anti_patterns=anti_patterns,
                    domain_focus=domain_focus,
                    idx=seed_offset + i,
                    source_excerpt=source_excerpt,
                )
                for i in range(batch_size)
            ]

    formatted_rows: list[dict[str, Any]] = []
    compact_system = f"You are {persona.rstrip('.')}."
    for it in items[:batch_size]:
        if target_format == "preference":
            formatted_rows.append(
                {
                    "prompt": it["user"],
                    "chosen": it["chosen"],
                    "rejected": it["rejected"],
                }
            )
        else:
            formatted_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": compact_system},
                        {"role": "user", "content": it["user"]},
                        {"role": "assistant", "content": it["chosen"]},
                    ],
                    "_preview_user": it["user"],
                    "_preview_chosen": it["chosen"],
                    "_preview_rejected": it.get("rejected", ""),
                }
            )
    return formatted_rows


def preview_specialist_synthesis(spec: dict[str, Any]) -> dict[str, Any]:
    """Generate 2 live preview rows synchronously so the user can inspect quality before full batch synthesis."""
    teachers = discover_teacher_engines()
    teacher_id = str(spec.get("teacher_id") or (teachers[0]["id"] if teachers else "builtin:blueprint-seed"))
    domains = [d.strip() for d in (spec.get("domains") or []) if str(d).strip()]
    domain_focus = domains[0] if domains else "High-stakes behavioral subtext and strategic framing"

    target_fmt = "preference" if spec.get("target_format") == "preference" else "chatml"
    rows = generate_specialist_batch(
        teacher_id=teacher_id,
        persona=str(spec.get("persona") or SPECIALIST_BLUEPRINTS[0]["persona"]),
        lenses=str(spec.get("lenses") or SPECIALIST_BLUEPRINTS[0]["lenses"]),
        response_structure=str(spec.get("response_structure") or SPECIALIST_BLUEPRINTS[0]["response_structure"]),
        anti_patterns=str(spec.get("anti_patterns") or SPECIALIST_BLUEPRINTS[0]["anti_patterns"]),
        target_format=target_fmt,
        batch_size=min(int(spec.get("count", 2)), 2),
        domain_focus=domain_focus,
        source_excerpt=str(spec.get("source_notes") or ""),
        seed_offset=0,
    )

    previews = []
    for r in rows:
        if target_fmt == "preference":
            previews.append(
                {
                    "scenario": r["prompt"],
                    "chosen": r["chosen"],
                    "rejected": r["rejected"],
                }
            )
        else:
            previews.append(
                {
                    "scenario": r.get("_preview_user") or r["messages"][1]["content"],
                    "chosen": r.get("_preview_chosen") or r["messages"][2]["content"],
                    "rejected": r.get("_preview_rejected") or "",
                }
            )

    return {
        "teacher_id": teacher_id,
        "target_format": target_fmt,
        "examples": previews,
    }


def _collect_source_chunks(source_notes: str, source_dataset_id: Optional[str]) -> list[str]:
    chunks: list[str] = []
    if source_notes and source_notes.strip():
        for para in re.split(r"\n\s*\n", source_notes.strip()):
            if len(para.strip()) >= 30:
                chunks.append(para.strip())
        if not chunks:
            chunks.append(source_notes.strip())

    if source_dataset_id:
        with session_scope() as session:
            ds = session.get(Dataset, source_dataset_id)
            if ds:
                for p in (ds.train_path, ds.val_path):
                    if p and Path(p).exists():
                        for line in Path(p).read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            obj = json.loads(line)
                            txt = str(
                                obj.get("text")
                                or obj.get("output")
                                or obj.get("instruction")
                                or json.dumps(obj, ensure_ascii=False)
                            ).strip()
                            if len(txt) >= 40:
                                chunks.append(txt[:900])
    return chunks


def enqueue_synthesis_job(spec: dict[str, Any]) -> Job:
    """Enqueue background specialist dataset synthesis job with live row-by-row progress."""
    assert_disk_headroom(extra_needed_gb=0.2)
    teachers = discover_teacher_engines()
    teacher_id = str(spec.get("teacher_id") or (teachers[0]["id"] if teachers else "builtin:blueprint-seed"))
    num_examples = max(4, min(int(spec.get("num_examples") or 24), 400))
    target_fmt = "preference" if spec.get("target_format") == "preference" else "chatml"
    ds_name = str(spec.get("name") or "Behavioral Analyst & Strategist").strip()

    job_id = new_id("job")
    payload = {
        "name": ds_name,
        "teacher_id": teacher_id,
        "target_format": target_fmt,
        "num_examples": num_examples,
        "persona": str(spec.get("persona") or SPECIALIST_BLUEPRINTS[0]["persona"]),
        "lenses": str(spec.get("lenses") or SPECIALIST_BLUEPRINTS[0]["lenses"]),
        "response_structure": str(spec.get("response_structure") or SPECIALIST_BLUEPRINTS[0]["response_structure"]),
        "anti_patterns": str(spec.get("anti_patterns") or SPECIALIST_BLUEPRINTS[0]["anti_patterns"]),
        "domains": spec.get("domains") or SPECIALIST_BLUEPRINTS[0]["domains"],
        "source_notes": str(spec.get("source_notes") or ""),
        "source_dataset_id": spec.get("source_dataset_id") or None,
        "stage_label": f"Synthesizing 0/{num_examples} examples via {teacher_id}...",
    }

    with session_scope() as session:
        job = Job(
            id=job_id,
            name=f"Synthesize Dataset: {ds_name}",
            job_type="synthesize_dataset",
            engine=teacher_id.split(":", 1)[0],
            compute_target="local-mlx",
            status="queued",
            current_step=0,
            total_steps=num_examples,
            progress=0.0,
            latest_metrics_json=json.dumps(payload),
        )
        session.add(job)
        session.commit()
        session.refresh(job)

    q = get_queue()
    rq_job = q.enqueue("lab.worker.execute_job", job.id, job_timeout=7200)
    with session_scope() as session:
        j = session.get(Job, job.id)
        if j:
            j.rq_job_id = rq_job.id
            session.add(j)
            session.commit()
            session.refresh(j)
            return j
    return job


def run_synthesis_job(job_id: str) -> dict[str, Any]:
    """Worker execution for `job_type == 'synthesize_dataset'`."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        spec = json.loads(job.latest_metrics_json or "{}")

    teacher_id = str(spec["teacher_id"])
    target_fmt = str(spec.get("target_format") or "chatml")
    total = int(spec.get("num_examples") or 24)
    domains: list[str] = [str(d).strip() for d in (spec.get("domains") or []) if str(d).strip()]
    if not domains:
        domains = SPECIALIST_BLUEPRINTS[0]["domains"]

    source_chunks = _collect_source_chunks(
        str(spec.get("source_notes") or ""),
        spec.get("source_dataset_id"),
    )

    generated: list[dict[str, Any]] = []
    batch_sz = 4 if teacher_id.startswith("builtin:") else 1
    batch_idx = 0

    append_job_log(job_id, f"Synthesizing {total} '{spec['name']}' examples ({target_fmt}) using {teacher_id}...")

    while len(generated) < total:
        # Check for user cancellation
        with session_scope() as session:
            cur_job = session.get(Job, job_id)
            if cur_job and cur_job.status == "cancelled":
                append_job_log(job_id, "Synthesis cancelled by user.")
                return {"status": "cancelled", "generated": len(generated)}

        need_now = min(batch_sz, total - len(generated))
        domain_focus = domains[batch_idx % len(domains)]
        excerpt = source_chunks[batch_idx % len(source_chunks)] if source_chunks else ""

        rows = generate_specialist_batch(
            teacher_id=teacher_id,
            persona=spec["persona"],
            lenses=spec["lenses"],
            response_structure=spec["response_structure"],
            anti_patterns=spec["anti_patterns"],
            target_format=target_fmt,
            batch_size=need_now,
            domain_focus=domain_focus,
            source_excerpt=excerpt,
            seed_offset=len(generated),
        )
        for r in rows:
            clean_r = {k: v for k, v in r.items() if not k.startswith("_preview_")}
            generated.append(clean_r)

        batch_idx += 1
        done_n = min(len(generated), total)
        with session_scope() as session:
            j = session.get(Job, job_id)
            if j:
                j.current_step = done_n
                j.total_steps = total
                j.progress = round(done_n / max(total, 1), 3)
                spec["stage_label"] = f"Generated {done_n}/{total} specialist examples ({domain_focus[:48]}...)"
                j.latest_metrics_json = json.dumps(spec)
                session.add(j)
                session.commit()
        append_job_log(job_id, f"Generated {done_n}/{total} examples (angle: {domain_focus[:60]})")

    ds = _ingest_raw_records(
        name=spec["name"],
        source_type="synthetic",
        source_ref=f"synthesized:{teacher_id}",
        raw_rows=generated[:total],
        target_format=target_fmt,
    )

    with session_scope() as session:
        j = session.get(Job, job_id)
        if j:
            j.dataset_id = ds.id
            j.current_step = total
            j.progress = 1.0
            spec["created_dataset_id"] = ds.id
            spec["created_dataset_name"] = ds.name
            spec["stage_label"] = f"Ready: {ds.name} ({ds.train_rows} train / {ds.val_rows} val rows)"
            j.latest_metrics_json = json.dumps(spec)
            session.add(j)
            session.commit()

    append_job_log(job_id, f"Saved dataset {ds.id} ('{ds.name}'): {ds.train_rows} train / {ds.val_rows} val rows.")
    return {"dataset_id": ds.id, "name": ds.name, "row_count": ds.row_count}


def blend_specialist_and_anchor_datasets(
    *,
    specialist_dataset_id: str,
    anchor_dataset_id: str,
    specialist_ratio: float = 0.8,
    max_total_rows: int = 300,
    target_format: str = "chatml",
    name: Optional[str] = None,
) -> Dataset:
    """Create an anti-forgetting training mix (e.g., 80% bespoke Behavioral Strategist + 20% general ChatML anchor)."""
    specialist_ratio = min(max(float(specialist_ratio), 0.1), 0.95)
    with session_scope() as session:
        spec_ds = session.get(Dataset, specialist_dataset_id)
        anc_ds = session.get(Dataset, anchor_dataset_id)
        if not spec_ds or not anc_ds:
            raise ValueError("Both specialist_dataset_id and anchor_dataset_id must exist.")
        spec_name = spec_ds.name
        anc_name = anc_ds.name

        def _read_all(d: Dataset) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            for p in (d.train_path, d.val_path):
                if p and Path(p).exists():
                    for ln in Path(p).read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            out.append(json.loads(ln))
            return out

        spec_rows = _read_all(spec_ds)
        anc_rows = _read_all(anc_ds)

    if not spec_rows:
        raise ValueError(f"Specialist dataset '{spec_name}' has 0 rows.")
    if not anc_rows:
        raise ValueError(f"Anchor dataset '{anc_name}' has 0 rows.")

    rng = random.Random(42)
    spec_copy = spec_rows[:]
    anc_copy = anc_rows[:]
    rng.shuffle(spec_copy)
    rng.shuffle(anc_copy)

    # Size anchor slice relative to available specialist rows (up to max_total_rows)
    chosen_spec_n = min(len(spec_copy), max(1, int(round(max_total_rows * specialist_ratio))))
    chosen_anc_n = min(
        len(anc_copy),
        max(1, int(round(chosen_spec_n * ((1.0 - specialist_ratio) / specialist_ratio)))),
    )

    combined = spec_copy[:chosen_spec_n] + anc_copy[:chosen_anc_n]
    rng.shuffle(combined)

    pct = int(round(specialist_ratio * 100))
    blend_title = name or f"{spec_name} ({pct}% Mix + {100 - pct}% Replay)"
    return _ingest_raw_records(
        name=blend_title,
        source_type="synthetic",
        source_ref=f"blend:{specialist_dataset_id}+{anchor_dataset_id}",
        raw_rows=combined,
        target_format=target_format,
    )
