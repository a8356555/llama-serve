# W1 Day 1 Checklist — Human Actions

> Plan Task 1 (repo scaffold) is **DONE** — first commit `84b415f` already on `main`.
> The remaining W1 Day 1-2 work below is human-only — credit applications, social posts, messaging Google contacts, Colab subscription. Total time: ~3.5 hr (can spread across 2 days).
>
> **Order matters:** Lambda Cloud (Step 5, 1-2 wk wait) and HuggingFace research (Step 4, competitive) go FIRST — they have time-compound. The rest can be batched in any order.

---

## A. Free-credit application sprint — ~2 hr (Plan Task 2)

Open each link, apply, then update `docs/scripts/credits_tracker.md` (status / applied date / amount).

### A1. Lambda Cloud research credits — DO FIRST (~30 min) ⏰ 1-2 wk audit

- Link: https://lambdalabs.com/service/gpu-cloud → find "Research credits" or "Talk to sales"
- Direct form (try): https://lambdalabs.com/research-credits
- Pitch (copy-paste, adjust name):

```
LlamaServe is a public reference repo (https://github.com/a8356555/llama-serve) demonstrating production-grade LLM inference engineering — vLLM, eval harness, KServe, TensorRT-LLM head-to-head, multi-LoRA scheduling. Companion to my OSS RAG quality tool ragq (https://github.com/a8356555/ragq).

Targeting NVIDIA Taipei / inference platform companies. Need ~30-60 GPU hours of A100 / H100 access for TensorRT-LLM benchmark at 7-8B and multi-LoRA serving experiments (W8 + W11 of project). 6 blog posts will credit Lambda for all GPU usage. Public repo will include reproducibility scripts.

Single-engineer, 4-month project window starting now.
```

### A2. HuggingFace research compute — DO SECOND (~30 min) ⏰ competitive

- Read: https://huggingface.co/docs/hub/en/spaces-gpus
- Apply via Spaces ZeroGPU / research form linked from https://huggingface.co/spaces
- Pitch: "LlamaServe — open inference platform with eval harness. Need GPU time for vLLM + TensorRT-LLM benchmark comparison at 7-8B scale. Will publish all numbers + reproducibility code; 6 blog posts to follow."

### A3. NVIDIA Developer Program (~5 min)

- Link: https://developer.nvidia.com/developer-program → click "Join"
- Fill: name, email, country (Taiwan), occupation (Software Engineer)
- Confirm email
- After signup browse https://www.nvidia.com/en-us/data-center/dgx-cloud/ for DGX Cloud trial CTA — note expiry / credit value

### A4. Modal startup credits (~10-15 min)

- Sign up: https://modal.com/signup (GitHub OAuth)
- After login, look for in-app credit banner OR apply via docs/contact
- Project description:

```
LlamaServe — open-source reference LLM serving platform, single-engineer educational project, 4-month build window, evaluating Modal for serverless GPU inference benchmarks vs RunPod / Colab.
```

### A5. Together.ai free tier (~5 min)

- Sign up: https://api.together.ai/signin
- Copy API key → store in `~/.env.llama-serve` (create file, `chmod 600`)
- $5 free balance auto-granted

### A6. Vast.ai Discord (~10 min)

- Sign up: https://vast.ai
- Join Discord: https://discord.gg/vast
- Stay subscribed — promo credits posted occasionally in #announcements

---

## B. Visibility track kickoff — ~1 hr (Plan Task 3)

### B1. LinkedIn first post (~20 min)

Copy-paste, adjust to your voice, post:

```
Starting an 18-week build: LlamaServe.

A reference LLM serving platform that pairs with my existing OSS tool ragq — together they cover inference + evaluation, the two halves of running LLMs in production.

Why now: 2026 is the year of inference commoditisation. NVIDIA Dynamo, NIM, Together, Fireworks, Bedrock are all converging on managed LLM serving. The question stops being "can I serve a model" and becomes "can I evaluate, schedule, attribute cost, and debug it under real load." I'm building LlamaServe to live in that gap.

What's coming: vLLM benchmarks at 3B + 8B, calibrated eval harness with CI auto-rollback, KServe with smart HPA, TensorRT-LLM head-to-head, multi-LoRA scheduling with cost attribution, OTel observability with SLO. Public repo + blog posts as I go.

Following along welcome — would especially love to hear from people doing inference at scale: what's the metric you wish more platforms tracked?

#mlsys #vllm #LLM #inference
```

Log in `docs/scripts/visibility_log.md`.

### B2. Twitter / X warm-up (~10 min)

Open https://twitter.com — follow:

- @vllm_project
- @sgl_project
- @hwchase17 (LangChain)
- @anyscalecompute
- @modal_labs
- @togethercompute
- @nvidia_ai
- @huggingface
- Search "TensorRT-LLM" → follow top contributors

Like 3-5 recent posts to warm the algorithm.

### B3. GitHub watches (~5 min)

```bash
gh auth login  # if not already authed
gh repo view vllm-project/vllm --web   # then click Watch → Releases only
gh repo view sgl-project/sglang --web
gh repo view kserve/kserve --web
gh repo view NVIDIA/TensorRT-LLM --web
```

### B4. Google network — 2 messages (~15 min) ⚠️ DO NOT SKIP

Pick the 2 Google contacts you trust most. Send to **1 today, 1 tomorrow** (not batched — feels less spammy):

```
Hey [name], hope you're well!

Quick ask — I'm spending the next ~4 months building a reference LLM serving platform (LlamaServe) and I already maintain an OSS RAG quality tool (ragq). Targeting AI infra / inference engineering roles around late 2026.

NVIDIA Taipei is on my list but I don't know anyone there. Would you happen to know someone on the inference / Triton / NIM side I could chat with? Even a 15-min informational chat would help a lot. Thanks either way!
```

Log both in `docs/scripts/visibility_log.md`.

---

## C. Colab Pro+ subscription — ~30 min (Plan Task 4)

### C1. Subscribe (~5 min)

- Open https://colab.research.google.com/signup
- Choose **Pro+** (~NT$1,500/mo) — gives L4 / A100 access + 24-hr runtimes
- Add payment

### C2. Create dev notebook (~5 min)

- New notebook in Colab
- File → Save in Drive → name `llamaserve-dev.ipynb`
- Pin to Drive starred folder

### C3. Boot Llama-3.2-3B via vLLM (~20 min)

Cell 1 (env):
```python
!nvidia-smi
!pip install -q vllm==0.7.3 openai pandas
```

Cell 2 (serve — Runtime → Change runtime type → L4 GPU first):
```python
import subprocess, time, httpx

proc = subprocess.Popen(
    ["python", "-m", "vllm.entrypoints.openai.api_server",
     "--model", "meta-llama/Llama-3.2-3B-Instruct",
     "--host", "0.0.0.0", "--port", "8000", "--max-model-len", "4096"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

for _ in range(120):
    time.sleep(2)
    try:
        r = httpx.get("http://localhost:8000/v1/models", timeout=2)
        if r.status_code == 200:
            print("vLLM up:", r.json()); break
    except Exception:
        pass
else:
    print("Timeout waiting for vLLM")
```

Cell 3 (test):
```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")
resp = client.chat.completions.create(
    model="meta-llama/Llama-3.2-3B-Instruct",
    messages=[{"role": "user", "content": "Explain TTFT in one sentence."}],
    max_tokens=80)
print(resp.choices[0].message.content)
```

⚠️ If model gated: run `!huggingface-cli login` first and accept Llama-3.2 terms on https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct.

### C4. Document (~5 min)

Save Colab notes to `docs/scripts/colab_setup.md` (I'll do this next session, or copy from plan §Task 4 Step 6).

---

## D. End-of-day commit

```bash
cd ~/Projects/alan/llama-serve
git add docs/scripts/credits_tracker.md docs/scripts/visibility_log.md
git commit -m "chore: W1 day 1 — credit apps + visibility kickoff"
```

---

## Done criteria for W1 Day 1

- [ ] 6 free-credit applications submitted
- [ ] LinkedIn post live
- [ ] Twitter following 9+ accounts, 3-5 likes done
- [ ] 4 GitHub repo watches set
- [ ] 1 Google contact messaged today (1 tomorrow)
- [ ] Colab Pro+ subscribed
- [ ] Llama-3.2-3B booted in Colab + completion test passed
- [ ] `credits_tracker.md` + `visibility_log.md` updated and committed

When all 8 boxes ticked → W1 Day 1 done. Move to Plan Task 5 (ragq Phase 7 sprint scoping) next session.
