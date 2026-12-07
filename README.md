# I4Twins Multi-Skill Agent | عامل چندمهارتی I4Twins

**Languages / زبان‌ها:** [English](#english) · [فارسی](#فارسی)

---

## English

A small, test-driven **LangGraph agent** that takes one free-form message (**English or Persian**),
decides which of four skills it needs (at most two), runs them, and returns a single answer.

| Skill | What it does |
|---|---|
| `summarizer` | Faithful, short summaries that keep names, numbers and dates exact |
| `translator` | Translation with first-class Persian ⇄ English support (Persian orthography, ZWNJ, digits) |
| `calculator` | Math via a **deterministic AST evaluator**; the LLM only extracts the expression, it never computes |
| `general_chat` | Greetings, small talk and anything outside the other three |



### Highlights

- **Structured routing.** One LLM call returns a Pydantic-validated plan (`RouterDecision`) with up to two steps,
  a confidence score and an optional clarifying question. Invalid JSON is repaired once, then handled by a fallback.
- **Chained and independent multi-skill requests.** “Summarize *then* translate” feeds step 1's output into step 2;
  “Translate X and what is 15×7?” runs two independent steps and returns a numbered, labeled answer.
- **Safe calculator.** Whitelisted AST (no `eval`), Persian/Arabic-Indic digits and Persian/English operator words,
  percentages, and hard DoS guards (expression length, node count, exponent size, result size).
- **Prompt-injection aware.** User text is wrapped in `<user_input>` tags and instructions found *inside* the text are
  treated as content. This reduces the risk; it does not eliminate it (see [Limitations](#limitations)).
- **Graceful failure.** Empty or over-long input is rejected without an LLM call; rate limits retry with exponential
  backoff; the CLI and UI stay alive on any error.
- **Fast tests, zero quota.** The whole suite runs against a scripted fake LLM — no network, no API key.

### Quick start

```bash
git clone https://github.com/sobhansalimy/i4twins-agent.git && cd i4twins-agent
py -3.12 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui]"
cp .env.example .env                                  # put your free OpenRouter key in .env
```

Get a free key at <https://openrouter.ai/keys>.

#### Streamlit demo

```bash
streamlit run streamlit_app.py
```

The demo UI adds, on top of the exact same graph the CLI uses:

- one-click **example prompts** (Persian math, chained, independent, ambiguous, prompt-injection, …)
- a live **node-by-node progress** log while the agent runs
- the **router's decision**: language, confidence, reasoning and execution plan
- a **graph view** with the executed path highlighted
- **latency and LLM-call count** per request (useful on a rate-limited free tier)
- automatic right-to-left rendering for Persian text, and a short session history

You can paste the API key in the sidebar instead of using `.env`. It stays in the browser session and is never logged.

#### Command line

```bash
python main.py -p "۱۲ ضربدر ۳ به علاوه ۵"          # single prompt
python main.py -f prompt.txt                        # prompt from a UTF-8 file
echo "Summarize: ..." | python main.py              # prompt from stdin
python main.py                                      # interactive (""" starts/ends multi-line input)
python main.py -v -p "..."                          # print router decision and per-step output to stderr
python main.py --rtl -p "..."                       # RLM marks for bidi-aware terminals
```

### How it works

```mermaid
flowchart LR
    START([START]) --> router
    router -->|"no executable plan"| fallback
    router -->|"step 1"| skill1["skill<br/>summarizer · translator ·<br/>calculator · general_chat"]
    skill1 -->|"step 2 planned"| skill2["second skill<br/>(chained or independent)"]
    skill1 -->|"done"| finalize
    skill2 --> finalize
    finalize --> END([END])
    fallback --> END
```

1. **Router** – one structured LLM call → `RouterDecision` (`user_language`, `reasoning`, `steps[≤2]`, `confidence`,
   `needs_clarification`). Pure conditional edges then pick the first skill or the fallback.
2. **Skills** – each receives a typed `SkillRequest`. A *chained* step gets only the previous output plus the router's
   instruction (not the raw prompt), so the model cannot translate the wrong text.
3. **Finalize** – one step → its output; chained → the last output; independent → both, numbered and labeled in the
   user's language:

   ```
   1. Translation:
   صبح بخیر

   2. Calculation:
   Result: 105
   (expression: 15*7)
   ```
4. **Fallback** – empty/too-long input and clarifications cost **zero** LLM calls; low confidence or a broken router
   response gets a best-effort `general_chat` reply.

### Router contract and graph state

The router returns a Pydantic-validated `RouterDecision` with:

- `user_language`: the user's language as an ISO 639-1 code (for example, `fa`)
- `reasoning`: a short explanation of the routing choice
- `steps`: an ordered plan containing at most two steps. Each step carries `skill`, `instruction`,
  `input_text`, `use_previous_output`, and `target_language`
- `confidence`: a value between `0` and `1`
- `needs_clarification` and `clarification_question`

The schema enforces these constraints:

- A plan contains no more than two steps, and a skill can appear at most once.
- The first step cannot consume a previous step's output.
- Two independent steps must each provide their own `input_text`.
- A clarification request must include a question and cannot coexist with executable steps.

The graph state (`AgentState`) keeps the original request and execution progress separate:

| Field | Purpose |
|---|---|
| `user_prompt` | Original user message, unchanged |
| `decision` | Validated `RouterDecision` |
| `fallback_reason` | Why execution was routed to fallback, when applicable |
| `step_index` | Index of the next step to execute |
| `outputs` | Accumulated `StepResult` items, using an append reducer |
| `final_answer` | Final response returned to the user |

Each skill receives a typed `SkillRequest` containing the relevant prompt, router instruction,
target text, chain flag, user language, and translation target language.

### Multi-skill execution

**Chained execution** is used when the output of one skill is the input to the next. For example,
“summarize this and translate it into English” runs `summarizer → translator`. The router sets
`use_previous_output=true` for the second step. That step receives only the previous result and
the router's instruction—not the original raw prompt—so the translator works on the summary
rather than accidentally translating the source text. The final answer is the last step's output.

Supported examples include summarize → translate, translate → summarize, and calculate → translate.

**Independent execution** is used when the user asks for separate tasks, such as translating
“Good morning” and calculating `15*7`. The router supplies a distinct `input_text` for each step.
Both steps run, and their outputs are combined into a numbered, labeled response in the user's
language.

Steps currently run sequentially, including independent ones. Parallel execution is deliberately
not used in this prototype: it would be incorrect for chained tasks, and the expected latency
benefit for independent tasks is small. A production version could use LangGraph fan-out for
independent steps.

### Safe calculator details

The LLM does not perform arithmetic. It may extract an expression from a word problem; a
deterministic AST evaluator performs the calculation. Direct mathematical expressions use a
fast path and are sent to the evaluator without an extraction call whenever possible.

Input normalization supports Persian and Arabic-Indic digits, decimal/thousands separators,
common mathematical symbols, Persian and English operator words, percentages, and ZWNJ
(word-joiner) variants.

The AST evaluator uses a whitelist. Supported operators are `+`, `-`, `*`, `/`, and `**`,
along with unary signs. Supported functions are `sqrt`, `cbrt`, `pow`, `abs`, `round`,
`floor`, `ceil`, `log`, `ln`, and `log10`; constants are `pi` and `e`.
Other syntax—including strings, lambdas, comparisons, floor division (`//`), and modulo
(`%` as a remainder operator)—is rejected. No raw Python `eval` is used.

| DoS guard | Limit |
|---|---:|
| Expression length | 200 characters |
| AST node count | 100 |
| Integer exponent | 10,000, with a digit-count estimate before evaluation |
| Absolute result size | `1e300`, checked after each operation |

Errors such as division by zero, malformed expressions, invalid function domains, and oversized
results are returned as defined error codes with user-facing messages rather than uncaught
evaluation exceptions. Integer results remain exact; decimal results are formatted to 12
significant digits. Persian-facing output uses Persian digits and decimal separators.

Known calculator exclusions include modulo, floor division, trigonometric functions, and variables.
The tool does not itself remove ASCII thousands separators such as `1,000`; expression extraction
may normalize these in word-problem requests.

### Failure handling and design assumptions

- Empty input and input exceeding `MAX_INPUT_CHARS` are rejected before an LLM call.
- A clarification request returns the router's question without another LLM call.
- `no_skill`, low-confidence, and invalid-router-output cases use a best-effort `general_chat`
  fallback. Confidence is treated as an uncalibrated signal; clarification and an empty plan
  are the primary routing conditions.
- Router output is validated with Pydantic. If it is invalid, the model gets one repair attempt;
  a second invalid response is sent to fallback.
- Network errors and rate limits are retried with exponential backoff. If the service remains
  unavailable, the user receives a bilingual availability message.
- An empty model response is retried once. Unexpected errors are logged and converted to a
  short user-facing message; the CLI/UI interaction loop remains available.

Current behavior assumptions:

1. If no translation target is specified, Persian is translated to English; other source languages
   are translated to Persian.
2. The default summary is 2–4 sentences, or 3–5 bullets for multi-topic input, and is shorter
   than the source.
3. Calculate → translate is a valid chain. Nonsensical chains such as summarize → calculator
   are not planned; if no expression can be extracted, the calculator returns a clear message.
4. The response language follows the user's language, except that a translation skill returns
   the requested target language.
5. Calculator output uses Persian numerals for Persian-language users.
6. Each request is independent; there is no conversational memory. Input is accepted through
   the CLI prompt, a UTF-8 file, stdin, or the interactive loop.
7. The input limit defaults to 8,000 characters and is configurable.
8. Calculations requiring external/live data (for example, current exchange rates or prices) are
   routed to `general_chat`, not treated as calculator expressions.

#### Example requests

| Prompt | Expected route |
|---|---|
| `۱۲ ضربدر ۳ به علاوه ۵` | `calculator` (fast path, no extraction call) |
| `Translate to French: I would like a table for two, please.` | `translator` |
| `Summarize this text then translate it to Persian: …` | `summarizer → translator` (chained) |
| `Translate 'Good morning' to Persian, and also what is 15*7?` | `translator` + `calculator` (independent) |
| `اینو خلاصه کن` | clarification question (no text to work on) |
| `thanks, that helped a lot!` | `general_chat` |

### Configuration

All settings come from environment variables (or `.env`); see [`.env.example`](.env.example).

| Variable | Default | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | – | **Required** |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | Free model, ≤ 35B parameters; a warning is logged if it does not end in `:free` |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | API endpoint |
| `LLM_TEMPERATURE` | `0` | Sampling temperature |
| `LLM_TIMEOUT_S` | `60` | Per-request timeout (seconds) |
| `LLM_MAX_RETRIES` | `4` | Retries with exponential backoff |
| `ROUTER_CONFIDENCE_THRESHOLD` | `0.5` | Below this, the request goes to the fallback |
| `MAX_INPUT_CHARS` | `8000` | Longer input is rejected without an LLM call |
| `LOG_LEVEL` | `WARNING` | Logging level |

Free `:free` models can be withdrawn or rate-limited at any time, so check the model page before a demo.
Each request costs 1–3 LLM calls.

### Testing

```bash
pytest -q                          # offline: scripted fake LLM, no API key, no quota
python scripts/smoke_live.py all   # optional live checks against the real model (uses free-tier requests)
```

`smoke_live.py` accepts `router`, `skills`, `graph` or `all` and writes UTF-8 output to `smoke_output.txt`.

### Evaluation

Live evaluation was run with `openai/gpt-oss-120b`.

| Run | Cases | Overall pass | Routing accuracy | Avg latency | Avg LLM calls |
|---|---:|---:|---:|---:|---:|
| `v1` | 22 | 100% (22/22) | 100% (22/22) | 14.7s | 1.82 |
| `smoke` | 3 | 100% (3/3) | 100% (3/3) | 2.9s | 0.67 |

The `v1` run covered calculator (6), translator (3), summarizer (2), chained (1),
independent (2), clarification (2), general chat (2), injection (2), and input guards (2).
Every category passed; no failures were recorded. The smoke run covered calculator,
clarification, and input guard cases; all passed.

The full 22-case dataset is available in [`eval/dataset.jsonl`](eval/dataset.jsonl).
Each case specifies its prompt and expected routing; the results files record the
actual skills, checks, answer, latency, and LLM-call count. These are results from
small, hand-written evaluation sets and should be treated as smoke-level signals,
not a representative benchmark. See [`eval/REPORT_v1.md`](eval/REPORT_v1.md) and
[`eval/REPORT_smoke.md`](eval/REPORT_smoke.md) for the reports. Run the evaluation
script with `python eval/run_eval.py` (see its options) to reproduce or extend the evaluation.

### Project structure

```
├── main.py                  # CLI entry point (works without installing the package)
├── streamlit_app.py         # Streamlit demo UI
├── scripts/smoke_live.py    # live smoke checks against the real model
├── src/agent/
│   ├── graph.py             # LangGraph assembly + conditional edges
│   ├── router.py            # routing and fallback reasons
│   ├── schemas.py           # RouterDecision, Step, MathExtraction (Pydantic)
│   ├── state.py             # AgentState, StepResult
│   ├── combine.py           # final-answer assembly
│   ├── llm.py               # OpenRouter client, retries, schema-validated JSON calls
│   ├── trace.py             # UI-independent run tracing, LLM-call counter, graph DOT
│   ├── prompts/             # versioned prompts (router, summarizer, translator, chat, calculator)
│   ├── skills/              # one module per skill + fallback + SkillRequest
│   └── tools/               # safe_math.py (AST evaluator), numerals.py (Persian digits)
└── tests/                   # offline tests with a scripted fake LLM

```

### Design decisions

- **`steps` instead of a flat skill list.** Independent tasks need separate input text per skill; a list of names
  cannot carry that.
- **Sequential, not parallel.** A parallel translator would translate the original text instead of the summary.
  Independent steps could use LangGraph fan-out in production, but the latency gain is small here.
- **`confidence` is a weak signal.** LLM self-reported confidence is uncalibrated; fallback is driven mainly by
  `needs_clarification` and empty plans, with the threshold as a safety net.
- **Prompt output repair over schema enforcement.** The free endpoint offers JSON mode but not schema enforcement, so
  the schema goes in the prompt, Pydantic validates, and the model gets one chance to fix its own error.
- **Deterministic where possible.** Digit conversion, Persian number formatting and math evaluation happen in code,
  never in the LLM.



### Prompt engineering example: factual preservation in Summarizer

This example documents a prompt-design rationale for the summarizer. It is **not presented as a
historical live failure**: the recorded `v1` evaluation passed its summarizer cases. A paired
live comparison of the two prompt versions is still needed before claiming a measured improvement.

**Initial baseline prompt:**

```text
Summarize the following text concisely.

Text:
{input}
```

**Target failure mode:** A generic summarization instruction may produce a fluent summary while
dropping exact names, dates, amounts, or other facts that matter to the user.

**Refined prompt:**

```text
You are a precise summarization assistant.

Summarize the input concisely while preserving the important factual
information.

Rules:
- Preserve names, dates, numbers, amounts, and locations accurately.
- Do not invent or infer facts that are not in the input.
- Do not omit key information that changes the meaning.
- Use the same language as the input unless the user requests otherwise.

Text:
{input}
```

**Evaluation case:** `sum-1` in [`eval/dataset.jsonl`](eval/dataset.jsonl) checks that the summary
retains `Tabriz`, `45`, and `320` from the source text. The recorded `v1` output passed these
checks. To measure the effect of the refinement, run both prompts against the same model and
input, record the outputs, and compare factual preservation using the same checks.

This example explains the intended prompt change; it does not claim that the initial prompt was
run or that the refined prompt caused the recorded `v1` result.

### Limitations

- Persian quality has been evaluated on a small, hand-written live set (22 `v1` cases); the 100% pass rate is not a representative benchmark and needs a larger evaluation set.
- The router's `instruction` text is inserted into skill prompts unescaped: injection resistance is reduced, not solved.
- If the second step fails, the first step's output is lost.
- No memory, auth, database or API server (explicitly out of scope); every request is independent.
- No chunking: input over `MAX_INPUT_CHARS` is rejected.
- A production deployment would need tracing/observability, caching, queueing and rate-limit handling, stronger
  guardrails, streaming, a larger evaluation set, CI, and a second model provider for failover.

### Roadmap / status

- [x] Router, four skills, graph, CLI, offline test suite, Streamlit demo
- [x] Initial evaluation dataset and reports (`eval/`): live `v1` and smoke runs completed (small hand-written sets; see Evaluation)
- [ ] Document a real v1 prompt failure and compare it with the refined version (requires a comparative model run)


### AI assistance disclosure

Claude AI coding assistant were used during development for support with implementation, debugging,
and documentation. The final architecture, code integration, testing, and project decisions
were reviewed and carried out by the author.

[↑ Back to top](#i4twins-multi-skill-agent--عامل-چندمهارتی-i4twins) · [فارسی ↓](#فارسی)

---

## فارسی

<div dir="rtl">

یک **عامل LangGraph** کوچک و تست‌محور: یک پیام آزاد (**فارسی یا انگلیسی**) می‌گیرد، تشخیص می‌دهد به کدام مهارت‌ها نیاز دارد (حداکثر دو مهارت)، آن‌ها را اجرا می‌کند و یک پاسخ نهایی برمی‌گرداند.

| مهارت | کار |
|---|---|
| `summarizer` | خلاصه‌ی وفادار و کوتاه، با حفظ دقیق نام، عدد و تاریخ |
| `translator` | ترجمه با پشتیبانی کامل فارسی ⇄ انگلیسی (رسم‌الخط، نیم‌فاصله، ارقام فارسی) |
| `calculator` | محاسبه با **ارزیاب AST قطعی**؛ مدل زبانی فقط عبارت را استخراج می‌کند و هرگز عدد حدس نمی‌زند |
| `general_chat` | سلام و احوال‌پرسی، گفت‌وگوی عمومی و هر چیز خارج از سه مهارت دیگر |


### ویژگی‌های کلیدی

- **مسیریابی ساخت‌یافته:** یک فراخوانی LLM یک برنامه‌ی اعتبارسنجی‌شده با Pydantic (`RouterDecision`) می‌دهد: حداکثر دو گام، امتیاز اطمینان و در صورت نیاز یک سؤال شفاف‌سازی. خروجی نامعتبر یک‌بار ترمیم می‌شود و بعد به fallback می‌رود.
- **درخواست‌های چندمهارتی زنجیره‌ای و مستقل:** «خلاصه کن و بعد ترجمه کن» خروجی گام اول را به گام دوم می‌دهد؛ «این را ترجمه کن و ۱۵×۷ چند می‌شود؟» دو گام مستقل اجرا می‌کند و پاسخ شماره‌دار و برچسب‌دار برمی‌گرداند.
- **ماشین‌حساب ایمن:** AST با فهرست سفید (بدون `eval`)، ارقام فارسی/عربی-هندی، واژه‌های عملگر فارسی و انگلیسی، درصد، و محافظ‌های DoS (طول عبارت، تعداد گره، اندازه‌ی توان و نتیجه).
- **آگاه به تزریق پرامپت:** متن کاربر در تگ `<user_input>` قرار می‌گیرد و دستورهای داخل متن «محتوا» حساب می‌شوند. این کار ریسک را کم می‌کند، نه حذف (بخش [محدودیت‌ها](#محدودیتها)).
- **شکست مدیریت‌شده:** ورودی خالی یا خیلی بلند بدون فراخوانی LLM رد می‌شود؛ محدودیت نرخ با backoff نمایی تکرار می‌شود؛ CLI و UI با هر خطا زنده می‌مانند.
- **تست سریع و بدون سهمیه:** کل مجموعه‌تست با یک LLM ساختگی اجرا می‌شود؛ بدون شبکه و بدون کلید API.

### شروع سریع

<div dir="ltr">

```bash
git clone https://github.com/sobhansalimy/i4twins-agent.git && cd i4twins-agent
py -3.12 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui]"
cp .env.example .env                                  # put your free OpenRouter key in .env
```

</div>

کلید رایگان را از <https://openrouter.ai/keys> بگیرید و در فایل `.env` قرار دهید.

#### دموی Streamlit

<div dir="ltr">

```bash
streamlit run streamlit_app.py
```

</div>

رابط دمو روی همان گرافِ CLI این امکانات را اضافه می‌کند:

- نمونه‌پرامپت‌های یک‌کلیکی (ریاضی فارسی، زنجیره‌ای، مستقل، مبهم، تزریق پرامپت و ...)
- گزارش زنده‌ی **اجرای گره‌به‌گره**
- **تصمیم مسیریاب:** زبان، اطمینان، استدلال و برنامه‌ی اجرا
- **نمای گراف** با مسیر اجراشده‌ی پررنگ
- **زمان پاسخ و تعداد فراخوانی LLM** برای هر درخواست (مفید روی سطح رایگان با محدودیت نرخ)
- نمایش خودکار راست‌به‌چپ برای متن فارسی و تاریخچه‌ی کوتاه نشست

به‌جای `.env` می‌توانید کلید را در نوار کناری وارد کنید؛ فقط در نشست مرورگر می‌ماند و لاگ نمی‌شود.

#### خط فرمان

<div dir="ltr">

```bash
python main.py -p "۱۲ ضربدر ۳ به علاوه ۵"          # single prompt
python main.py -f prompt.txt                        # prompt from a UTF-8 file
echo "Summarize: ..." | python main.py              # prompt from stdin
python main.py                                      # interactive (""" starts/ends multi-line input)
python main.py -v -p "..."                          # router decision and per-step output to stderr
python main.py --rtl -p "..."                       # RLM marks for bidi-aware terminals
```

</div>

| گزینه | توضیح |
|---|---|
| `-p` | یک پیام مستقیم |
| `-f` | خواندن پیام از فایل UTF-8 |
| بدون گزینه + stdin | خواندن پیام از ورودی استاندارد |
| بدون گزینه | حالت تعاملی (`"""` شروع/پایان ورودی چندخطی) |
| `-v` | نمایش تصمیم مسیریاب و خروجی هر گام در stderr |
| `--rtl` | افزودن علامت RLM برای ترمینال‌های آگاه به bidi |

### نحوه‌ی کار

<div dir="ltr">

```mermaid
flowchart LR
    START([START]) --> router
    router -->|"no executable plan"| fallback
    router -->|"step 1"| skill1["skill<br/>summarizer · translator ·<br/>calculator · general_chat"]
    skill1 -->|"step 2 planned"| skill2["second skill<br/>(chained or independent)"]
    skill1 -->|"done"| finalize
    skill2 --> finalize
    finalize --> END([END])
    fallback --> END
```

</div>

1. **مسیریاب:** یک فراخوانی LLM ساخت‌یافته ← `RouterDecision` (`user_language`، `reasoning`، `steps` حداکثر ۲، `confidence`، `needs_clarification`). سپس یال‌های شرطی مهارت اول یا fallback را انتخاب می‌کنند.
2. **مهارت‌ها:** هر مهارت یک `SkillRequest` تایپ‌شده می‌گیرد. گام *زنجیره‌ای* فقط خروجی قبلی و دستور مسیریاب را می‌بیند (نه متن خام اولیه) تا مدل متن اشتباه را ترجمه نکند.
3. **نهایی‌سازی:** یک گام ← خروجی همان؛ زنجیره‌ای ← خروجی آخر؛ مستقل ← هر دو خروجی، شماره‌دار و برچسب‌دار به زبان کاربر (نمونه‌ی قالب خروجی در بخش انگلیسی بالا آمده است).
4. **Fallback:** ورودی خالی/بلند و شفاف‌سازی **صفر** فراخوانی LLM مصرف می‌کنند؛ اطمینان پایین یا خروجی خراب مسیریاب با `general_chat` پاسخ تلاش‌محور می‌گیرد.

### قرارداد مسیریاب و وضعیت گراف

مسیریاب یک `RouterDecision` می‌سازد که با Pydantic اعتبارسنجی می‌شود:

- `user_language`: زبان کاربر با کد ISO 639-1 (برای نمونه `fa`)
- `reasoning`: توضیح کوتاه درباره‌ی تصمیم مسیریابی
- `steps`: برنامه‌ی مرتب‌شده با حداکثر دو گام؛ هر گام شامل `skill`، `instruction`،
  `input_text`، `use_previous_output` و `target_language` است
- `confidence`: عددی بین `0` و `1`
- `needs_clarification` و `clarification_question`: وضعیت و متن سؤال شفاف‌سازی

اسکیما این محدودیت‌ها را اعمال می‌کند:

- برنامه حداکثر دو گام دارد و هر مهارت فقط یک‌بار می‌تواند ظاهر شود.
- گام اول نمی‌تواند از خروجی گام قبلی استفاده کند.
- در حالت مستقل، هر دو گام باید `input_text` جداگانه داشته باشند.
- درخواست شفاف‌سازی باید سؤال داشته باشد و هم‌زمان نمی‌تواند گام اجرایی داشته باشد.

وضعیت گراف (`AgentState`) پیام اصلی و پیشرفت اجرا را جداگانه نگه می‌دارد:

| فیلد | کاربرد |
|---|---|
| `user_prompt` | پیام اصلی کاربر، بدون تغییر |
| `decision` | خروجی اعتبارسنجی‌شده‌ی `RouterDecision` |
| `fallback_reason` | دلیل رفتن به fallback، در صورت وجود |
| `step_index` | اندیس گامی که باید اجرا شود |
| `outputs` | خروجی‌های انباشته‌شده‌ی `StepResult` با reducer از نوع افزودن |
| `final_answer` | پاسخ نهایی کاربر |

هر مهارت یک `SkillRequest` تایپ‌شده می‌گیرد که پیام مرتبط، دستور مسیریاب، متن هدف،
پرچم زنجیره‌ای بودن، زبان کاربر و زبان مقصد ترجمه را در بر می‌گیرد.

### جزئیات اجرای چندمهارتی

**اجرای زنجیره‌ای** زمانی استفاده می‌شود که خروجی یک مهارت ورودی مهارت بعدی باشد.
برای مثال، «این متن را خلاصه کن و به انگلیسی ترجمه کن» مسیر
`summarizer → translator` را اجرا می‌کند. مسیریاب برای گام دوم
`use_previous_output=true` قرار می‌دهد. این گام فقط خروجی قبلی و دستور مسیریاب را دریافت
می‌کند، نه متن خام درخواست اصلی؛ بنابراین مترجم خلاصه را ترجمه می‌کند، نه متن منبع را.
پاسخ نهایی در این حالت فقط خروجی آخرین گام است.

نمونه‌های زنجیره‌ی پشتیبانی‌شده: خلاصه‌سازی → ترجمه، ترجمه → خلاصه‌سازی و محاسبه → ترجمه.

**اجرای مستقل** برای درخواست‌هایی است که چند کار جدا دارند؛ مثلاً ترجمه‌ی عبارت
«Good morning» و محاسبه‌ی `15*7`. مسیریاب برای هر گام `input_text` جداگانه می‌سازد.
هر دو گام اجرا می‌شوند و خروجی‌ها به زبان کاربر، شماره‌دار و برچسب‌دار ترکیب می‌شوند.

در نسخه‌ی فعلی همه‌ی گام‌ها، حتی گام‌های مستقل، ترتیبی اجرا می‌شوند. اجرای موازی برای
زنجیره‌ها نادرست است و سود زمانی موازی‌سازی گام‌های مستقل در این نمونه‌ی اولیه محدود است.
در نسخه‌ی production می‌توان برای گام‌های مستقل از fan-out در LangGraph استفاده کرد.

### جزئیات ماشین‌حساب ایمن

مدل زبانی محاسبه نمی‌کند؛ در صورت نیاز فقط عبارت را از مسئله‌ی کلامی استخراج می‌کند و
ارزیاب قطعی AST محاسبه را انجام می‌دهد. عبارت‌های ریاضی مستقیم، در صورت امکان، از مسیر سریع
و بدون فراخوانی استخراجگر عبور می‌کنند.

نرمال‌سازی ورودی از ارقام فارسی و عربی-هندی، جداکننده‌های اعشار و هزارگان، نمادهای رایج
ریاضی، واژه‌های عملگر فارسی و انگلیسی، درصد و شکل‌های دارای نیم‌فاصله پشتیبانی می‌کند.

ارزیاب AST از فهرست سفید استفاده می‌کند. عملگرهای مجاز `+`، `-`، `*`، `/` و `**` و
علامت‌های یکانی هستند. توابع مجاز `sqrt`، `cbrt`، `pow`، `abs`، `round`، `floor`،
`ceil`، `log`، `ln` و `log10` و ثابت‌های مجاز `pi` و `e` هستند.
سایر ساختارها، از جمله رشته، lambda، مقایسه، تقسیم صحیح (`//`) و باقی‌مانده (`%`)، رد
می‌شوند. از `eval` خام پایتون استفاده نمی‌شود.

| محافظ DoS | محدودیت |
|---|---:|
| حداکثر طول عبارت | ۲۰۰ نویسه |
| حداکثر تعداد گره‌های AST | ۱۰۰ |
| حداکثر توان صحیح | ۱۰٬۰۰۰، همراه با تخمین تعداد ارقام پیش از محاسبه |
| حداکثر اندازه‌ی قدرمطلق نتیجه | `1e300`، با بررسی پس از هر عملیات |

خطاهایی مانند تقسیم بر صفر، عبارت ناقص، دامنه‌ی نامعتبر تابع و نتیجه‌ی بیش‌ازحد بزرگ،
به‌صورت کد خطا و پیام مناسب برگردانده می‌شوند، نه استثنای کنترل‌نشده.
اعداد صحیح دقیق باقی می‌مانند و اعشار با ۱۲ رقم معنادار قالب‌بندی می‌شوند.
برای کاربر فارسی، ارقام و جداکننده‌ی اعشار فارسی نمایش داده می‌شود.

موارد پشتیبانی‌نشده شامل باقی‌مانده، تقسیم صحیح، توابع مثلثاتی و متغیرها هستند.
خود ابزار جداکننده‌ی هزارگان ASCII مانند `1,000` را حذف نمی‌کند؛ استخراجگر ممکن است
در درخواست‌های مسئله‌ی کلامی آن را نرمال‌سازی کند.

### مدیریت خطا و فرضیات طراحی

- ورودی خالی و ورودی بزرگ‌تر از `MAX_INPUT_CHARS` پیش از فراخوانی LLM رد می‌شوند.
- در درخواست شفاف‌سازی، سؤال مسیریاب بدون فراخوانی دیگر LLM برگردانده می‌شود.
- موارد `no_skill`، اطمینان پایین و خروجی نامعتبر مسیریاب به پاسخ تلاش‌محور
  `general_chat` می‌روند. مقدار اطمینان سیگنالی کالیبره‌نشده است؛ شفاف‌سازی و برنامه‌ی خالی
  معیارهای اصلی تصمیم‌اند.
- خروجی مسیریاب با Pydantic اعتبارسنجی می‌شود. در صورت نامعتبر بودن، مدل یک فرصت اصلاح دارد؛
  اگر پاسخ دوم هم نامعتبر باشد، fallback اجرا می‌شود.
- خطاهای شبکه و محدودیت نرخ با backoff نمایی دوباره امتحان می‌شوند. اگر سرویس همچنان
  در دسترس نباشد، پیام دوزبانه‌ی عدم دسترسی نمایش داده می‌شود.
- پاسخ خالی مدل یک‌بار دیگر امتحان می‌شود. خطاهای غیرمنتظره ثبت می‌شوند و پیام کوتاهی به
  کاربر نمایش داده می‌شود؛ حلقه‌ی CLI/UI فعال می‌ماند.

فرضیات رفتاری نسخه‌ی فعلی:

۱. اگر زبان مقصد ترجمه مشخص نشود، فارسی به انگلیسی و زبان‌های دیگر به فارسی ترجمه می‌شوند.
۲. خلاصه‌ی پیش‌فرض ۲ تا ۴ جمله یا برای متن چندموضوعی ۳ تا ۵ مورد است و از متن اصلی کوتاه‌تر می‌ماند.
۳. محاسبه → ترجمه زنجیره‌ی معتبری است. زنجیره‌های نامعنا مانند خلاصه‌سازی → ماشین‌حساب
   ساخته نمی‌شوند؛ اگر عبارتی استخراج نشود، ماشین‌حساب پیام روشنی می‌دهد.
۴. زبان پاسخ با زبان کاربر هماهنگ است، جز خروجی مهارت مترجم که به زبان مقصد است.
۵. خروجی ماشین‌حساب برای کاربر فارسی با ارقام فارسی نمایش داده می‌شود.
۶. هر درخواست مستقل است و حافظه‌ی مکالمه وجود ندارد. ورودی از CLI، فایل UTF-8، stdin یا
   حلقه‌ی تعاملی دریافت می‌شود.
۷. سقف پیش‌فرض ورودی ۸۰۰۰ نویسه و قابل تنظیم است.
۸. محاسبات نیازمند داده‌ی زنده یا بیرونی (مانند نرخ ارز یا قیمت روز) به `general_chat`
   مربوط‌اند، نه ماشین‌حساب.

#### نمونه درخواست‌ها

| پیام | مسیر مورد انتظار |
|---|---|
| `۱۲ ضربدر ۳ به علاوه ۵` | `calculator` (مسیر سریع، بدون فراخوانی استخراج) |
| `Translate to French: I would like a table for two, please.` | `translator` |
| `Summarize this text then translate it to Persian: …` | `summarizer ← translator` (زنجیره‌ای) |
| `Translate 'Good morning' to Persian, and also what is 15*7?` | `translator` + `calculator` (مستقل) |
| `اینو خلاصه کن` | سؤال شفاف‌سازی (متنی برای کار وجود ندارد) |
| `thanks, that helped a lot!` | `general_chat` |

### پیکربندی

همه‌ی تنظیمات از متغیرهای محیطی (یا `.env`) می‌آیند؛ نمونه در [`.env.example`](.env.example) است.

| متغیر | پیش‌فرض | توضیح |
|---|---|---|
| `OPENROUTER_API_KEY` | – | **الزامی** |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | مدل رایگان با حداکثر ۳۵ میلیارد پارامتر؛ اگر نامش با `:free` تمام نشود هشدار لاگ می‌شود |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | نشانی API |
| `LLM_TEMPERATURE` | `0` | دمای نمونه‌برداری |
| `LLM_TIMEOUT_S` | `60` | مهلت هر درخواست (ثانیه) |
| `LLM_MAX_RETRIES` | `4` | تعداد تکرار با backoff نمایی |
| `ROUTER_CONFIDENCE_THRESHOLD` | `0.5` | زیر این مقدار، درخواست به fallback می‌رود |
| `MAX_INPUT_CHARS` | `8000` | ورودی بلندتر بدون فراخوانی LLM رد می‌شود |
| `LOG_LEVEL` | `WARNING` | سطح لاگ |

مدل‌های `:free` ممکن است هر زمان حذف یا محدود شوند؛ پیش از دمو صفحه‌ی مدل را بررسی کنید. هر درخواست ۱ تا ۳ فراخوانی LLM مصرف می‌کند.

### تست

<div dir="ltr">

```bash
pytest -q                          # offline: scripted fake LLM, no API key, no quota
python scripts/smoke_live.py all   # optional live checks against the real model (uses free-tier requests)
```

</div>

`smoke_live.py` یکی از مقادیر `router`، `skills`، `graph` یا `all` را می‌پذیرد و خروجی UTF-8 را در `smoke_output.txt` می‌نویسد.

### ارزیابی

ارزیابی زنده با مدل `openai/gpt-oss-120b` انجام شده است.

| اجرا | تعداد نمونه | موفقیت کلی | دقت مسیریابی | میانگین زمان | میانگین فراخوانی LLM |
|---|---:|---:|---:|---:|
| `v1` | ۲۲ | ۱۰۰٪ (۲۲/۲۲) | ۱۰۰٪ (۲۲/۲۲) | ۱۴٫۷ ثانیه | ۱٫۸۲ |
| `smoke` | ۳ | ۱۰۰٪ (۳/۳) | ۱۰۰٪ (۳/۳) | ۲٫۹ ثانیه | ۰٫۶۷ |

اجرای `v1` شامل ماشین‌حساب (۶)، مترجم (۳)، خلاصه‌ساز (۲)، زنجیره‌ای (۱)،
مستقل (۲)، شفاف‌سازی (۲)، گفت‌وگوی عمومی (۲)، تزریق پرامپت (۲) و محافظ ورودی (۲) بود.
تمام دسته‌ها موفق شدند و هیچ شکست ثبت نشد. اجرای smoke شامل ماشین‌حساب،
شفاف‌سازی و محافظ ورودی بود و همه‌ی موارد آن نیز موفق شدند.

مجموعه‌ی کامل ۲۲ نمونه‌ای در [`eval/dataset.jsonl`](eval/dataset.jsonl) قرار دارد.
هر نمونه شامل پیام و مهارت‌های مورد انتظار است؛ فایل‌های نتایج نیز مهارت‌های تشخیص‌داده‌شده،
بررسی‌ها، پاسخ، زمان اجرا و تعداد فراخوانی LLM را ثبت می‌کنند. این نتایج از مجموعه‌های
کوچک و دستی به‌دست آمده‌اند؛ بنابراین نشانه‌ای در سطح smoke هستند و نباید به‌عنوان
بنچمارک جامع و نماینده‌ی عملکرد تلقی شوند. گزارش‌ها در
[`eval/REPORT_v1.md`](eval/REPORT_v1.md) و
[`eval/REPORT_smoke.md`](eval/REPORT_smoke.md) قرار دارند. برای تکرار یا گسترش ارزیابی،
از `python eval/run_eval.py` استفاده کنید (گزینه‌ها را در اسکریپت بررسی کنید).

### ساختار پروژه

<div dir="ltr">

```
├── main.py                  # CLI entry point
├── streamlit_app.py         # Streamlit demo UI
├── scripts/smoke_live.py    # live smoke checks
├── src/agent/
│   ├── graph.py             # LangGraph assembly + conditional edges
│   ├── router.py            # routing and fallback reasons
│   ├── schemas.py           # RouterDecision, Step, MathExtraction
│   ├── state.py             # AgentState, StepResult
│   ├── combine.py           # final-answer assembly
│   ├── llm.py               # OpenRouter client, retries
│   ├── trace.py             # run tracing, LLM-call counter, graph DOT
│   ├── prompts/             # versioned prompts
│   ├── skills/              # one module per skill + fallback
│   └── tools/               # safe_math.py, numerals.py
└── tests/                   # offline tests (fake LLM)
```

</div>

| مسیر | نقش |
|---|---|
| `graph.py` | ساخت گراف LangGraph و یال‌های شرطی |
| `router.py` | مسیریابی و دلایل fallback |
| `schemas.py` | مدل‌های Pydantic: `RouterDecision`، `Step`، `MathExtraction` |
| `state.py` | `AgentState` و `StepResult` |
| `combine.py` | ساخت پاسخ نهایی |
| `llm.py` | کلاینت OpenRouter، تکرار خودکار، فراخوانی JSON با اعتبارسنجی schema |
| `trace.py` | ردیابی اجرا مستقل از UI، شمارنده‌ی فراخوانی LLM، خروجی DOT گراف |
| `prompts/` | پرامپت‌های نسخه‌دار (مسیریاب، خلاصه‌ساز، مترجم، چت، ماشین‌حساب) |
| `skills/` | یک ماژول برای هر مهارت + fallback + `SkillRequest` |
| `tools/` | `safe_math.py` (ارزیاب AST) و `numerals.py` (ارقام فارسی) |

### تصمیم‌های طراحی

- **`steps` به‌جای فهرست ساده‌ی مهارت‌ها:** کارهای مستقل به ورودی جداگانه برای هر مهارت نیاز دارند.
- **ترتیبی، نه موازی:** مترجمِ موازی متن اصلی را ترجمه می‌کرد، نه خلاصه را. در production می‌شود از fan-out استفاده کرد، ولی در اینجا سود زمانی کم است.
- **`confidence` سیگنال ضعیف است:** اطمینانِ خودگزارشیِ مدل کالیبره نیست؛ fallback عمدتاً بر پایه‌ی `needs_clarification` و برنامه‌ی خالی است و آستانه فقط پشتیبان است.
- **ترمیم خروجی به‌جای اعمال schema:** نقطه‌ی پایانیِ رایگان JSON mode دارد ولی schema را اعمال نمی‌کند؛ پس schema در پرامپت می‌آید، Pydantic اعتبارسنجی می‌کند و مدل یک فرصت برای اصلاح دارد.
- **قطعی‌بودن تا جای ممکن:** تبدیل ارقام، قالب‌بندی اعداد فارسی و ارزیابی ریاضی در کد انجام می‌شود، نه در LLM.



### نمونه مهندسی پرامپت: حفظ اطلاعات در خلاصه‌ساز

این نمونه منطق طراحی یک پرامپت برای خلاصه‌ساز را مستند می‌کند و **به‌عنوان شکست واقعی ثبت‌شده
در اجرای زنده معرفی نمی‌شود**؛ نمونه‌های خلاصه‌سازی در ارزیابی ثبت‌شده‌ی `v1` موفق بوده‌اند.
برای ادعای بهبود اندازه‌گیری‌شده، هنوز باید مقایسه‌ی زنده‌ی دو نسخه انجام شود.

**پرامپت اولیه‌ی مبنا:**

```text
Summarize the following text concisely.

Text:
{input}
```

**خطای هدف برای پیشگیری:** دستور عمومی خلاصه‌سازی ممکن است متنی روان تولید کند، اما نام‌ها،
تاریخ‌ها، مبالغ یا جزئیات دقیق مهم را حذف کند.

**پرامپت اصلاح‌شده:**

```text
You are a precise summarization assistant.

Summarize the input concisely while preserving the important factual
information.

Rules:
- Preserve names, dates, numbers, amounts, and locations accurately.
- Do not invent or infer facts that are not in the input.
- Do not omit key information that changes the meaning.
- Use the same language as the input unless the user requests otherwise.

Text:
{input}
```

**نمونه‌ی ارزیابی:** مورد `sum-1` در [`eval/dataset.jsonl`](eval/dataset.jsonl) بررسی می‌کند که
خلاصه، عبارت‌های `Tabriz`، `45` و `320` را از متن اصلی حفظ کند. خروجی ثبت‌شده‌ی `v1` این
بررسی‌ها را با موفقیت گذرانده است. برای اندازه‌گیری اثر اصلاح پرامپت، هر دو نسخه را با همان مدل
و ورودی اجرا کنید، خروجی‌ها را ثبت کنید و حفظ اطلاعات را با معیارهای یکسان مقایسه کنید.

این مثال دلیل طراحی تغییر پرامپت را توضیح می‌دهد؛ ادعا نمی‌کند که پرامپت اولیه اجرا شده یا
پرامپت اصلاح‌شده باعث نتیجه‌ی ثبت‌شده‌ی `v1` شده است.

### محدودیت‌ها

- کیفیت فارسی روی مجموعه‌ی زنده‌ی کوچک و دستی (۲۲ نمونه‌ی `v1`) ارزیابی شده است؛ نرخ موفقیت ۱۰۰٪ بنچمارک نماینده نیست و به مجموعه‌ی ارزیابی بزرگ‌تری نیاز دارد.
- متن `instruction` مسیریاب بدون escape وارد پرامپت مهارت‌ها می‌شود؛ مقاومت در برابر تزریق پرامپت کاهش یافته، نه حل‌شده.
- اگر گام دوم شکست بخورد، خروجی گام اول از دست می‌رود.
- حافظه، احراز هویت، پایگاه داده و سرور API وجود ندارد (عمداً خارج از محدوده)؛ هر درخواست مستقل است.
- chunking نداریم: ورودی بیش از `MAX_INPUT_CHARS` رد می‌شود.
- نسخه‌ی production به مشاهده‌پذیری، کش، صف، guardrail قوی‌تر، streaming، ارزیابی بزرگ‌تر، CI و یک ارائه‌دهنده‌ی دوم برای failover نیاز دارد.

### وضعیت و نقشه‌ی راه

- [x] مسیریاب، چهار مهارت، گراف، CLI، تست‌های آفلاین، دموی Streamlit
- [x] مجموعه‌داده و گزارش اولیه‌ی ارزیابی (`eval/`): اجرای زنده‌ی `v1` و smoke انجام شده است (مجموعه‌های کوچک و دستی؛ بخش ارزیابی را ببینید)
- [ ] ثبت یک شکست واقعی پرامپت v1 و مقایسه با نسخه اصلاح‌شده (نیازمند اجرای مقایسه‌ای مدل)

###  استفاده از هوش مصنوعی

در فرایند توسعه، از دستیار کدنویسی کلاد برای کمک در پیاده‌سازی، رفع خطا و
مستندسازی استفاده شده است. طراحی نهایی، یکپارچه‌سازی کد، آزمون‌ها و تصمیم‌های پروژه
توسط توسعه دهنده بررسی و انجام شده‌اند.

</div>

[↑ Back to top / بازگشت به بالا](#i4twins-multi-skill-agent--عامل-چندمهارتی-i4twins) · [English ↑](#english)
