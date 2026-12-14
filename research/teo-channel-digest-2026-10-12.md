# Дайджест канала TEO | SMART GLASSES ENJOYER: локальные модели и инференс (13.10.2026 — 12.12.2026)

Источник: экспорт канала **TEO | SMART GLASSES ENJOYER** — 8 еженедельных дайджестов (`01_Локальные_модели_и_материалы (1)–(8).md`) и 8 GitHub-сводок (`02_GitHub_*`) за **13 октября — 12 декабря 2026 года**.  
*(Картинки, PDF, медиа и файлы с тарифами провайдеров `03_Фри_токены_*` пропущены.)*

---

## 1. Реальные запуски на железе класса 16 ГБ VRAM (и 8–12 ГБ + RAM)

Ключевые ориентиры для стенда доклада (**RTX 4060 / 4060 Ti 16 ГБ + 64 ГБ DDR5**):

- **ОС и память под 16 ГБ:** для карт 12–32 ГБ рекомендуют Linux (Windows отбирает заметную долю VRAM); для `Strata` с крупными MoE советуют **от 64 ГБ RAM** — на 32 ГБ RAM модели либо упираются в своп на SSD (~0.5–4 ГБ/с), либо работают слишком медленно.
- **RTX 4060 8 ГБ + R9 3900X + 32 ГБ RAM** (смешанная точность APEX GGUF + REAP + CPU/GPU split): `Qwen3.6 35B-A3B` (ctx 8K–32K, ~4.1 ГиБ VRAM) — **19–21 tok/s**; `Gemma 4 26B-A4B` / `Bonsai 2 27B` (6.24 ГиБ VRAM) — **25–27 tok/s**.
- **RTX 4060 Ti 16 ГБ vs RTX 5060 Ti 16 ГБ:** в `ComfyUI` при близких игровых результатах **RTX 5060 Ti 16 ГБ быстрее на 25–30%**.
- **RTX 5060 (VRAM не указан) + `Qwen3.8-27B`:** включение **F16 только для K-кеша** дало прирост скорости **~20%**.
- **RTX 3080m 16 ГБ + 48 ГБ DDR4:** `Qwen3.8-Flash-Next` (`iq3_xxs`) — **30–35 tok/s** ([homelabru/35690](https://t.me/homelabru/35690)).
- **RTX 4080 16 ГБ + 32 ГБ RAM:** `Edge0-120B` (Reasoning High) — **~35 tok/s** decode, **400 tok/s** prefill.
- **RTX 5070 12 ГБ + 64 ГБ DDR5:** `Qwen4-35B-A3B Heretic NVFP4` на **Basalt** — **195 tok/s** decode, **9,400 tok/s** prefill ([homelabru/40885](https://t.me/homelabru/40885)).
- **RX 6800 XT 16 ГБ + 64 ГБ RAM:** `Qwen3.8-Flash-Next Q3` (ctx 256K) — **40 tok/s** decode, **500 tok/s** prefill.
- **RX 9060 XT 16 ГБ + 32 ГБ DDR5 (`Strata 0.2.23 / HIP`):** `Qwen3.8-Flash-Next Gyro-S TQ1_0` (128K, INT8 KV, DFlash2 на 6 токенов) — **6.4 GiB** VRAM + **17.7 GiB** RAM.
- **RX 9070 / 9070 XT 16 ГБ + 16 ГБ RAM (`Strata 0.1.70 / HIP`):** `Inkling-2-Mini GSQ-RCO-IQ3_S` (64K, vision на CPU) — **8.78 GB** VRAM + **3.91 GB** RAM (+ zram 15.5 GB).
- **Intel Arc A770 16 ГБ (`inferzero`):** `Qwen3.6-35B-A3B` — **56.04 tok/s** без MTP ([neuraldeepchat/107323](https://t.me/neuraldeepchat/107323)).
- **16–32 ГБ VRAM + 128 ГБ RAM:** `GLM-5.3-Flash IQ3_XXS` (Windows 10 + Maya) — **20 tok/s**; 4-битный Unsloth через `Strata` на 32 ГБ GPU + 128 ГБ DDR4 — **~60 tok/s**.

---

## 2. Локальные модели (сравнения, кванты, баги)

- **Qwen4-35B-A3B** (35B / 3B active + N-gram в RAM): на 1× RTX 3090 в `Strata qwen4-opt` (`UD-IQ4_XS`, 256K INT8 KV, MTP, CPU Vision) — **288.8–319.6 tok/s**; на 1× RTX 5090 — **512.7 tok/s** на агентских задачах ([deploycomments/372937](https://t.me/deploycomments/372937)). *Нюанс:* в `llama.cpp` встречались иноязычные вставки в русском (решение: `temp=0` или `qwen4-langfix`).
- **Qwen3.8-Flash-Next** (125B / 6B active + 51B N-gram + 4B MTP): в кванте `GSQ-RCO IQ3_S` (~40 ГБ RAM) даёт 150–220 tok/s на мощных стендах, но отмечено, что `GSQ-RCO` от ISTA-DASLab хуже работает с русским языком; `IQ3_XXS` без thinking может зацикливаться (лечится минимальным thinking).
- **Qwen3.8-27B:** на длинном контексте `Q6_K` / `Q8` надёжнее `Q4` в агентских задачах; при зацикливании tool calls на `UD-Q6` помогает включение `reasoning low`. Для **RTX 5090** на `Basalt 0.4.0` показала **776 tok/s** (structured JSON со спекуляцией), **262 tok/s** (диалог).
- **Inkling 2 Mini** (26.4B MoE / 3.4B active, looped, 1M, Apache 2.0): с `Maya/DSpark` завершила агентский шаг (11 тестов) за **44.3 с** против **73.8 с** у `Qwen3.8-27B + MTP2`.
- **SenseNova-Loop-9B:** looped-модель (до 512K), в `AWQ` с 64K и 4-bit KV занимает **~9 GiB VRAM** ([OpenSenseNova/SenseNova-Loop](https://github.com/OpenSenseNova/SenseNova-Loop)).
- **Прочие открытые релизы периода:** `Hy4-flash` (220B/12B + Engram), `DeepSeek-V4.1-Flash-1017` (`GSQ-RCO IQ2_XXS` 248.84 ГБ, `UD v3.1`, `EXL3 3bpw`), `GLM-5.3-Flash` (`REAP144-Coder`, `IQ3_XXS`), `Edge0-145B / 120B`, `Ornith-1.5-122B`, `Flint-40B-A2.5B`, `Bonsai 2` (2B/4B/9B/27B), `Step 5 Preview` (600B/27B), `MiniMax-M3.1-Flash` (428B/23B), `Kimi-K3.1-Pro` (2.8T/104B).

---

## 3. Движки инференса, утилиты и особенности (дополнения к `@fuckup_files`)

- **Basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt)) и **Basalt-Ada** ([KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)):
  - Изначально под Blackwell `sm_120` (CUDA 13), но появился порт **Basalt-Ada** под RTX 40 (`sm_89`).
  - На RTX 5090 `Basalt` обгонял `Infernix` и `Strata` (188 vs 170 vs 146 tok/s). В v0.7.1 исправлена потеря контекста и работают 4 параллельных запроса на 262K.
  - *Предупреждение:* `basalt-bench --community` завышает цифры (4030/309 против реальных 600–700 / ~150 на реальных промптах).
- **Strata** ([Niko1221/Strata](https://github.com/Niko1221/Strata), [alesha-pro/Strata](https://github.com/alesha-pro/Strata)):
  - **Важный баг ФС:** на **ZFS** с `recordsize 1M` чтение PLE идёт блоками по 4 КБ и резко тормозит — лечится `--ple-io ram` и переносом на **ext4** (дало prefill ~9,600 tok/s и decode 210–270 tok/s).
  - На CPU без AVX используется **PolyStrata**.
- **Infernix** ([Wallawalla47/Infernix](https://github.com/Wallawalla47/Infernix)): C++/CUDA-движок под Qwen на RTX 50, поддерживает `--kv-dtype nvfp4`, `--spec dflash2`, сохранение prefix cache на диск (`--prefix-cache-file`).
- **TurboPrefill** ([sergey-automation/TurboPrefill](https://github.com/sergey-automation/TurboPrefill)): патчи планировщика для `llama.cpp` / `ik_llama.cpp` — ускорение `prefill` и параллельная загрузка весов (`--parallel-load`) на нескольких GPU.
- **Движки под 12–16 ГБ и нестандартное железо:** `condor` ([surya-koritala/condor](https://github.com/surya-koritala/condor) — Qwen3.8-Flash-Next на 12–16 ГБ VRAM + RAM), `capy-flash` (1–2× RTX 50 16 ГБ), `adamant` (Qwen MoE на RTX 30/40), `inferzero` (Intel Arc / Core Ultra), `intel-arc-inference-server` (Arc Pro B70), `Omlx` (Apple Silicon + автотест + SSD-кэш), `1Cat-vLLM` (Volta V100).
- **Расширение VRAM и мониторинг:** `nvidia_greenboost` ([ClarkQAQ/nvidia_greenboost_mirror](https://github.com/ClarkQAQ/nvidia_greenboost_mirror)) — CUDA shim + модуль ядра Linux для расширения VRAM за счёт DDR/NVMe без правки кода; `gguf-radar` — проверка GGUF на вредоносные шаблоны; `llm-bench` — честный замер prefill/decode без повторов фраз.

---

## 4. Методы ускорения, параметры и практические рецепты

- **Harness LoRA (Hugging Face)** ([блог](https://huggingface.co/blog/harness-adapters-at-scale), [super-adapter](https://huggingface.co/harness-hub/Qwen3.8-27B-super-adapter)):
  - Специализированные LoRA-адаптеры для `Qwen3.8-27B` под конкретные агентные харнессы (**Pi, Hermes Agent, OpenCode**). В тесте с **Pi** на `Terminal-Bench 2.1` точность выросла с **39% до 55% pass@1**, а средний расход токенов упал почти вдвое (**2.9K → 1.5K**).
- **Спекулятивное декодирование (честные границы):**
  - `MTP` не всегда ускоряет: на `Q5_K_M` **84.7 tok/s с MTP** против **86.9 без него** ([homelabru/40207](https://t.me/homelabru/40207)); в `SGLang 0.5.9` на H200 давал 58 → 110 tok/s, но отключали из-за риска поломки tool calls.
  - `DFlash2` (`spec=8` в Basalt, `--spec dflash2` в Infernix, `--spec 4 --spec-min-p 0.5` в Strata) и `DSpark` показывают лучший результат на коде и правках.
- **KV-кэш и Prefix Caching:**
  - В `SGLang 0.5.9` префикс-кэш на 18K токенах снизил TTFT с **2.1 с до 0.2–0.3 с**.
  - При агентских вызовах нужно проверять метрику `reused` (если `0` — кэш не попал, нужно стабилизировать префикс и сжимать вывод тулов); для VLM перерисовка контекста в картинку на каждом шаге ломает кэш пикселей.
- **Тонкости CPU/RAM для MoE-оффлоада:**
  - На 8-канальной памяти упор в ПСП наступает на **18–24 потоках**; советуют оставлять **20–30% ядер CPU** под процессы самого агента.

---

## 5. Каталог GitHub-репозиториев (избранное для локального инференса)

| Категория | Репозиторий | Назначение |
|---|---|---|
| Движки (MoE / 16 ГБ+) | [Niko1221/Strata](https://github.com/Niko1221/Strata), [alesha-pro/Strata](https://github.com/alesha-pro/Strata) | Гибридный MoE-инференс (VRAM + RAM + SSD) |
| Движки (Ada / Blackwell) | [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada), [jesdga95/basalt](https://github.com/jesdga95/basalt) | Basalt под RTX 40 (`sm_89`) и RTX 50 (`sm_120`) |
| Движки (12–16 ГБ VRAM) | [surya-koritala/condor](https://github.com/surya-koritala/condor), [ValerioDolci/capy-flash](https://github.com/ValerioDolci/capy-flash) | Запуск крупных Qwen MoE на 12–16 ГБ VRAM |
| Движки (универсальные) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), [mw00/project-maya](https://github.com/mw00/project-maya), [sgl-project/sglang](https://github.com/sgl-project/sglang) | Базовые движки и Project Maya |
| Prefill & KV-кэш | [sergey-automation/TurboPrefill](https://github.com/sergey-automation/TurboPrefill), [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV), [sernote/audit-prompt-caching](https://github.com/sernote/audit-prompt-caching) | Ускорение prefill, KV на NVMe, аудит prompt-cache |
| TurboQuant | [Keyvanhardani/turboquant-ggml](https://github.com/Keyvanhardani/turboquant-ggml), [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) | Порты TurboQuant для `llama.cpp` / Ollama |
| GPU & VRAM | [ClarkQAQ/nvidia_greenboost_mirror](https://github.com/ClarkQAQ/nvidia_greenboost_mirror), [JustAResearcher/gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada), [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) | Расширение VRAM в DDR/NVMe и анлок тензорных ядер |
| Бенчмарки и подбор | [Grigory-Rylov/llm-bench](https://github.com/Grigory-Rylov/llm-bench), [howdeploy/LocalForgeLLM](https://github.com/howdeploy/LocalForgeLLM), [Devilumen/local-ai-assistant-case-study](https://github.com/Devilumen/local-ai-assistant-case-study) | Честные бенчмарки и кейсы под 16 ГБ VRAM |
| Прочие утилиты | [mostlygeek/llama-swap](https://github.com/mostlygeek/llama-swap), [Root0ne/gguf-radar](https://github.com/Root0ne/gguf-radar), [yi-sudo/qwen4-langfix](https://github.com/yi-sudo/qwen4-langfix) | Свап моделей, проверка GGUF, фикс смешения языков |
