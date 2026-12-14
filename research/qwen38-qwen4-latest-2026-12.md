# Что нового для Qwen3.8-Flash-Next, Qwen4-35B-A3B и их производных (на 14.12.2026)

Актуальный срез по живому HuggingFace API, GitHub API (`gh api`) и веб-источникам с фокусом на стенд **RTX 4060 / 4060 Ti (16 ГБ VRAM, Ada `sm_89`) + 64 ГБ DDR5**.

---

## 1. Ваш текущий бейзлайн vs что появилось нового

В `Realmagnum/benchmark-models` (ветка `main`, последний коммит `bf9308c` от 30.11.2026) уже отбенчены `Qwen3.8-Flash-Next` (`QNS S-small`, `UD-IQ3_XXS + DFlash2`, `GSQ-RCO IQ2_XS` — 51–61 tok/s на 250K), `Mirai S 27B` и `Inkling-2-Mini IQ3_S`.

> 🧠 **From Hindsight memory (`Looped-Qwen3.8-Flash-Next: сборка движка, адаптер и 2 профиля llama-swap` / `kp-b0ea524d9ddd43289fe0ef8ea22a4555`, `kp-ba6dd7ba89a44ac6a96030e7d96ab065`)** — По `Looped-Qwen3.8-Flash-Next` на `srv-test` уже собрана ветка `feat/looped-qwen4exp` (`alesha-pro/Strata`), адаптер развёрнут поверх `GSQ-RCO IQ2_XS` с двумя профилями в `llama-swap`: **64k** (41.3 tok/s live) и **256k** (`D-recipe`, 7.1 tok/s), а для `Qwen4-35B-A3B` на 16 ГБ стенде `srv-test` замеров ещё нет.

**Главное, что появилось нового (декабрь 2026):**
1. **`KurrynDev13/Basalt-Ada` (`v0.7.3-ada.2` от 14.12.2026)** — специализированный форк `Basalt` под **Ada `sm_89`** с `--kv k8v4 --kv-resident`, **STQ-паками под 16 ГБ** (`florian862-art/Qwen4-35B-A3B-STQ-Basalt`), **MTP LRU-кэшем для <= 16 GiB GPU** (+27% prefill) и хотфиксом декодирования 512-экспертной `Flash-Next`.
2. **`Niko1221/Strata` `v0.2.30` (12.12.2026)** — автомаршрутизация `Qwen4-35B-A3B v3` (`Compact` 15.3 GB), обновлённый **MTP-драфт от Qwen (07.12.2026, +6–13% tok/s)** и opt-in `DFlash2` (+5–27% tok/s, −800 MB VRAM).
3. **`Qwen4-35B-A3B` и производные:** `GSQ-RCO-IQ3_XXS` (14.03 GB VRAM — паритет с BF16), `REAP50 16GB` (`anik-jha`, 12.47 GiB), **`ukisai/Swift-Qwen4-35B-A3B`** (−54.2% think-токенов), **`Looped-Qwen4` v2.2 / `Adaptive-Looped`** (24 MB sidecar, −48.9% think-токенов), **`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`** (17.7 MiB фикс смешения языков).
4. **`Qwen3.8-Flash-Next` и производные:** объединённый **`sliderforthewin/Looped-Qwen3.8-Flash-Next`** (исправляет просадку direct-кодинга), **`Gyro-S v3` (`TQ1_0`)** и **`Signal-2-Flash-Next-Gyro`** (лучше IQ2_XS при −9.5 GB веса), **`Edge0-120B / 145B Q3_K`** (37–73 tok/s в 16 ГБ VRAM), **`anik-jha/Qwen3.8-Flash-Next-16GB-GGUF`** (14.6 GB VRAM без оффлоада экспертов).

---

## 2. Qwen4-35B-A3B и производные (на 14.12.2026)

* **База:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B / 3B активных, 40 слоёв, 256 экспертов `top_k=8` + 1 shared, `3× GDN → 1× QSA`, контекст **1M**, + **20.5B N-gram/PLE** таблица в RAM/SSD + **2B MTP** + Vision). **07.12.2026** Qwen обновили веса MTP-модуля.
* **Лучшие форматы под 16 ГБ VRAM + 64 ГБ DDR5:**
  * [`florian862-art/Qwen4-35B-A3B-STQ-Basalt`](https://huggingface.co/florian862-art/Qwen4-35B-A3B-STQ-Basalt) (`2026-12-13`, для `Basalt-Ada v0.7.3+`): `STQ-3.000bpw-16GB` (97.8% экспертов в 16 GB VRAM) и `STQ-2.750bpw-12GB` (100% в 16 GB VRAM даже на Windows WDDM). На RTX 5070 Ti 16 GB показала `327–333 / 740–773 tok/s` и 10.6K prefill.
  * [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) и [`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF): `IQ3_XXS` (**14.03 GB GPU** + `ngram-IQ4_NL` 10.73 GiB или `Q8_0` 20.27 GiB в 64 ГБ DDR5) — паритет с BF16 (`Avg 76.08` vs `75.91`). Для запаса под Windows WDDM: `Q2_K_XL` (12.96 GB GPU) или `IQ2_S` (11.88 GB GPU).
  * [`anik-jha/Qwen4-35B-A3B-16GB-DFlash-GGUF`](https://huggingface.co/anik-jha/Qwen4-35B-A3B-16GB-DFlash-GGUF) (`2026-12-13`): REAP50 (128/256 экспертов из `UD-Q4_K_XL`), **12.47 GiB** — влезает в 16 ГБ с DFlash2 и 128K контекста (`14.7 GB` VRAM).
* **Looped-адаптеры (24 MB sidecar, `L12..27` × 2–3):**
  * [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`v2.2`, −48.9% `<think>` на агентных задачах), [`rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B`](https://huggingface.co/rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B) (`2026-12-13`, адаптивный $T \in \{1,2,3\}$, экономия −66.7% среднего KV-кэша), [`jayyun98/Looped-Qwen4-35B-A3B-GGUF`](https://huggingface.co/jayyun98/Looped-Qwen4-35B-A3B-GGUF) (`16.23 GiB` AllInOne).
* **Файнтюны, спекуляция и фиксы:**
  * [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (`2026-12-11`): −54.2% think-токенов при росте точности (`TB 2.1`: 77.12% vs 70.11%).
  * [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`0.736 GiB` BF16 / `0.21 GiB` Q4_0, `AL` 4.35–4.66 ток/шаг). *DSpine для Qwen4 пока нет.*
  * [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) (`17.67 MiB`, убирает смешение языков в `ru`/`uk` и др. через `--lora` в `llama.cpp`) и [`yi-sudo/qwen4-langfix`](https://github.com/yi-sudo/qwen4-langfix) (`v4`, под SGLang/Basalt).
* **Предостережения:** нужен `llama.cpp >= 2026-12-04` (PR `#33626`), рекуррентное состояние `GDN` должно оставаться в `FP32`, а второй шард (`*-00002-of-00002.gguf` / `--ple`) обязателен.

---

## 3. Qwen3.8-Flash-Next и производные (на 14.12.2026)

* **Объединённый Looped-адаптер:** [`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) (обновлён `2026-12-07`) совместил GSPO RLVR от `alesha-pro` с исправлением direct-кодинга (`HumanEval+ Direct`: `93.90%` vs `91.46%` у v3, `AIME25`: `86.67%` vs `63.33%` у Stock, `−35.8%` think-токенов).
* **Новые ультракомпактные кванты:**
  * [`agentionai/Qwen3.8-Flash-Next-Gyro-GGUF`](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) (`Gyro-S v3 TQ1_0` от `03.12.2026`, `27.65 GiB` noPLE): в кодинге обошёл `ISTA-DASLab IQ2_XS` (`141/152` vs `133/152`) при размере на `9.5 GB` меньше. Также есть `Signal-2-Flash-Next-Gyro` (−41% токенов) и `Gyro-Coder TQ2_0-noPLE` (`19.93 GiB`).
  * [`anik-jha/Qwen3.8-Flash-Next-16GB-GGUF`](https://huggingface.co/anik-jha/Qwen3.8-Flash-Next-16GB-GGUF) (`2026-12-13`): 75% прунинг экспертов (`130/512`), `14.6 GB` VRAM с 32K Q8 KV (без оффлоада экспертов в RAM!).
* **Edge0-120B / 145B (Latent MoE на базе Flash-Next):** [`Edge0/Edge0-120B-q3k`](https://huggingface.co/Edge0/Edge0-120B-q3k) (`27.98 GiB`) и [`Edge0/Edge0-145B-q3k`](https://huggingface.co/Edge0/Edge0-145B-q3k) (`40.81 GiB`) — в лимите `16 GiB VRAM + 20 GiB RAM` выдают **`62–73 tok/s`** (`120B`) и **`37–45 tok/s`** (`145B`, Terminal-Bench 2.1 `86.5`).
* **Спекуляция:** `DFlash2` активно развивается (`san-digital/Qwen3.8-Flash-Next-DFlash2` от `12.12.2026`), тогда как `ProCreations/Qwen3.8-Flash-Next-DSpine-preview` **заморожен** (оказался медленнее штатного MTP).

---

## 4. Движки и форки под RTX 4060 16 ГБ (Ada `sm_89`) + 64 ГБ DDR5

| Движок / Форк | Актуальная версия / дата | Поддержка `Qwen4` / `Flash-Next` | Совместимость с Ada `sm_89` (16 ГБ) |
|---|---|---|---|
| **[KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada)** | `v0.7.3-ada.2` (`2026-12-14`) | Обе модели (`STQ-Basalt`, `GSQ-RCO`, `Looped`) | **Лучший выбор под Ada 16 ГБ:** `--kv k8v4 --kv-resident`, MTP LRU-кэш для `<=16 GiB`, хотфикс `NE==512` |
| **[Niko1221/Strata](https://github.com/Niko1221/Strata)** | `v0.2.30` (`2026-12-12`) | Обе модели (`Compact v3`, `GSQ-RCO`, `DFlash2`) | Полная (CUDA 12.9/13.0, автопереключение `strata` при нехватке VRAM) |
| **[alesha-pro/Strata](https://github.com/alesha-pro/Strata)** | `main` / `feat/looped-qwen4exp` (`2026-12-07`) | Обе модели (`--loop-adapter`, `GSQ-RCO` ядра) | Работает, но high-SM ядра заточены под `sm_86` (3090); нужна сборка из исходников |
| **[sergqwer/strata-nvfp4](https://github.com/sergqwer/strata-nvfp4)** | `v0.2.15-nvfp4.9` (`2026-12-06`) | Обе модели (`Geode q4i` для Qwen4) | Windows / CUDA 13; `MTP 2` на `sm_89` (`DFlash2` только на 5090) |
| **[mw00/project-maya](https://github.com/mw00/project-maya)** | `v1.2.16` (`2026-12-13`) | `Qwen4-35B-A3B` (`qwen4moe` в `main`), без `Flash-Next` | Полная (`sm_75+`, FITQ на `sm_80+`), авторазгрузка в RAM |
| **[surya-koritala/Glyd](https://github.com/surya-koritala/Glyd)** *(ex-condor)* | `2026-12-12` (`condor` архивирован) | Только `Qwen3.8-Flash-Next` | Заточен под 1× 12–16 ГБ Ada (`71–131 tok/s` на 4080S) |
| **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** | `b13171` (`2026-12-11`..`14`) | Обе модели (`qwen4exp`, `dflash`, `MTP d2t`) | Полная; в `b13146` добавлен in-graph `moe-cache` |

---

## 5. Топ-5 приоритетных новинок для прогона на вашем стенде

1. **`KurrynDev13/Basalt-Ada v0.7.3-ada.2` + `Qwen4-35B-A3B-STQ-Basalt` (`2.75bpw-12GB` / `3.0bpw-16GB`)** — главный кандидат на замену `llama.cpp`/старых сборок: ~100% экспертов в 16 ГБ VRAM на Windows/Linux, `DFlash2` и `k8v4` KV.
2. **`Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` (`14.03 GB`) + `ngram-Q8_0` (`20.27 GiB` в 64 ГБ DDR5) + `DFlash2`** в `Strata v0.2.30` / `Basalt-Ada` (при смешении языков — `Multilingual-Fix-LoRA`).
3. **`Swift-Qwen4-35B-A3B` + `Looped-Qwen4 v2.2` / `Adaptive-Looped`** — проверка экономии 49–54% `<think>`-токенов на агентских задачах.
4. **`Edge0-120B-q3k` (`27.98 GiB`)** в `edge0-infer` — проверка заявленных 62–73 tok/s на 16 ГБ VRAM + 64 ГБ DDR5.
5. **`sliderforthewin/Looped-Qwen3.8-Flash-Next`** поверх вашей текущей `GSQ-RCO IQ2_XS` (вместо `alesha-pro` оверлея) + сравнение с **`Gyro-S v3 TQ1_0`**.
