# Дайджест канала @fuckup_files: локальные модели и инференс (14.08.2026 — 13.12.2026)

Источник: [Фарш не провернуть 💝 (@fuckup_files)](https://t.me/s/fuckup_files) (автор — Алексей Фатеев, журнал [Локальный максимум](https://alesha.pro/)).  
Период: **14 августа — 13 декабря 2026 года** (проанализировано 402 поста, из них 369 с текстом или превью; ниже собраны все материалы по локальным LLM, движкам, квантизации и ускорению инференса).

---

## 1. Сводка периода и главные тренды

За 4 месяца фокус канала сместился с простых замеров `llama.cpp` к глубокой низкоуровневой оптимизации под потребительские GPU (в основном риг `1–4x RTX 3090 24 ГБ` + `EPYC` с многоканальной RAM):

1. **Эпоха Engram / N-gram таблиц в RAM:** крупные MoE (`Qwen3.8-Flash-Next`, `Edge0-145B`, `Hy4-flash`, `Qwen4-35B-A3B`) выносят десятки миллиардов параметров lookup-таблиц в обычную RAM или на NVMe с потерей скорости < 3%.
2. **Битва за 2–3 бита без потери агентного качества:** переход от наивных `Q2_K` к неравномерным квантизациям (`ISTA-DASLab GSQ-RCO`, `Unsloth Dynamic v3.1`, `Mirai S 2.4-bit`, `EXL3` / `QTIP`) и выявление критичных тензоров (`GDN`, `shared_expert_gate`, `MTP head`), которые нельзя квантовать вслепую.
3. **Специализированные движки вместо универсальных:** массовый переход на `Strata` и `Project Maya` (+ кастомные CUDA-ядра, `CUDA Graphs`, `DFlash2` / `DSpine` / `MTP`) и даже эксперименты с bare-metal инференсом на чистом ассемблере (`llm.asm`).
4. **Looped Transformers:** `Inkling 2 Mini` и `Looped-Qwen4` показали, что повторный прогон средних слоёв даёт качество более крупной модели при 3–5B активных параметров.
5. **Анлок софтовых ограничений GPU:** `gpu-unlock` / `gpu-unlock-ada` снимают искусственное урезание BF16/FP16 тензорных ядер вдвое на потребительских картах NVIDIA.

---

## 2. Локальные модели (релизы, тесты, вердикты)

### Компактные, средние плотные и Looped-модели (влезают в 12–24 ГБ VRAM)

- **Qwen3.8-27B** ([14.08](https://t.me/fuckup_files/835), [20.08](https://t.me/fuckup_files/851), [29.08](https://t.me/fuckup_files/902), [26.09](https://t.me/fuckup_files/1049), [28.09](https://t.me/fuckup_files/1059), [07.10](https://t.me/fuckup_files/1083)):
  - Названа автором «самыми меняющими цивилизацию 20 ГБ весов» на момент августа ([пост 851](https://t.me/fuckup_files/851)). Сырые трейсы 40 веток бенчмарков (`llama.cpp` + 288 точек `vLLM` vs `SGLang`, `NVFP4` vs `FP8`): [GitHub](https://github.com/alesha-pro/qwen38-27b-bench-4x3090/tree/main/quality) ([пост 854](https://t.me/fuckup_files/854)).
  - **2.4-bit Mirai S** ([пост 1049](https://t.me/fuckup_files/1049), [пост 1083](https://t.me/fuckup_files/1083)): порт в `llama.cpp` и форк `mirai-s-ada` уместили 27B модель с **262K контекста (`Q8` KV)** в **11.7 ГБ VRAM** на скорости **70 tok/s** (с `MTP` на 16 ГБ — до **85 tok/s** на коде), с выгрузкой `mmproj` на CPU. В агентском `AppWorld` Mirai S (8.45 ГБ) набрала **89.9%** против **95.8%** у `BF16`, обойдя `PrismML Bonsai 2` (64.3%, зацикливается на `tool_call`) ([пост 1059](https://t.me/fuckup_files/1059)).
  - **PrismML Bonsai 2 (Ternary / Q1–Q2)** ([пост 987](https://t.me/fuckup_files/987), [пост 993](https://t.me/fuckup_files/993)): для чата сносная, влезает даже в 8 ГБ (64K, `PTQ1_0`, `Q4` KV, vision на CPU) и 12 ГБ (128K, `Q4` KV), но в агентских задачах теряет ~20 п.п.
  - Рекомендуемый компактный квант: [ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) (`IQ2_XS` влезает в 12 ГБ со 128K контекста + vision с `Q4` KV) ([пост 902](https://t.me/fuckup_files/902), [пост 987](https://t.me/fuckup_files/987)).
- **Inkling 2 Mini (Thinking Machines, Apache 2.0)** ([20.11](https://t.me/fuckup_files/1242), [21.11](https://t.me/fuckup_files/1250), [29.11](https://t.me/fuckup_files/1273)):
  - Looped MoE: **26.4B всего, 3.4B активных** (5.4B эффективных за счёт 3 проходов средних 12 слоёв), нативный vision, 1M контекста. В коде и агентах обходит `Qwen3.8-27B` (`DeepSWE v1.1`: 48.2% vs 42.2%; `Vibe Code Bench`: 77.9% vs 64.9%).
  - На форке `maya-inkling-mini` на **1x RTX 3090** (`UD-Q4_K_XL`, `FP8` KV, CUDA Graph, BF16 vision-энкодер на CPU): **128.7 tok/s** decode на коротком контексте, **105.6 tok/s** на 64K, **90.6 tok/s** на 128K и **62.3 tok/s** на **340K** (в 2.3× быстрее стоковой `llama.cpp`) ([пост 1250](https://t.me/fuckup_files/1250)).
  - Также выпущен драфтер `DSpark` (402 МБ) и нецензурированный [GSQ-RCO пак](https://huggingface.co/alesha-pro/Inkling-2-Mini-GSQ-RCO-Uncensored-GGUF) ([пост 1273](https://t.me/fuckup_files/1273)).
- **Qwen4-35B-A3B & Looped-Qwen4-35B-A3B** ([04.12](https://t.me/fuckup_files/1292), [04.12](https://t.me/fuckup_files/1293), [05.12](https://t.me/fuckup_files/1297), [05.12](https://t.me/fuckup_files/1298), [06.12](https://t.me/fuckup_files/1305)):
  - **35B MoE, 3B активных + 20B N-gram в RAM** (компактная таблица 11 ГБ влезает в 32 ГБ RAM).
  - На **1x RTX 3090** в `Strata`: с `UD-IQ4_XS` + `MTP` — **288.8 tok/s** проза, **319.6 tok/s** код, `pp8192` **3,006 tok/s** ([пост 1293](https://t.me/fuckup_files/1293)).
  - С **GSQ-RCO-IQ3_XXS** (14.03 ГБ, PPL 8.369 — лучше 23-гигового `UD-Q4_K_XL` с PPL 8.538!) + `DFlash 2` (213 МБ) + `256K int8 KV` + CPU Vision: **265 tok/s** проза, **298 tok/s** код, до **1,004 tok/s** на правках кода, **550 tok/s** continuous batching (24 слота) на одной карте ([пост 1305](https://t.me/fuckup_files/1305)).
  - `Looped-Qwen4-35B-A3B` ([пост 1297](https://t.me/fuckup_files/1297)): +18.3 п.п. на `LiveCodeBench v6` (48.3% → 66.7%).
- **GigaChat4-37B-A4B-abliterated** ([03.12](https://t.me/fuckup_files/1288)): ссылки на базовые веса, MLX и GGUF от `orcarouter`.

### Крупные MoE с гибридным оффлоадом (GPU + RAM / NVMe)

- **Qwen3.8-Flash-Next (125B всего, 6B активных + 51B N-gram + 4B MTP)** ([25.08](https://t.me/fuckup_files/876), [26.08](https://t.me/fuckup_files/885), [30.08](https://t.me/fuckup_files/906), [20.10](https://t.me/fuckup_files/1117), [04.11](https://t.me/fuckup_files/1164), [05.11](https://t.me/fuckup_files/1166), [01.12](https://t.me/fuckup_files/1282)):
  - 48 слоёв (3× GatedDeltaNet + 1× QSA), 512 экспертов (10 routed + 1 shared). 51B N-gram таблица живёт в RAM с асинхронным префетчем (<3% потерь).
  - На `Strata 0.2.10` + `Unsloth Dynamic v3.1 UD-IQ4_XS` + `DFlash2` + `262K` контекста: **1x RTX 3090** даёт **110 tok/s** (код) / **91 tok/s** (текст) / **1.8K tok/s** prefill; **2x 3090** — **151 tok/s** (плоская полка скорости до 256K) ([пост 1166](https://t.me/fuckup_files/1166)).
  - **Looped Qwen3.8-Flash-Next** (адаптер 70.2M параметров поверх слоёв 16..31): +8.0 п.п. на `LiveCodeBench v6`, −34.2% токенов размышления, **92.1 tok/s** на 1x 3090 + RAM с `DFlash2` ([пост 1282](https://t.me/fuckup_files/1282)).
- **Edge0-145B / Edge0-120B** ([12.11](https://t.me/fuckup_files/1194)):
  - На базе `Qwen3.8-Flash-Next` под `Strata`, обучены сразу в 4 битах, 51.2B N-gram в FP8 с диска, 256K `int8` KV, своя MTP-голова 1.26B.
  - `Edge0-145B Q3_K` (40.8 ГБ): **45 tok/s** на RTX 5090, **зажатой до 16 ГБ VRAM и 20 ГБ RAM** (ориентир для стенда 16 ГБ!).
- **Tencent Hy4-flash (220B всего, 12B активных + 63.5B Engram)** ([16.11](https://t.me/fuckup_files/1207), [18.11](https://t.me/fuckup_files/1226), [18.11](https://t.me/fuckup_files/1230), [19.11](https://t.me/fuckup_files/1239)):
  - 63.5B Engram в RAM/NVMe + гибридное внимание (KV в 6× меньше Hy4).
  - На форке `Project Maya` с **1x RTX 3090 + 64 ГБ RAM** (`IQ2` + NVMe, 45 GiB RAM, `Q8` KV, `MTP`): **54–68 tok/s** decode, **1,184–1,199 tok/s** prefill; на `Q3_K` в RAM — **37–54 tok/s** ([пост 1239](https://t.me/fuckup_files/1239)).
- **GLM-5.3-Flash (320B всего, 18B активных)** ([21.08](https://t.me/fuckup_files/858), [02.09](https://t.me/fuckup_files/920), [10.10](https://t.me/fuckup_files/1091), [26.11](https://t.me/fuckup_files/1264)):
  - Сборка микс `2.51 bpw` в `EXL3` (перестановка тензоров из 2 и 3 bpw квантов turboderp) + рантайм-вектор аблитерации 2.2 МБ: **66 tok/s** на 4x 3090 при 256K контекста ([пост 1091](https://t.me/fuckup_files/1091)), **102.3 tok/s** на 1x RTX PRO 6000 96 ГБ с `DFlash2` ([пост 1264](https://t.me/fuckup_files/1264)).
- **DeepSeek V4.1-Flash-1017** ([17.10](https://t.me/fuckup_files/1109), [21.10](https://t.me/fuckup_files/1118), [01.11](https://t.me/fuckup_files/1159)):
  - Эксперты в FP4 весят ~290 ГБ; на 4x 3090 + 8-канальном EPYC: `Maya-S` **81.5 tok/s**, `UD-IQ3_S` **52.6 tok/s** ([пост 1159](https://t.me/fuckup_files/1159)).

### Локальные мультимодальные и аудио-модели

- **Картинки и видео:** `Qwen Image 2.1`, `Flux 3 Klein`, `MOSS Image`, `Minimax H3` (+ Latent Upscaler) — всё крутилось локально на RTX 3090 ([пост 997](https://t.me/fuckup_files/997), [пост 1102](https://t.me/fuckup_files/1102), [пост 1111](https://t.me/fuckup_files/1111)).
- **Музыка:** `YuE2` (3B, пик 9 ГБ VRAM, [пост 962](https://t.me/fuckup_files/962)) и студия [Ruach_Studio](https://github.com/igrbible/Ruach_Studio) (на 3080 Ti 12 ГБ за 24 сек генерирует 40 сек трека, [пост 1094](https://t.me/fuckup_files/1094)), `Ace Music V1 Flash` ([пост 1321](https://t.me/fuckup_files/1321)).

---

## 3. Движки, инструменты и open-source проекты

- **Strata** (`Niko1221/Strata`) и форки автора ([github.com/alesha-pro/Strata](https://github.com/alesha-pro/Strata)): основной рабочий движок канала для гибридного MoE + N-gram RAM + `DFlash2` + `CUDA Graphs` + `GSQ-RCO` ядер.
- **Project Maya** и форки (`maya-inkling-mini`, `hy4-flash`): рекордные скорости за счёт агрессивного kernel fusion, `CUDA Graphs` и кастомных тензорных ядер под Ampere/Ada ([пост 1239](https://t.me/fuckup_files/1239), [пост 1250](https://t.me/fuckup_files/1250)).
- **vllm.cpp** ([mudler/vllm.cpp](https://github.com/mudler/vllm.cpp)): C++-движок в стиле vLLM (continuous batching, paged KV, GGUF, RadixAttention) ([пост 867](https://t.me/fuckup_files/867)).
- **DeepInfer** (DeepSeek, Apache 2.0): открытый продакшен-движок DeepSeek под Blackwell и Ascend 950 ([пост 1118](https://t.me/fuckup_files/1118)).
- **MFlashKV** ([MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)): NVMe I/O движок для KV-кэша на SSD (медиана 14.2 мс/токен на 768 сессиях) ([пост 1308](https://t.me/fuckup_files/1308)).
- **Weight Atlas** ([atlas.alesha.pro](https://atlas.alesha.pro), [GitHub](https://github.com/alesha-pro/atlas)): визуализатор чувствительности каждого тензора к квантизации (INT8/INT4/FP8 в дБ) и интерактивные схемы архитектур ([пост 908](https://t.me/fuckup_files/908), [пост 920](https://t.me/fuckup_files/920)).
- **Inference Optimization Playbook** ([alesha-pro/inference-optimization-playbook](https://github.com/alesha-pro/inference-optimization-playbook)): 16 глав и 102+ гипотезы (в README уже 148) по оптимизации MoE на потребительских GPU ([пост 1251](https://t.me/fuckup_files/1251)).
- **llm.asm** ([alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)): инференс-движок на чистом x86-64 NASM + ручном Ampere SM86 SASS без ОС, Linux и CUDA-драйвера — `Qwen3.6-35B-A3B` дала **222.14 tok/s** (+44% к `llama.cpp` CUDA) ([пост 1285](https://t.me/fuckup_files/1285), [пост 1296](https://t.me/fuckup_files/1296), [пост 1327](https://t.me/fuckup_files/1327)).

---

## 4. Методы ускорения, железо и главные «факапы»

- **Квантизация KV-кэша — неочевидный провал скорости** ([пост 974](https://t.me/fuckup_files/974)): на `Qwen3.8-27B` при заполнении контекста до **261K** на 2x 3090 генерация составила: `F16` **22.3 tok/s**, `Q8_0` **15.2 tok/s**, `Q4_0` **14.0 tok/s** (−37% к F16!), `Q5_0` **10.9 tok/s** (−51%). Вывод: `Q4_0` KV-кэш спасает VRAM (влезает в 1 карту вместо 2), но в `llama.cpp` ощутимо режет скорость на длинном контексте.
- **Сжатие KV-кэша видеокодеками** ([пост 1313](https://t.me/fuckup_files/1313)): при сохранении 4 sink-токенов в FP16 и сортировке каналов `AV1` сжал 8K KV-кэш `Qwen4-35B` в **12.78×** (1.25 бит/эл., 10/10 иголок), когда скалярный `INT2` ломал логику.
- **Какие слои нельзя квантовать вслепую** ([пост 906](https://t.me/fuckup_files/906), [пост 908](https://t.me/fuckup_files/908), [пост 1305](https://t.me/fuckup_files/1305)): `in_proj_a`/`in_proj_b` в GatedDeltaNet (влияют на рекуррентное состояние), `shared_expert_gate` (баг чтения FP8 без скейла как BF16: 0.077 превращалось в 448!), `MTP`-голова (страдает даже в INT8) и сам `GDN` (оставлять в `FP32`).
- **Баг аблитерации и рантайм-векторы** ([пост 1074](https://t.me/fuckup_files/1074), [пост 1083](https://t.me/fuckup_files/1083), [пост 1305](https://t.me/fuckup_files/1305)): в весах Huihui коэффициент аблитерации оказался 1.955 вместо 1.0, что перевернуло вектор и сломало саморефлексию агента. Альтернатива — вычитание компактного вектора отказа (0.5–2.2 МБ) на лету без переквантования.
- **Анлок тензорных ядер (`gpu-unlock` / `gpu-unlock-ada`)** ([пост 1128](https://t.me/fuckup_files/1128), [пост 1131](https://t.me/fuckup_files/1131)): снимает программный лимит `FMLA32 = 1/2` на потребительских Ampere и Ada (на 3090 BF16 вырос с 82 до 155 TFLOPS, на 4090 — с 165 до 331 TFLOPS). В реальном prefill даёт +10–12%, а основной буст — в LoRA/диффузии/больших батчах.
- **Каналы RAM и NUMA** ([пост 1159](https://t.me/fuckup_files/1159)): на EPYC переход с 4 на 8 каналов RAM поднял decode `DeepSeek V4.1 Flash` с 68 до 81.5 tok/s (`Maya-S`) и с 36.3 до 52.6 tok/s (`UD-IQ3_S`), а неверный режим `NPS1`/`NPS2` в BIOS резал пропускную способность вдвое.
- **Спекулятивное декодирование** ([пост 1166](https://t.me/fuckup_files/1166), [пост 1174](https://t.me/fuckup_files/1174), [пост 1230](https://t.me/fuckup_files/1230), [пост 1305](https://t.me/fuckup_files/1305)): `DFlash2` даёт кратный буст на коде и JSON, а `DSpine` от Tencent решает проблему согласованности токенов внутри блока на длинном контексте.

---

## 5. Хронологический индекс ключевых постов

| Дата | Пост | Тема / модели / технологии |
|---|---|---|
| 2026-08-14 | [835](https://t.me/fuckup_files/835) | Релиз `Qwen3.8-27B` (FP8 / GGUF) |
| 2026-08-20 | [854](https://t.me/fuckup_files/854) | Трейсы 40 веток бенчмарков `Qwen3.8-27B` (`vLLM` vs `SGLang`, `llama.cpp`) |
| 2026-08-23 | [864](https://t.me/fuckup_files/864) | Почему лёгкие датасеты маскируют деградацию квантов |
| 2026-08-23 | [867](https://t.me/fuckup_files/867) | `vllm.cpp` — C++ движок с GGUF и RadixAttention |
| 2026-08-25 | [879](https://t.me/fuckup_files/879), [885](https://t.me/fuckup_files/885) | `Qwen3.8-Flash-Next` (125B/6B + 51B N-gram в RAM) |
| 2026-08-30 | [906](https://t.me/fuckup_files/906), [908](https://t.me/fuckup_files/908) | Разбор `Qwen3.8-Flash-Next` на 4x3090 и запуск `Weight Atlas` |
| 2026-09-16 | [974](https://t.me/fuckup_files/974) | Замер `F16` vs `Q8_0` vs `Q4_0` vs `Q5_0` KV-кэша на 261K контекста |
| 2026-09-19 | [987](https://t.me/fuckup_files/987), [993](https://t.me/fuckup_files/993) | Тест `PrismML Bonsai 2` 27B (Q1/Q2) |
| 2026-09-26 | [1049](https://t.me/fuckup_files/1049), [1083](https://t.me/fuckup_files/1083) | `Mirai S` 2.4-bit `Qwen3.8-27B`: 262K в 11.7 ГБ VRAM на 70 tok/s |
| 2026-09-28 | [1059](https://t.me/fuckup_files/1059) | Сравнение `Mirai S` vs `Bonsai 2` в `AppWorld` |
| 2026-10-03 | [1074](https://t.me/fuckup_files/1074) | Баг аблитерации 1.955 и EXL3/Strata-сборки |
| 2026-10-10 | [1091](https://t.me/fuckup_files/1091) | `GLM-5.3-Flash` микс 2.51 bpw EXL3 + рантайм-вектор отказа |
| 2026-10-21 | [1118](https://t.me/fuckup_files/1118) | `DeepInfer` — открытый продакшен-движок DeepSeek |
| 2026-10-24 | [1128](https://t.me/fuckup_files/1128), [1131](https://t.me/fuckup_files/1131) | `gpu-unlock` и `gpu-unlock-ada`: 2× BF16 TFLOPS |
| 2026-11-01 | [1159](https://t.me/fuckup_files/1159) | Влияние 4 vs 8 каналов RAM и NUMA (NPS1/NPS2) на скорость MoE |
| 2026-11-05 | [1166](https://t.me/fuckup_files/1166) | `Qwen3.8-Flash-Next` (`UD v3.1` + `Strata` + `DFlash2`): 110 tok/s на 1x3090 |
| 2026-11-08 | [1174](https://t.me/fuckup_files/1174) | `DSpine` от Tencent — новый параллельный драфтер |
| 2026-11-12 | [1194](https://t.me/fuckup_files/1194) | `Edge0-145B / 120B` (45 tok/s на 16 ГБ VRAM + 20 ГБ RAM) |
| 2026-11-19 | [1239](https://t.me/fuckup_files/1239) | `Hy4-flash` 220B на 1x3090 + 64 ГБ RAM (54–68 tok/s) |
| 2026-11-21 | [1250](https://t.me/fuckup_files/1250), [1251](https://t.me/fuckup_files/1251) | `Inkling 2 Mini` (129.5 tok/s, 344K) и `inference-optimization-playbook` |
| 2026-12-02 | [1285](https://t.me/fuckup_files/1285) | `llm.asm` — bare-metal инференс на SASS (222 tok/s) |
| 2026-12-04 | [1293](https://t.me/fuckup_files/1293) | `Qwen4-35B-A3B` в `Strata` до 320 tok/s на 1x3090 |
| 2026-12-06 | [1305](https://t.me/fuckup_files/1305) | `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` + `DFlash2`: до 1,004 tok/s |
| 2026-12-06 | [1308](https://t.me/fuckup_files/1308) | `MFlashKV` — KV-кэш на NVMe SSD |
| 2026-12-09 | [1313](https://t.me/fuckup_files/1313) | Сжатие KV-кэша видеокодеками AV1/WebP/JPEG |
