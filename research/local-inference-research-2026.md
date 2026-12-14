# Исследовательская база: ускорение локального инференса ИИ (декабрь 2026)

Материалы собраны из журнала [Локальный максимум](https://alesha.pro/) (Алексей Фатеев), репозитория [inference-optimization-playbook](https://github.com/alesha-pro/inference-optimization-playbook), канала [@fuckup_files](https://t.me/s/fuckup_files) и внешних технических источников конца 2026 года. Всё адаптировано под стенд **RTX 4060 / 4060 Ti (16 ГБ VRAM, ~288 ГБ/с) + 64 ГБ DDR5**.

---

## Блок 1. Физика железа, метрики и профилирование

- **Главная формула железа** ([Локальный максимум](https://alesha.pro/articles/propusknaya-sposobnost-pamyati-dlya-lokalnogo-ai-zheleza-2026)):  
  `Локальное AI-железо = объём × пропускная способность × программный стек`.
  - Объём (16 ГБ VRAM + 64 ГБ DDR5) определяет, **что влезет**.
  - Пропускная способность (288 ГБ/с на 4060 vs 936 ГБ/с на 3090 vs ~80–100 ГБ/с у двухканальной DDR5) определяет **потолок `decode`**.
  - На одиночном запросе `decode` почти всегда **memory-bandwidth bound**, а `prefill` — **compute bound**.
- **Расчёт VRAM** ([Сколько VRAM нужно для LLM](https://alesha.pro/articles/skolko-vram-nuzhno-dlya-llm-kak-poschitat-vesa-kv-cache-i-overhead)):
  - `VRAM_total ≈ Веса + KV_cache + Overhead` (overhead: активации, CUDA-контекст, фрагментация, графы — закладывать **1–3+ ГБ**).
  - `KV_bytes_per_token = 2 × num_layers × num_kv_heads × head_dim × bytes_per_element` (важно брать именно `num_kv_heads` из-за GQA).
- **Метрики бенчмарков** ([Как бенчмаркать локальную LLM в 2026](https://alesha.pro/articles/kak-benchmarkat-lokalnuyu-llm-v-2026-ttft-tpot-kv-cache-context-length-i-vram)): одного `tok/s` недостаточно — обязательно фиксировать **TTFT**, **TPOT / ITL**, **E2E**, длину контекста и batch size (профили: короткий чат, длинный prompt, agent loop, warm cache).
- **Профилирование `llama.cpp`** ([Три инструмента для поиска боттлнека](https://alesha.pro/articles/kak-profilirovat-llama-cpp-tri-instrumenta-kotorye-nakhodyat-realnyy-bottlnek)):
  1. `GGML_SCHED_DEBUG=2` — ловит тихие фолбэки тяжёлых операций (например, FlashAttention) на CPU.
  2. `nsys` (`NVIDIA Nsight Systems`) — показывает столлы CUDA API и реальное время ядер.
  3. Отладка `CUDA Graphs` — проверка, что граф переигрывается, а не перестраивается на каждом токене.
- **`gpu-unlock-ada`** ([GitHub](https://github.com/JustAResearcher/gpu-unlock-ada), [пост 1131](https://t.me/fuckup_files/1131)): снимает софтовый лимит NVIDIA (`FMLA32 = 1/2`) на BF16/FP16 с FP32-аккумулятором. На RTX 4090 поднимает BF16 с 165 до 331 TFLOPS; для RTX 4060 / 4060 Ti статус **экспериментальный**. Ускоряет `prefill` (+10–12%), LoRA и диффузию, но **не ускоряет** memory-bound `decode`. Риски: нестабильность, ошибки `Xid`, рост энергопотребления.

---

## Блок 2. Квантизация и выбор движка (декабрь 2026)

- **Квантизация** ([Квантизация LLM в 2026](https://alesha.pro/articles/kvantizatsiya-llm-v-2026-fp16-fp8-int8-int4-awq-gptq-i-gguf-chto-vybrat-pod-svoyo-zhelezo)):
  - **16 ГБ VRAM** для плотных моделей 14B–32B — территория `4-bit` (`GGUF Q4_K_M`, `UD-Q4_K_XL`, `AWQ W4A16`, `EXL3`) и современных **2–3-битных неравномерных квантов**:
    - **ISTA-DASLab GSQ-RCO** (Gumbel-Softmax Quantization + Riemannian Constrained Optimization): `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` (14.03 ГБ) обошёл по PPL 23-гиговый `UD-Q4_K_XL` ([пост 1305](https://t.me/fuckup_files/1305)).
    - **Unsloth Dynamic v3.1** (`UD-IQ4_XS` / `UD-Q4_K_XL`): сильный прирост на агентских задачах и длинном контексте.
    - **Mirai S (2.4-bit)** vs **PrismML Bonsai 2**: на одноходовом чате близки, но в агентском `AppWorld` Mirai S держит 89.9% против 64.3% у Bonsai 2 ([пост 1059](https://t.me/fuckup_files/1059)).
    - **EXL3** (ExLlamaV3, на базе QTIP + Viterbi): лучший вариант по скорости, когда модель целиком влезает в 16 ГБ VRAM.
  - **Нельзя квантовать вслепую** ([Weight Atlas](https://atlas.alesha.pro), [пост 906](https://t.me/fuckup_files/906)): `in_proj_a`/`in_proj_b` и слои `GatedDeltaNet` (лучше держать в FP32/BF16), `shared_expert_gate`, `MTP`-голова и `visual.pos_embed`.
- **Движки** ([Движки инференса LLM (2026)](https://alesha.pro/articles/dvizhki-inferensa-llm-i-lokalnoe-ai-zhelezo-2026)):
  - `llama.cpp` / `ik_llama.cpp` (KT/KS/KSS-кванты, AVX-512) — универсальность и CPU+GPU оффлоад.
  - `ExLlamaV3` — максимум `tok/s` при полном размещении в 16 ГБ VRAM.
  - `Strata` / `Project Maya` — специализированные движки под крупные MoE, N-gram/Engram в RAM, `DFlash2` и `GSQ-RCO`.
  - `vLLM` / `SGLang` / `vllm.cpp` — батчинг, агентские циклы, `Prefix Caching` / `RadixAttention`.
  - `ktransformers` — гетерогенный CPU/GPU инференс MoE.
  - `llm.asm` — крайний случай (bare-metal x86-64 + SASS), показывающий, сколько съедает оверхед ОС и фреймворков (+44% к `llama.cpp` CUDA).

---

## Блок 3. Длинный контекст и KV-кэш

- **Квантизация KV-кэша — важный компромисс** ([пост 974](https://t.me/fuckup_files/974)):
  - `Q8_0` / `FP8` — золотая середина для 16 ГБ VRAM.
  - `Q4_0` KV экономит память вдвое (контекст 261K влезает в 1 карту вместо 2), но в `llama.cpp` может **ронять скорость генерации на 37%** (`14.0` vs `22.3 tok/s` на `F16`), а `Q5_0` — на **51%**.
- **TurboQuant (Google Research / ICLR)**: training-free сжатие KV-кэша до **~3 бит** (экономия **5–6×** памяти) за счёт случайного ортогонального вращения (`PolarQuant`) и 1-битной коррекции скалярного произведения (`QJL`). Сохраняет качество на длинном контексте и ускоряет внимание.
- **Prefix Caching** ([vLLM vs SGLang](https://alesha.pro/articles/vllm-vs-sglang-radix-tree-protiv-block-level-prefix-caching)):
  - `vLLM`: block-level хэширование (блоки по 16 токенов, `xxhash` быстрее `sha256`; хвост < 16 токенов пересчитывается).
  - `SGLang`: `RadixAttention` (сжатое префиксное дерево, находит частичные совпадения произвольной длины; до 6.4× ускорения на RAG/агентах).
- **Многоуровневый KV-оффлоад и экономия VRAM**:
  - **LMCache** — выносит и шарит KV-кэш между GPU, RAM, NVMe и сессиями.
  - **MFlashKV** (MiniMax) — асинхронное чтение KV-кэша с NVMe SSD (~14.2 мс/токен на 768 сессиях).
  - **Выгрузка Vision-энкодера (`mmproj`) на CPU**: освобождает **1.3+ ГБ VRAM** под контекст почти без потери удобства.

---

## Блок 4. Модели больше 16 ГБ: Offloading, MoE, Engram и Looped Transformers

- **Почему MoE спасает связку 16 ГБ VRAM + 64 ГБ DDR5** ([playbook/00-start-here.md](https://github.com/alesha-pro/inference-optimization-playbook/blob/main/playbook/00-start-here.md)):
  - Модель времени токена: `time = a + b × misses`. Если промахи экспертов доминируют, важно понять: дешёвый ли у вас CPU/RAM-канал (`#cpu-lane`) или копирование по PCIe (`#pcie`).
  - **Сильный перекос роутера (`#strong-skew`)** (DeepSeek, Qwen-Flash-Next) → работает статическое размещение горячих экспертов в VRAM + LRU-кэш.
  - **Слабый перекос (`#weak-skew`)** (MiniMax, GLM-5.3) → статический профиль почти не лучше случайного (64–69% vs 61%); решают живой кэш и более низкая битность, чтобы больше экспертов влезло в 16 ГБ.
- **DeepSeek Engram / N-gram таблицы в RAM**:
  - Огромные таблицы поиска (20B–64B параметров) читаются разреженно по ID токенов и **не требуют VRAM**: их можно держать в 64 ГБ DDR5 или на NVMe с потерей скорости **< 3%**.
  - Примеры для 16 ГБ VRAM + 64 ГБ DDR5: `Qwen4-35B-A3B` (влезает в 16 ГБ в `GSQ-RCO-IQ3_XXS` 14.03 ГБ + 11 ГБ N-gram в RAM), `Edge0-145B` (45 tok/s на зажатых 16 ГБ VRAM + 20 ГБ RAM), `Hy4-flash` (220B MoE + 63.5B Engram).
- **Looped Transformers**: `Inkling 2 Mini` (26.4B всего, 3.4B активных, 3 прохода средних 12 слоёв) и `Looped-Qwen4-35B-A3B` дают качество уровня более крупных плотных моделей при минимальном трафике памяти.

---

## Блок 5. Спекулятивное декодирование (конец 2026)

- **Актуальные методы** ([Спекулятивное декодирование в vLLM и SGLang](https://alesha.pro/articles/spekulyativnoe-dekodirovanie-v-vllm-i-sglang-mtp-eagle-3-i-n-gram-v-2026)):
  - **N-gram / Suffix decoding**: без обучения, идеально для правок кода и RAG.
  - **Native MTP (Multi-Token Prediction)**: встроенные головы в самой модели (`Qwen4`, `Hy4-flash`).
  - **EAGLE-3**: лёгкая голова с feature fusion поверх скрытых состояний target-модели (~2–3× ускорения).
  - **DFlash / DFlash2**: параллельный block-diffusion драфтер; отлично ускоряет код и JSON.
  - **DSpine (Tencent)**: передаёт промежуточные представления слева направо внутри блока, обходя `DFlash2` на длинном агентском контексте (100K+).
- **Практические нюансы**:
  - **Кириллица:** добавление кириллического словаря драфтеру на `Qwen3.8-Flash-Next` подняло acceptance rate с **32% до 54%**.
  - **Когда отключать:** высокий batch size (переход в compute-bound — в vLLM есть `--speculative-disable-by-batch-size`), высокая температура, короткие ответы.

---

## Блок 6. «Честные провалы» (Negative Results) для блока антипаттернов

Из [inference-optimization-playbook](https://github.com/alesha-pro/inference-optimization-playbook) и [@fuckup_files](https://t.me/s/fuckup_files):
1. **REAP-прунинг экспертов без доменной проверки:** выкидывание 50% экспертов убивает русский язык ([пост 1056](https://t.me/fuckup_files/1056)).
2. **Дообучение драфтера на своих данных:** на 3 моделях не дало прироста или дало нулевой эффект.
3. **Короткий бенчмарк квантов маскирует деградацию:** 27% выигрыша на коротком тесте превратились в 2% на реальной генерации, а `Q8 __dp4a` на 24 токенах выглядел чисто (KL 0.003), но разваливался к 2,048 токенам (KL 0.217).
4. **Лёгкий датасет:** 60% задач решались всеми квантами одинаково, скрывая реальный обрыв качества ([пост 864](https://t.me/fuckup_files/864)).
5. **`O_DIRECT` с холодного кэша NVMe:** буферизованное чтение дало на 45–92% выше пропускную способность при стриминге экспертов с NVMe.
