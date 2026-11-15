"""README відтворюється з артефактів; візуальні оцінки зберігаються окремо."""

from pathlib import Path

from data import CLASSES, PARTS
from utils import read_json


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
                     + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def yes(value):
    return "немає BN" if value is None else "так" if value else "ні"


def interpretation(delta, noise):
    return ("різниця не відрізняється від розкиду" if abs(delta) <= noise
            else "ефект перевищує поріг розкиду й вартий додаткової перевірки, але не доведений")


def write_report(output: Path, runs: list[dict], checks: dict, result: dict):
    e = result["effects"]
    test = result["test"]
    selected = result["selected"]
    review_path = output / "error_reviews.json"
    reviews = read_json(review_path) if review_path.exists() else {}
    if reviews.get("model_sha256") != result["model_sha256"]:
        reviews = {}
    text = [
        "# ЛР3. Обчислювальний експеримент і трансферне навчання",
        "Порівняно scratch, frozen та unfreeze для ResNet-18 за бюджету 304 кроки на запуск і 200 навчальних зображень на клас.",
        "## Відтворення",
        "Дані: [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). "
        "Розпакуйте `seg_train/seg_train/<class>/*.jpg` і `seg_test/seg_test/<class>/*.jpg` у локальну теку `data/`; `seg_pred` не використовується.",
        "Команди з теки `lab3/` (замініть шлях на свою теку датасету):",
        "```bash\nuv run --frozen python train.py --data-root /path/to/intel_dataset\n"
        "uv run --frozen python analyze.py --data-root /path/to/intel_dataset\n```",
        "Для наявної локальної копії шлях — `./data`. Повторне навчання потребує `--overwrite` або нової теки "
        "`--output-dir`; аналіз приймає ту саму `--output-dir`. `train.py --checks-only` виконує лише діагностику, "
        "`analyze.py --audit-only` перевіряє артефакти без test. Незалежні тести: `uv run --frozen python -m unittest -v`.",
        "## Дані та контроль поділу",
        "Інвентаризація підтвердила 14 034 файли seg_train і 3 000 seg_test. "
        "Фільтрації за висотою немає; RGB-зображення вирівнюються трансформаціями. "
        "Для train і для validation/test створено окремі `np.random.default_rng(0)`; кожен послідовно "
        "обслуговує шість класів після лексикографічного сортування імен. У train взято перші 200 індексів, "
        "seg_test розділено за `n_k // 2`. Далі порядок і склад задає лише `split.csv`.",
        table(["Клас", "train: кількість / сума", "validation: кількість / сума", "test: кількість / сума"],
              [[label] + [f"{checks['split']['cells'][label][p]['count']} / {checks['split']['cells'][label][p]['sum']}" for p in PARTS]
               for label in CLASSES] + [["Разом"] + [f"{checks['split']['totals'][p]['count']} / {checks['split']['totals'][p]['sum']}" for p in PARTS]]),
        "Усі 18 клітинок збіглися з контролем. Імена унікальні, перетинів немає; шляхи всіх 4 200 відібраних файлів перевірено.",
        f"SHA-256 `split.csv`: `{result['split_sha256']}`; однаковий у всіх семи журналах.",
        "Train: `RandomResizedCrop(160, scale=(0.7, 1.0)) → RandomHorizontalFlip() → ToTensor() → Normalize`. "
        "Validation/test: `Resize((160,160)) → ToTensor() → Normalize`. Нормування: mean=(0.485,0.456,0.406), "
        "std=(0.229,0.224,0.225). Фактичні типові значення: ratio=(0.75,1.3333333333333333), "
        "bilinear, antialias=True, p=0.5, inplace=False; додаткових аугментацій немає.",
        "Перші 16 зображень навчального пакета після аугментацій та оберненого нормування:",
        "![Навчальний пакет](figures/train_batch.png)",
        "## Попередні перевірки",
        table(["Режим, seed=1", "L0", "ln(6)", "L0 − ln(6)"],
              [[r, f"{checks['L0'][r]['value']:.6f}", f"{checks['L0'][r]['ln6']:.6f}",
                f"{checks['L0'][r]['difference']:+.6f}"] for r in ("scratch", "frozen")]),
        "L0 обчислено до оптимізації на першому train-пакеті свіжої моделі після `set_train_mode`, під `no_grad`. "
        "ln(6) відповідає рівномірному прогнозу; випадкова голова дає нерівні логіти, а скінченний пакет має власний "
        "розподіл міток, тому рівність не очікується. Ці моделі відкинуто: навіть `no_grad` не зупиняє оновлення BN у train-mode.",
        table(["Режим", "Усі параметри", "Навчаються", "Групи AdamW: параметри; lr"],
              [[r, checks['parameters'][r]['total_parameters'], checks['parameters'][r]['trainable_parameters'],
                "; ".join(f"{'усі' if r == 'scratch' else 'fc' if i == 0 else 'layer4'}: {g['numel']}; {g['options']['lr']:g}"
                          for i, g in enumerate(checks['parameters'][r]['optimizer_groups']))]
               for r in ("scratch", "frozen", "unfreeze")]),
        "Групи не перетинаються й містять лише requires_grad=True; кількості та train/eval кожного модуля перевірено. "
        "Ваги — None для scratch, IMAGENET1K_V1 для інших; голова — Linear(512,6). "
        "AdamW: weight_decay=0.0001, betas=(0.9,0.999), eps=1e-8, amsgrad=False, maximize=False, "
        "foreach=None, capturable=False, differentiable=False, fused=None. BN: momentum=0.1, eps=1e-5, "
        "affine=True, track_running_stats=True. Повна фактична конфігурація збережена в run.json.",
        "Під час навчання frozen переводить conv1, bn1 і layer1–layer4 в eval; unfreeze — conv1, bn1 і layer1–layer3. "
        "Layer4 у unfreeze та fc залишаються в train; scratch навчає всі модулі. "
        "Менша вдесятеро швидкість layer4 обмежує зміни pretrained-ознак порівняно з новою головою.",
        "П'ять кроків на новій моделі seed=1; параметри, running_mean/running_var та num_batches_tracked "
        "порівняно точно через `torch.equal`:",
        table(["Режим", "Модуль", "Параметри змінилися", "BN-статистики змінилися", "Відповідає очікуванню"],
              [[r, module, yes(change['parameters_changed']), yes(change['bn_statistics_changed']), yes(change['passed'])]
               for r in ("frozen", "unfreeze") for module, change in checks['diagnostics'][r]['changes'].items()]),
        "Прогноз навмисної помилки, записаний до її запуску: " + checks["bn_error_prediction"]["text"],
    ]
    wrong = checks["diagnostics"]["frozen_wrong_bn"]
    text += [
        "Результат п'яти кроків із `model.train()` у frozen: параметри кістяка не змінилися, "
        "BN-статистики й лічильники всіх BN змінилися, fc оновився; прогноз підтверджено.",
        table(["Буфер layer1.0.bn1", "Максимальна абсолютна зміна"],
              [[key.rsplit('.', 1)[-1], f"{value:.9f}"] for key, value in wrong['max_abs_changes'].items()]),
        "`requires_grad=False` вимикає градієнти параметрів, але BN-буфери оновлюються під час forward. "
        "Це змінює pretrained-ознаки замороженого кістяка. У unfreeze layer4 навчається, тому адаптація його BN "
        "правильна. Train loss може спадати й за неправильного режиму; точна перевірка стану виявляє те, чого не гарантує крива втрати.",
        "## Сім запусків",
        "Кожен запуск заново встановлює torch.manual_seed та np.random.seed, створює ResNet-18, замінює голову, "
        "задає requires_grad, переносить модель і створює AdamW саме в цьому порядку. Train loader: batch_size=32, "
        "shuffle=True, drop_last=False, num_workers=0, без власного generator/sampler; validation/test: "
        "batch_size=64, shuffle=False, num_workers=0. Кожна епоха починається з `set_train_mode`.",
        "Виконано 8 епох × 38 кроків = 304 на запуск, разом 2 128. Останній пакет — 16 зображень. "
        "Втрата епохи — Σ(batch_loss × batch_size)/1200; CrossEntropyLoss має reduction=mean. "
        "Validation macro-F1 обчислено для всього набору, labels=0…5, zero_division=0. "
        "Підсумок — лише епоха 8; scheduler, clipping, AMP, smoothing, class weights, early stopping та вибір найкращої епохи відсутні.",
        table(["№", "Режим", "Seed", "Train loss, епоха 8", "Validation macro-F1, епоха 8", "Час, с"],
              [[i, r['regime'], r['seed'], f"{r['history']['train_loss'][-1]:.6f}",
                f"{r['history']['validation_macro_f1'][-1]:.6f}", f"{r['training_seconds']:.2f}"] for i, r in enumerate(runs, 1)]),
        "Час охоплює всі вісім епох із validation, без ініціалізації, діагностики й запису файлів; GPU синхронізовано на межах вимірювання.",
        "![Криві семи запусків](figures/training_curves.png)",
        "## Розклад ефектів",
        r"$\bar F_r=\frac13\sum_{s=1}^3 F_{r,s}$, $R_r=\max_s F_{r,s}-\min_s F_{r,s}$, $R=\max(R_{frozen},R_{unfreeze})$.",
        r"$\Delta_{pre}=\bar F_{frozen}-F_{scratch,1}$; $\Delta_{unf}=\bar F_{unfreeze}-\bar F_{frozen}$; "
        r"$\Delta_{total}=\Delta_{pre}+\Delta_{unf}=\bar F_{unfreeze}-F_{scratch,1}$.",
        table(["Величина", "Значення (F1 або різниця F1)"], [[name, f"{value:.9f}"] for name, value in e.items()]),
        "Тотожність повного виграшу перевірено чисельно. R — грубий поріг шуму за трьома зернами, а не довірчий інтервал.",
    ]
    text.append(f"Повний виграш: Δ={e['delta_total']:+.6f} ({100 * e['delta_total']:+.3f} пункта macro-F1), "
                f"R={e['R']:.6f}; {interpretation(e['delta_total'], e['R'])}.")
    scratch = runs[0]["history"]
    times = {r: sum(x['training_seconds'] for x in runs if x['regime'] == r) / sum(x['regime'] == r for x in runs)
             for r in ("scratch", "frozen", "unfreeze")}
    text += [
        "Seed у scratch змінює всю випадкову ініціалізацію, перемішування й аугментації; "
        "у frozen/unfreeze pretrained-ваги фіксовані, змінюються голова та послідовність даних/аугментацій. "
        f"Розмах frozen={e['range_frozen']:.6f}, unfreeze={e['range_unfreeze']:.6f}; "
        "у unfreeze адаптуються також параметри та BN layer4, тому чутливість до зерна може бути іншою.",
        f"R не оцінює розкид scratch: для нього є лише seed=1. Тому висновок щодо Δ_pre умовний для цього запуску. "
        f"Його train loss змінилася з {scratch['train_loss'][0]:.6f} до {scratch['train_loss'][-1]:.6f}, "
        f"validation F1 — з {scratch['validation_macro_f1'][0]:.6f} до {scratch['validation_macro_f1'][-1]:.6f} "
        f"(діапазон за епохами {min(scratch['validation_macro_f1']):.6f}–{max(scratch['validation_macro_f1']):.6f}); "
        "крива показує навчання в межах бюджету, але не визначає результат після збіжності.",
        "Бюджет однаковий за кроками, але не за часом: середні значення "
        + ", ".join(f"{r} — {value:.2f} с" for r, value in times.items())
        + ". Заморожування зменшує обсяг backward та стан оптимізатора.",
        "## Вибрана модель і test",
        f"Режим обрано за найбільшим середнім validation F1: scratch={e['F_scratch_1']:.6f}, "
        f"frozen={e['mean_frozen']:.6f}, unfreeze={e['mean_unfreeze']:.6f}. Усередині режиму взято найкращий seed "
        f"після епохи 8: **{selected['regime']}, seed={selected['seed']}**, validation F1={selected['validation_macro_f1']:.6f}. "
        "За точної рівності пріоритет scratch → frozen → unfreeze, потім менший seed; test у виборі не бере участі.",
    ]
    if abs(e["delta_unf"]) <= e["R"]:
        text.append("Вибір між frozen та unfreeze визначений на тлі порівнянного з ефектом розкиду; за правилом методички його визначив шум.")
    text += [
        "Аналіз перевірив сім SHA-256, усі 56 значень кожної історії, конфігурації, форми (1498,6), "
        "float32 та скінченність логітів, порядок міток і перерахунок семи F1. Хеш фінального checkpoint збігся "
        "з журналом обраного запуску; `load_state_dict(strict=True)` і вихід (1,6) перевірено. "
        "Лише після цього виконано один прохід test на CPU в eval/no_grad; ImageNet-ваги для аналізу не завантажуються.",
        table(["Метрика", "Значення"], [["Validation macro-F1 вибраного запуску", f"{selected['validation_macro_f1']:.9f}"],
              ["Test macro-F1", f"{test['macro_f1']:.9f}"], ["Test accuracy", f"{test['accuracy']:.9f}"],
              ["Test − validation macro-F1", f"{test['test_minus_validation']:+.9f}"],
              ["SE test accuracy", f"{test['accuracy_se']:.9f}"]]),
        r"$SE=\sqrt{p(1-p)/1502}$, де $p$ — test accuracy; це оцінка похибки accuracy, не точна похибка macro-F1.",
        "Вибір максимуму validation серед кількох запусків може завищувати оцінку обраної моделі. "
        + (f"Test F1 нижча на {-100 * test['test_minus_validation']:.3f} пункта: напрям узгоджується з оптимістичним зміщенням, "
           if test['test_minus_validation'] < 0 else
           f"Test F1 вища або дорівнює validation (різниця {100 * test['test_minus_validation']:+.3f} пункта), тому очікуваного зміщення тут не видно, ")
        + "але одна пара вибірок не відокремлює його від вибіркового шуму та різної складності зображень; знак різниці може змінюватися.",
        "Матриця плутанини: рядки — справжні класи, стовпці — передбачені; абсолютні кількості, сума 1502.",
        table(["Справжній / передбачений"] + list(CLASSES), [[c] + row for c, row in zip(CLASSES, test['confusion_matrix'])]),
        "![Матриця плутанини](figures/confusion_matrix.png)",
        "Пари помилок відсортовано за спаданням частоти, потім за індексами true/predicted; "
        "файл у кожній парі — перший лексикографічно. Якщо пар недостатньо, беруться наступні файли кожної пари по черзі.",
        table(["Файл", "Справжній клас", "Передбачений клас", "Softmax імовірність", "Кількість помилок пари у test"],
              [[x['file'], CLASSES[x['true']], CLASSES[x['predicted']], f"{x['probability']:.6f}", x['pair_count']]
               for x in result['errors']]),
        "![П'ять характерних помилок](figures/typical_errors.png)",
    ]
    for error in result["errors"]:
        review = reviews.get("files", {}).get(error["file"], {})
        valid = review.get("true") == error["true"] and review.get("predicted") == error["predicted"]
        text.append(f"- `{error['file']}`: " + (review["assessment"] if valid else "потрібен візуальний огляд; категоризацію ще не виконано."))
    text += [
        "Плутанина glacier ↔ mountain відображає також властивість набору — поєднання льоду, снігу та гір у сценах; мітки не змінювалися.",
        "## Висновки",
    ]
    for key, name in (("delta_pre", "Попереднє навчання"), ("delta_unf", "Розморожування")):
        direction = "додатний" if e[key] > 0 else "від'ємний" if e[key] < 0 else "нульовий"
        text.append(f"{name}: {direction} ефект {100 * e[key]:+.3f} пункта macro-F1 за 304 кроки, "
                    f"поріг R={100 * e['R']:.3f} пункта; {interpretation(e[key], e['R'])}.")
    text.append("Довше навчання scratch могло б скоротити його відставання, але це не перевірялося; висновок стосується саме 304 кроків.")
    recommended = "frozen" if abs(e["delta_unf"]) <= e["R"] and times["frozen"] < times["unfreeze"] else selected["regime"]
    mean = e["F_scratch_1"] if recommended == "scratch" else e[f"mean_{recommended}"]
    spread = "невідомим розкидом" if recommended == "scratch" else f"розмахом {e[f'range_{recommended}']:.6f}"
    text.append(f"Для нової задачі з 200 зображеннями на клас почав би з {recommended}: "
                f"validation F1={mean:.6f} із {spread} та середнім часом {times[recommended]:.2f} с за цим бюджетом.")
    p = runs[0]["provenance"]
    git_records = [r["provenance"]["git"] for r in runs]
    text += [
        "## Відтворюваність та джерела",
        table(["Компонент", "Версія"], list(p["versions"].items())),
        f"Навчання: {p['device']['name']}; CUDA {p['cuda']}, cuDNN {p['cudnn']}; система {p['platform']}. "
        f"Обчислення float32, TF32 вимкнено; CPU threads={p['threads']}. "
        "Числа повторного навчання на іншому пристрої можуть відрізнятися; аналіз відтворює збережені результати. "
        "uv.lock фіксує також транзитивні залежності; на Windows/Linux використовується cu128, на macOS — стандартні пакети PyTorch.",
    ]
    if all(not g["available"] for g in git_records):
        text.append("Вимушене обмеження походження: робоча тека не входила до Git-репозиторію, тому commit=null і dirty=null "
                    "в усіх журналах; хеші не вигадувалися. Для перевірки версії коду додано SHA-256 кожного .py-файлу на момент запуску. "
                    "Публікацію в GitHub не виконано. Відхилень від експериментальних налаштувань немає.")
    else:
        text.append("Git кожного запуску: " + "; ".join(f"{r['regime']}/{r['seed']}: {g['commit']}, dirty={g['dirty']}" for r, g in zip(runs, git_records)) + ".")
    text += [
        "`checks.json` зберігає попередні перевірки; `runs/*/run.json` і `val_logits.npy` — сім запусків; "
        "`analysis.json` — тестові числа й ефекти; `error_reviews.json` — оцінки після огляду зображень; "
        "`lab3_model.pt` — сумісний із ЛР4 словник state_dict/regime/seed/classes/img_size. "
        "Датасет, кеші та сім локальних checkpoint виключено через .gitignore; фінальний checkpoint не виключено.",
        "Використано [офіційну реалізацію torchvision ResNet-18](https://docs.pytorch.org/vision/0.22/models/generated/torchvision.models.resnet18.html) "
        "і [сумісну пару PyTorch/torchvision](https://pytorch.org/get-started/previous-versions/#v2-7-1). "
        "OpenAI Codex використано для допомоги з реалізацією, перевірками та оформленням звіту; числові результати отримано виконанням коду.",
    ]
    (output / "README.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
