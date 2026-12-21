"""Проверка разбиения и пересчёт тестовых метрик без PyTorch и исходных фотографий."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

RUNS = ("pre_adam", "pre_rlion", "scratch_adam")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ratio(a, b):
    return a / b if b else 0.0


def verify(folder):
    data = json.loads((folder / "data.json").read_text(encoding="utf-8"))
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    rows = table(folder / "manifest.csv")
    excluded = table(folder / "exclusions.csv")
    n = data["classes"]
    require(n == 120, "Ожидается 120 пород")
    require(len(rows) == data["used"] and len(excluded) == data["excluded"]
            and len(rows) + len(excluded) == data["raw"], "Не сходится число файлов")
    for key in ("path", "sha256_rgb", "index"):
        require(len({r[key] for r in rows}) == len(rows), f"Повторы в поле {key}")
    require(not {r["path"] for r in rows} & {r["path"] for r in excluded}, "Исключённый файл в выборке")
    counts = Counter(r["split"] for r in rows)
    require(counts == data["split"], "Неверные размеры выборок")
    classes = sorted({r["breed"] for r in rows})
    require(len(classes) == n, "Неверное число классов")
    per_class = Counter((r["breed"], r["split"]) for r in rows)
    for split, fraction in (("train", .70), ("val", .15), ("test", .15)):
        require(abs(counts[split] - len(rows) * fraction) <= 1, f"Неверная доля {split}")
        require(all(per_class[c, split] > 0 for c in classes), f"Есть пропущенные породы в {split}")
    require(all(classes[int(r["target"])] == r["breed"] for r in rows), "Ошибка в метках пород")
    require(all(int(r[key]) == per_class[r["breed"], key] for r in table(folder/"split_counts.csv")
                for key in ("train", "val", "test")), "Ошибка в split_counts.csv")
    test = {r["path"]: int(r["target"]) for r in rows if r["split"] == "test"}
    print(f"Всего {len(rows)}, классов {n}. Обучение {counts['train']}, валидация {counts['val']}, тест {len(test)}.")
    print("Повторов путей и контрольных сумм нет.")
    summary = {r["run"]: r for r in table(folder / "summary.csv")}
    require(set(summary) == set(RUNS), "Нет полного набора результатов")
    scores = {}
    for run in RUNS:
        history = table(folder / f"{run}_history.csv")
        require([int(e["epoch"]) for e in history] == list(range(1, cfg["epochs"]+1)), f"{run}: эпохи")
        best = max(history, key=lambda e: float(e["val_recall"]))
        scores[run] = float(best["val_recall"])
        require(best["epoch"] == summary[run]["best_epoch"], f"{run}: неверно выбрана эпоха")
        preds = table(folder / f"{run}_predictions.csv")
        require(len(preds) == len(test) and {r["path"]: int(r["target"]) for r in preds} == test,
                f"{run}: тестовые данные не совпадают")
        matrix = [[0] * n for _ in range(n)]
        for row in preds:
            i, j = int(row["target"]), int(row["predicted"])
            require(0 <= j < n and 0 <= float(row["confidence"]) <= 1, f"{run}: ошибка в предсказании")
            matrix[i][j] += 1
        with (folder / f"{run}_confusion.csv").open(newline="", encoding="utf-8") as file:
            require(matrix == [list(map(int, row)) for row in csv.reader(file)], f"{run}: матрица ошибок")
        correct = [matrix[i][i] for i in range(n)]
        actual = list(map(sum, matrix))
        predicted = list(map(sum, zip(*matrix)))
        precision = [ratio(t, p) for t, p in zip(correct, predicted)]
        recall = [ratio(t, a) for t, a in zip(correct, actual)]
        by_breed = table(folder / f"{run}_classes.csv")
        require(len(by_breed) == n, f"{run}: число строк по породам")
        for i, row in enumerate(by_breed):
            require(row["breed"] == classes[i] and int(row["support"]) == actual[i]
                    and int(row["correct"]) == correct[i]
                    and math.isclose(precision[i], float(row["precision"]), abs_tol=1e-10)
                    and math.isclose(recall[i], float(row["recall"]), abs_tol=1e-10),
                    f"{run}: метрики породы {classes[i]}")
        values = dict(precision=sum(precision)/n, recall=sum(recall)/n, accuracy=sum(correct)/len(test))
        for key, value in values.items():
            require(math.isclose(float(summary[run][key]), value, abs_tol=1e-10), f"{run}: {key}")
        print(f"{run}: {sum(correct)} из {len(test)}, Macro Precision {values['precision']:.2%}, "
              f"Macro Recall {values['recall']:.2%}, Accuracy {values['accuracy']:.2%}")
    chosen = max(RUNS, key=scores.get)
    selection = json.loads((folder / "selected.json").read_text(encoding="utf-8"))
    require(selection["run"] == chosen, "Ошибка при выборе модели по валидации")
    print(f"Проверка пройдена. По валидации выбрана {chosen}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    verify(parser.parse_args().results)
