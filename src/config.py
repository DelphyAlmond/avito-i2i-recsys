# параметры и пути (всё, что можно покрутить, не трогая логику)
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent   # корень проекта (папка, где лежит src/)
DATA_DIR = PROJECT_ROOT.parent / "avi_i2i_rec"          # датасет лежит РЯДОМ с проектом (в git не идёт)

HOUR_US = 3600 * 10**6      # час в микросекундах (время в history - в us)
DAY_US = 24 * HOUR_US


@dataclass(frozen=True)
class Params:
    cutoff_us: int = 0                               # момент отсечения (0 = момент сбора датасета)
    request_window_us: int = 6 * HOUR_US             # окно, в котором лежат якорные просмотры запросов
    horizon_us: int = DAY_US                         # таргет: 24 часа после отсечения
    lookback_us: int = 14 * DAY_US                   # глубина истории для матрицы item×user (14д на proxy чуть лучше 7д)
    half_life_us: int = 2 * DAY_US                   # полураспад веса события (2 дня: свежее важнее)

    w_view: float = 1.0              # вес просмотра (база)
    w_favorite: float = 4.0          # вес добавления в избранное (интерес сильнее просмотра)
    w_contact: float = 12.0          # вес контакта - то, что и предсказываем
    ln2: float = 0.6931471805599453  # ln(2), чтобы затухание было exp(-ln2 * dt / half_life)

    covisit_top: int = 200           # сколько соседей брать из co-visit
    user_top: int = 150              # сколько своих объявлений пользователя
    pop_top_n: int = 50              # сколько популярных добирать из группы
    k: int = 10                      # размер ответа

    # веса итогового скора (подобраны на proxy-валидации)
    w_cov: float = 0.5
    w_user: float = 3.0
    w_rec: float = 1.0
    w_pop: float = 0.2
    w_fav: float = 1.5               # буст за "в избранном" (is_fav из истории; не путать с w_favorite - весом события)


TEST = Params()                                  # боевой прогон: отсечение 0
PROXY = replace(TEST, cutoff_us=-7 * DAY_US)     # валидация: сдвигаем отсечение на 7 дней назад
