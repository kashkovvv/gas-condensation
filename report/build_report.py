"""Повторить эксперименты и собрать PDF: python -m report.build_report."""

from io import BytesIO
from math import ceil, comb, floor, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import quoteattr

import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import font_manager, mathtext, pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.image import imsave  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER, TA_RIGHT  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.pdfgen.canvas import Canvas  # noqa: E402
from reportlab.platypus import (  # noqa: E402
    Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle,
)

from gas_condensation.config import (  # noqa: E402
    CHECK_LATTICE, CHECK_RUNS, CHECK_SAMPLING, FIGURE_DPI,
)
from gas_condensation.experiment import (  # noqa: E402
    ExperimentResults, ValidationPoint, run_experiments, run_validation,
)
from gas_condensation.plots import create_figures  # noqa: E402
from gas_condensation.theory import (  # noqa: E402
    ISING_TEMPERATURE, hot_energy_per_site, stripe_energy_per_site,
)

REPORT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = REPORT_DIR / "figures"
PDF_PATH = REPORT_DIR / "report.pdf"
AUTHORS = "Кашков Сергей, Богославский Родион"
MARGIN = 50
WIDTH = A4[0] - 2 * MARGIN - 12
ACCENT = colors.HexColor("#163c56")
MUTED = colors.HexColor("#5d7080")
RULE = colors.HexColor("#d2dce3")
FONT = "ReportSans"
BOLD = "ReportSans-Bold"
TITLE = ParagraphStyle("Title", fontName=BOLD, fontSize=30, leading=37,
                       textColor=ACCENT, spaceAfter=12)
SUBTITLE = ParagraphStyle("Subtitle", fontName=FONT, fontSize=12, leading=18,
                          textColor=MUTED, spaceAfter=8)
BODY = ParagraphStyle("Body", fontName=FONT, fontSize=10.4, leading=14.2, spaceAfter=7)
HEADING = ParagraphStyle("Heading", fontName=BOLD, fontSize=14, leading=18,
                         textColor=ACCENT, spaceBefore=7, spaceAfter=8,
                         keepWithNext=True)
CAPTION = ParagraphStyle("Caption", fontName=FONT, fontSize=8.5, leading=11,
                         alignment=TA_CENTER, textColor=MUTED, spaceAfter=8)
CELL = ParagraphStyle("Cell", fontName=FONT, fontSize=9, leading=12)
CELL_HEAD = ParagraphStyle("CellHead", parent=CELL, fontName=BOLD, textColor=ACCENT)
LEAD = ParagraphStyle("Lead", parent=BODY, keepWithNext=True)
EQUATION_NUMBER = ParagraphStyle("EquationNumber", parent=BODY, fontSize=10,
                                 alignment=TA_RIGHT, spaceAfter=0)
EQUATION_NUMBER_WIDTH = 36
EQUATION_SIZE = 11
EQUATION_DPI = 300
MATH_DPI = 360
MATH_SCALE = 72 / MATH_DPI
INLINE_MATH = mathtext.MathTextParser("agg")


def tex_number(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", "{,}")


def text(value: str, style: ParagraphStyle = BODY) -> Paragraph:
    """Набрать фрагменты между знаками доллара как формулы внутри абзаца."""
    parts = value.split("$")
    if len(parts) == 1:
        return Paragraph(value, style)
    if len(parts) % 2 == 0:
        raise ValueError(f"Формула в абзаце не закрыта: {value}")

    properties = FontProperties(family="DejaVu Sans", size=style.fontSize)
    rgb = [round(255 * component) for component in style.textColor.rgb()]
    with TemporaryDirectory(prefix="m9a-math-") as directory:
        for index in range(1, len(parts), 2):
            source = f"${parts[index]}$"
            rendered = INLINE_MATH.parse(source, dpi=MATH_DPI, prop=properties)
            mask = np.asarray(rendered.image)
            pixels = np.empty((*mask.shape, 4), dtype=np.uint8)
            pixels[..., :3] = rgb
            pixels[..., 3] = mask
            path = Path(directory) / f"{index}.png"
            imsave(path, pixels)
            height, width = mask.shape
            parts[index] = (f"<img src={quoteattr(str(path))} "
                            f'width="{width * MATH_SCALE:.3f}" '
                            f'height="{height * MATH_SCALE:.3f}" '
                            f'valign="{-rendered.depth * MATH_SCALE:.3f}"/>')
        # Paragraph считывает изображения при создании абзаца.
        return Paragraph("".join(parts), style)


def heading(value: str) -> Paragraph:
    return Paragraph(value, HEADING)


def equation(tex: str, index: int | None = None) -> Flowable:
    """Поставить формулу по центру страницы, при необходимости с номером справа."""
    buffer = BytesIO()
    mathtext.math_to_image(
        f"${tex}$", buffer,
        prop=FontProperties(family="DejaVu Sans", size=EQUATION_SIZE),
        dpi=EQUATION_DPI, format="png",
    )
    buffer.seek(0)
    width, height = ImageReader(buffer).getSize()
    buffer.seek(0)
    scale = 72 / EQUATION_DPI
    available = A4[0] - 2 * MARGIN - 2 * EQUATION_NUMBER_WIDTH
    if width * scale > available:
        raise ValueError(f"Формула шире строки: {tex}")
    image = Image(buffer, width=width * scale, height=height * scale)
    if index is None:
        image.spaceBefore, image.spaceAfter = 3, 7
        return image
    block = Table(
        [[Spacer(1, 1), image, Paragraph(f"({index})", EQUATION_NUMBER)]],
        colWidths=[EQUATION_NUMBER_WIDTH, available, EQUATION_NUMBER_WIDTH],
    )
    block.setStyle(TableStyle([
        ("ALIGN", (1, 0), (1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    block.spaceBefore, block.spaceAfter = 3, 7
    return block


def table(rows: list[list[str]], widths: list[float]) -> Table:
    cells = [[text(value, CELL_HEAD if index == 0 else CELL) for value in row]
             for index, row in enumerate(rows)]
    result = Table(cells, colWidths=widths, repeatRows=1, spaceAfter=8)
    alternating = [colors.white, colors.HexColor("#f6f8fa")]
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf1f5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), alternating),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return result


def figure(name: str, caption: str, width: float = WIDTH) -> KeepTogether:
    path = str(FIGURES_DIR / f"{name}.png")
    pixels_w, pixels_h = ImageReader(path).getSize()
    return KeepTogether([
        Image(path, width=width, height=width * pixels_h / pixels_w),
        text(caption, CAPTION),
    ])


def cover(canvas: Canvas, doc: SimpleDocTemplate) -> None:
    canvas.setTitle("Конденсация газа")
    canvas.setAuthor(AUTHORS)
    canvas.setSubject("М9А. Фазовый переход в двумерном решёточном газе")


def footer(canvas: Canvas, doc: SimpleDocTemplate) -> None:
    canvas.setStrokeColor(RULE)
    canvas.line(MARGIN, 43, A4[0] - MARGIN, 43)
    canvas.setFont(FONT, 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, 30, "Конденсация газа  |  Проект М9А")
    canvas.drawRightString(A4[0] - MARGIN, 30, str(doc.page))


def crossing_range(results: ExperimentResults) -> str:
    bounds = [value for result in results.crossings
              for value in (result.temperature, result.lower, result.upper)
              if isfinite(value)]
    if not bounds:
        return "пересечение в заданном интервале отсутствует"
    lower = floor(100 * min(bounds)) / 100
    upper = ceil(100 * max(bounds)) / 100
    midpoint = tex_number((lower + upper) / 2)
    interval = rf"$[{tex_number(lower)};\,{tex_number(upper)}]$"
    return rf"$T \approx {midpoint}$ (ориентир {interval})"


def introduction(results: ExperimentResults) -> list[Flowable]:
    sides = "$" + ",\\ ".join(map(str, results.parameters.sizes)) + "$"
    return [
        Spacer(1, 122),
        Paragraph("Конденсация газа", TITLE),
        Paragraph("Проект М9А, курс &laquo;Цифровизация физических процессов&raquo;",
                  SUBTITLE),
        Spacer(1, 20),
        Paragraph(AUTHORS, SUBTITLE),
        Paragraph("2026", SUBTITLE),
        Spacer(1, 56),
        text(f"Смоделировали газ на квадратной сетке. С помощью случайных переносов "
             f"частиц (метод Монте-Карло) проследили, как меняются энергия и "
             f"расположение частиц при нагревании. Стороны решёток равны {sides}."),
        text(f"При низких температурах возникает плотная область, окружённая "
             f"разреженным газом. Пересечения кривых дают оценку "
             f"{crossing_range(results)}. "
             f"Точное значение для бесконечной решётки составляет "
             f"${tex_number(ISING_TEMPERATURE, 6)}$."),
        text(r"Для проверки перебрали все способы разместить частицы на решётке "
             r"$3\times3$. Также сравнили два старта расчёта: частицы разбросаны "
             "случайно или собраны в плотную полосу."),
        PageBreak(),
    ]


def model(results: ExperimentResults) -> list[Flowable]:
    setup = results.parameters
    sampling = setup.sampling
    temperatures = setup.temperatures
    return [
        heading("1. Модель решёточного газа"),
        text(r"На решётке $M\times M$ каждая ячейка занята ($n_i=1$) или пуста "
             "($n_i=0$). Соседи имеют общую сторону. Левый край соединён с правым, "
             "а верхний с нижним. Так у каждой ячейки четыре соседа. Каждая пара "
             "занятых соседей уменьшает энергию на единицу.", LEAD),
        equation(r"E = -\sum_{\langle i,j\rangle} n_i\,n_j,"
                 r"\qquad \sum_i n_i = N,\qquad V = M^2", 1),
        text("Занята половина ячеек. В расчёте используем безразмерную температуру.",
             LEAD),
        equation(r"N = \dfrac{V}{2},"
                 r"\qquad T = \dfrac{k_{\mathrm{Б}}\,T_{\mathrm{физ}}}{\varepsilon}"),
        text(r"Здесь $T_{\mathrm{физ}}$ задана в кельвинах, $k_{\mathrm{Б}}$ есть "
             r"постоянная Больцмана, а $\varepsilon$ обозначает энергию одной связи. "
             "В одном запуске размер решётки, число частиц и температура постоянны."),
        heading("2. Алгоритм Метрополиса"),
        text("<b>Алгоритм Метрополиса</b> [4] решает, когда принять случайный "
             "перенос. Выбираем занятую ячейку $i$ и пустую $j$. Числа $b_i$ и $b_j$ "
             "показывают, сколько занятых соседей у этих ячеек до переноса. Если "
             "ячейки соседние, в формуле (2) прибавляем $1$, потому что частица "
             "уйдёт из исходной ячейки.", LEAD),
        equation(r"\Delta E = b_i - b_j + \mathbf{1}_{i\sim j},"
                 r"\qquad p = \min\!\left(1,\,\exp\!\left(-\dfrac{\Delta E}{T}\right)"
                 r"\right)", 2),
        text(r"Разность $\Delta E=E_{\mathrm{после}}-E_{\mathrm{до}}$ "
             r"показывает, как изменится энергия. При $\Delta E\leq 0$ "
             r"частицу переносим всегда. Если энергия растёт, переносим её "
             r"с вероятностью $p$ из (2). Например, при $T=0{,}50$ и $\Delta E=1$ "
             r"получаем "
             r"$p=e^{-2}\approx 0{,}135$. "
             "При $T=0$ отклоняются обмены с ростом энергии."),
        text("Мы предлагаем перенос в обе стороны с одинаковой вероятностью "
             r"$1/[N(V-N)]$. Правило (2) даёт нужное соотношение частот при $T>0$: "
             r"чем ниже энергия $E$, тем больше вес расположения частиц $\exp(-E/T)$."),
        text("<b>Свип</b> означает $V=M^2$ попыток переноса, в том числе тех, "
             r"которые отклонили. На решётке $32\times32$ это 1024 попытки. "
             "Цепью Монте-Карло называют ряд состояний решётки по ходу расчёта. "
             "Прежде чем делать замеры, даём решётке время выйти на равновесие. "
             "Выход на равновесие называют <b>релаксацией</b>. Чтобы перевести "
             "свипы в секунды, нужна отдельная модель движения частиц."),
        heading("3. Настройки расчёта"),
        table([
            ["Параметр", "Значение"],
            ["Размер $M$ и число частиц $N$",
             ", ".join(f"$({side};\\,{side**2 // 2})$" for side in setup.sizes)],
            ["Температуры",
             f"{len(temperatures)} значений от ${tex_number(temperatures[0])}$ до "
             f"${tex_number(temperatures[-1])}$"],
            ["Запуски для пары $(M,T)$",
             f"{setup.random_runs} со случайной расстановкой и "
             f"{setup.stripe_runs} из полосы"],
            ["Свипы до и после начала измерений",
             f"{sampling.burn_in} до замеров, {sampling.production} на замеры"],
            ["Запись замеров и число для генератора",
             f"каждые {sampling.sample_every} свипов, начальное число {setup.seed}"],
        ], [WIDTH * 0.48, WIDTH * 0.52]),
        text("Разброс между запусками показывает точность средних значений. "
             "Начальное число генератора позволяет повторить случайные переносы."),
        PageBreak(),
    ]


def configurations(results: ExperimentResults) -> list[Flowable]:
    side = results.parameters.sizes[-1]
    temperatures = results.parameters.snapshot_temperatures
    cold, warm = temperatures[0], temperatures[-1]
    cold_point, warm_point = results.points[side, cold], results.points[side, warm]
    deviations = []
    for temperature in results.parameters.convergence_temperatures:
        pt = results.points[side, temperature]
        random_e = [run.energy_per_site for run in pt.chains if not run.settings.stripe]
        stripe_e = [run.energy_per_site for run in pt.chains if run.settings.stripe]
        gap = abs(sum(random_e) / len(random_e) - sum(stripe_e) / len(stripe_e))
        deviations.append(f"${tex_number(gap, 4)}$ при $T={tex_number(temperature)}$")
    return [
        heading("4. Как частицы распределяются по решётке"),
        text(f"При $T={tex_number(cold)}$ частицы собираются в плотную полосу. "
             "Поскольку края решётки соединены, полоса может проходить через край "
             f"рисунка. При $T={tex_number(warm)}$ остаются только небольшие группы."),
        figure("equilibrium",
               rf"Рис. 1. Решётка ${side}\times {side}$ в конце первых запусков "
               "со случайной расстановкой. Тёмные ячейки заняты. "
               "Внизу средняя энергия всех запусков и её предельные значения.",
               width=454),
        text(f"Энергия на ячейку меняется от ${tex_number(cold_point.energy.mean, 3)}$ "
             f"при $T={tex_number(cold)}$ до ${tex_number(warm_point.energy.mean, 3)}$ "
             f"при $T={tex_number(warm)}$. При нагревании связей становится меньше."),
        figure("convergence",
               "Рис. 2. Ход расчёта из двух начальных положений. Для линий брали "
               "среднее по запускам и коротким отрезкам. "
               "Пунктир отмечает начало замеров.",
               width=454),
        text(f"В начале энергия зависит от расстановки частиц. Во время замеров "
             f"разница средней энергии на ячейку составила {' и '.join(deviations)}. "
             "Даже когда энергия почти перестаёт меняться, большой сгусток частиц "
             "может ещё долго менять форму."),
        PageBreak(),
    ]


def transition(results: ExperimentResults) -> list[Flowable]:
    rows = [["Размеры $M$", "Температура пересечения", "Диапазон оценок"]]
    for crossing in results.crossings:
        sizes = " и ".join(f"${side}$" for side in crossing.sizes)
        lower = tex_number(crossing.lower, 3)
        upper = tex_number(crossing.upper, 3)
        rows.append([sizes, f"${tex_number(crossing.temperature, 3)}$",
                     rf"$[{lower};\,{upper}]$"])
    if not results.crossings:
        rows.append(["", "Кривые не пересеклись", ""])
    heat_peaks = [max((pt for pt in results.curve(side) if pt.temperature > 0),
                      key=lambda pt: pt.heat_capacity.mean)
                  for side in results.parameters.sizes]
    peaks = ",\\ ".join(tex_number(pt.temperature) for pt in heat_peaks)
    sides = ",\\ ".join(str(pt.lattice.side) for pt in heat_peaks)
    low, high = results.parameters.crossing_window
    return [
        heading("5. Температура перехода"),
        text("Чтобы заметить плотную полосу, сравниваем заполнение с волной длиной "
             "в сторону решётки. Чем больше сходство, тем больше "
             "<b>первая Фурье-мода</b>. Формула (3) учитывает вклад вдоль обеих осей.",
             LEAD),
        equation(r"Q = \left|\dfrac{1}{V}\sum_{x,y} n_{xy}\,e^{2\pi i x/M}\right|^2"
                 r" + \left|\dfrac{1}{V}\sum_{x,y} n_{xy}\,e^{2\pi i y/M}\right|^2", 3),
        text(r"Около перехода связь между заполнением ячеек слабеет как "
             r"$r^{-1/4}$ [2,&nbsp;3], где $r$ обозначает расстояние. Поэтому "
             r"среднее $Q$ убывает как $M^{-1/4}$. Умножаем его на $M^{1/4}$ "
             "и ищем температуру, при которой кривые пересекаются."),
        figure("transition",
               r"Рис. 3. Сверху график $M^{1/4}\langle Q\rangle$, снизу теплоёмкость "
               "на ячейку. Отрезки показывают ошибку среднего. Пунктир отмечает "
               "точную температуру перехода.", width=392),
        table(rows, [110, 150, WIDTH - 260]),
        text(rf"Между ${tex_number(low)}$ и ${tex_number(high)}$ соединяли точки "
             "прямыми. Затем пересчитывали пересечение для случайных наборов "
             "запусков. Один запуск мог попасть в набор несколько раз, а число "
             "запусков каждого вида сохранялось. Это <b>бутстрэп</b>. "
             f"В таблице средние 68% оценок. Получаем {crossing_range(results)}."),
        text(r"<b>Теплоёмкость</b> показывает рост энергии при нагревании. "
             r"Считаем её на ячейку по разбросу энергии $\mathrm{Var}(E)$.",
             LEAD),
        equation(r"c = \dfrac{\mathrm{Var}(E)}{V\,T^2}"),
        text(rf"Пики видны при $T\in\{{{peaks}\}}$ для $M={sides}$ соответственно."),
        PageBreak(),
    ]


def checks(
    results: ExperimentResults, validation: tuple[ValidationPoint, ...],
) -> list[Flowable]:
    side = results.parameters.sizes[-1]
    lattice = results.curve(side)[0].lattice
    rows = [["$T$", "$E/V$, точно", "$E/V$, Монте-Карло",
             "$c$, точно", "$c$, Монте-Карло"]]
    for check in validation:
        energy = tex_number(check.energy.mean, 5)
        energy_error = tex_number(check.energy.stderr, 5)
        heat = tex_number(check.heat_capacity.mean, 4)
        heat_error = tex_number(check.heat_capacity.stderr, 4)
        rows.append([
            f"${tex_number(check.temperature)}$",
            f"${tex_number(check.exact.energy_per_site, 5)}$",
            rf"${energy}\pm {energy_error}$",
            f"${tex_number(check.exact.heat_capacity_per_site, 4)}$",
            rf"${heat}\pm {heat_error}$",
        ])
    total_cases = comb(CHECK_LATTICE.sites, CHECK_LATTICE.particles)
    return [
        heading("6. Сравнение с теорией"),
        text(rf"<b>Полный перебор.</b> Для решётки ${CHECK_LATTICE.side}\times "
             f"{CHECK_LATTICE.side}$ с $N={CHECK_LATTICE.particles}$ учли все "
             f"{total_cases} способов расставить частицы. Для каждой $T$ сделали "
             f"{CHECK_RUNS} запусков со случайным началом и по "
             f"{CHECK_SAMPLING.production} свипов замеров. "
             r"После знака $\pm$ указана стандартная ошибка среднего."),
        table(rows, [40, 78, 124, 77, WIDTH - 319]),
        text(r"<b>Пределы температуры.</b> При $T\to\infty$ все способы расставить "
             r"$N$ частиц одинаково вероятны. Для каждой пары соседних ячеек "
             r"вероятность занять обе равна $N(N-1)/[V(V-1)]$. Всего таких пар $2V$. "
             r"При $T\to0$ полоса шириной $M/2$ имеет границу длиной $P=2M$. "
             "Каждая из $B$ связей входит в подсчёт сторон занятых ячеек дважды, "
             "а граница входит один раз. Получаем $4N=2B+P$. "
             "Поэтому $E=-B=-2N+P/2$.", LEAD),
        equation(r"\dfrac{\langle E\rangle_{\infty}}{V} = "
                 r"-\dfrac{2\,N(N-1)}{V(V-1)},"
                 r"\qquad \dfrac{E_{\min}}{V} = -1 + \dfrac{1}{M}", 4),
        text("Граница короче $2M$ невозможна. Если в каждой строке есть и частицы, "
             "и пустые клетки, каждая строка даёт хотя бы два участка границы. "
             "То же верно для столбцов. В остальных случаях есть целиком пустые "
             "либо целиком занятые строка и столбец. Они пересекаются, поэтому "
             "либо оба пусты, либо оба заняты. Во втором случае поменяем пустые "
             "клетки на занятые, а занятые на пустые. Граница останется прежней. "
             "Теперь каждая непустая строка и каждый непустой столбец "
             "дают не меньше двух участков. Произведение числа таких строк и "
             "столбцов не меньше $V/2$, значит, их сумма больше $M$."),
        text(f"Для $M={side}$ предельные значения на рис. 1 равны "
             rf"${tex_number(hot_energy_per_site(lattice), 4)}$ при $T\to\infty$ и "
             rf"${tex_number(stripe_energy_per_site(side), 4)}$ при $T\to 0$. "
             "При нагревании средняя энергия приближается к верхнему пределу."),
        text("<b>Точная температура.</b> Присвоим каждой ячейке знак $s_i$: "
             "$+1$ для занятой и $-1$ для пустой. Тогда $n_i=(1+s_i)/2$. "
             "При половинном заполнении сумма знаков равна нулю. Подстановка "
             "в (1) даёт модель Изинга с $J=1/4$ и добавкой к энергии $-V/2$. "
             "Для неё температура перехода точно известна из решения Онзагера [2].",
             LEAD),
        equation(r"\sinh\!\left(\dfrac{2J}{T_{\mathrm{c}}}\right) = 1"
                 r"\quad\Rightarrow\quad "
                 r"T_{\mathrm{c}} = \dfrac{1}{2\ln(1+\sqrt{2})}"
                 r" \approx 0{,}567296", 5),
        text("Точное значение попадает в диапазон, найденный методом Монте-Карло."),
        heading("Источники"),
        text("[1] Попов П. В. Цифровизация физических процессов. Программа курса "
             "и задания ВШПИ, 2026. С. 10-11, 14-15."),
        text('[2] Onsager L. Crystal Statistics. I. A Two-Dimensional Model with an '
             'Order-Disorder Transition. '
             '<link href="https://doi.org/10.1103/PhysRev.65.117" '
             'color="#163c56">Phys. Rev. 65, 117-149 (1944).</link>'),
        text('[3] Wu T. T., McCoy B. M., Tracy C. A., Barouch E. Spin-spin correlation '
             'functions for the two-dimensional Ising model. '
             '<link href="https://doi.org/10.1103/PhysRevB.13.316" '
             'color="#163c56">Phys. Rev. B 13, 316-374 (1976).</link>'),
        text('[4] Metropolis N. et al. Equation of State Calculations by Fast '
             'Computing Machines. <link href="https://doi.org/10.1063/1.1699114" '
             'color="#163c56">J. Chem. Phys. 21, 1087-1092 (1953).</link>'),
    ]


def build_report(
    results: ExperimentResults, validation: tuple[ValidationPoint, ...],
) -> None:
    """Сохранить графики и собрать итоговый PDF из фактических измерений."""
    for name, weight in ((FONT, "normal"), (BOLD, "bold")):
        properties = FontProperties(family="DejaVu Sans", weight=weight)
        path = font_manager.findfont(properties)
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, chart in create_figures(results).items():
        chart.savefig(FIGURES_DIR / f"{name}.png", dpi=FIGURE_DPI)
        plt.close(chart)
    document = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, topMargin=46,
                                 bottomMargin=59, leftMargin=MARGIN, rightMargin=MARGIN)
    story = (introduction(results) + model(results) + configurations(results)
             + transition(results) + checks(results, validation))
    document.build(story, onFirstPage=cover, onLaterPages=footer)
    print(f"Отчёт собран: {PDF_PATH}")


def main() -> None:
    print("Повторяем численные эксперименты для отчёта.", flush=True)
    build_report(run_experiments(), run_validation())


if __name__ == "__main__":
    main()
