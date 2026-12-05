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
    CHECK_CUBE, CHECK_LATTICE, CHECK_RUNS, CHECK_SAMPLING, FIGURE_DPI, SCAN_3D,
)
from gas_condensation.experiment import (  # noqa: E402
    ExperimentResults, TemperaturePoint, ValidationPoint,
    run_experiments, run_validation,
)
from gas_condensation.plots import create_figures  # noqa: E402
from gas_condensation.theory import (  # noqa: E402
    ISING_TEMPERATURE, ISING_TEMPERATURE_3D,
    hot_energy_per_site, stripe_energy_per_site,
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
SUBHEADING = ParagraphStyle("Subheading", parent=HEADING, fontSize=11, leading=15,
                            spaceBefore=6, spaceAfter=4)
CAPTION = ParagraphStyle("Caption", fontName=FONT, fontSize=8.5, leading=11,
                         alignment=TA_CENTER, textColor=MUTED, spaceAfter=8)
TABLE_CAPTION = ParagraphStyle("TableCaption", parent=CAPTION, keepWithNext=True,
                               spaceBefore=4, spaceAfter=5)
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


def value(number: float, digits: int = 2) -> str:
    """Число для вставки в текст или таблицу."""
    return f"${tex_number(number, digits)}$"


def interval(lower: float, upper: float, digits: int = 2) -> str:
    return rf"$[{tex_number(lower, digits)};\,{tex_number(upper, digits)}]$"


def crossing_range(results: ExperimentResults) -> str:
    values = [number for crossing in results.crossings
              for number in (crossing.temperature, crossing.lower, crossing.upper)
              if isfinite(number)]
    if not values:
        return "пересечения в выбранном диапазоне не найдены"
    lower = floor(100 * min(values)) / 100
    upper = ceil(100 * max(values)) / 100
    mean = sum(crossing.temperature for crossing in results.crossings)
    central = tex_number(mean / len(results.crossings))
    return rf"$T_\mathrm{{c}}\approx{central}$, диапазон {interval(lower, upper)}"


def subheading(value: str) -> Paragraph:
    return text(value, SUBHEADING)


def table_caption(value: str) -> Paragraph:
    return text(value, TABLE_CAPTION)


def introduction(flat: ExperimentResults, cube: ExperimentResults) -> list[Flowable]:
    return [
        Spacer(1, 108),
        Paragraph("Конденсация газа", TITLE),
        Paragraph("Проект М9А, курс &laquo;Цифровизация физических процессов&raquo;",
                  SUBTITLE),
        Spacer(1, 20),
        Paragraph(AUTHORS, SUBTITLE),
        Paragraph("2026", SUBTITLE),
        Spacer(1, 45),
        subheading("Цель работы"),
        text("Определить, при какой температуре частицы на решётке собираются в "
             "плотную область. Число частиц фиксировано, занята половина ячеек. "
             "Основной расчёт проведён на квадратной решётке, затем тот же опыт "
             "повторён на кубической."),
        subheading("Как получен результат"),
        text("Сначала выписали энергию и правило переноса частицы. Проверили расчёт "
             "на малых решётках, перебрав все расстановки. Затем сравнили "
             "несколько размеров решётки и два начальных состояния. Температуру "
             "оценили по тому, как меняется распределение частиц при нагревании."),
        table_caption("Температура перехода в единицах модели"),
        table([
            ["Решётка", "Расчёт Монте-Карло", "Ориентир для бесконечной решётки"],
            ["Квадратная", crossing_range(flat), value(ISING_TEMPERATURE, 6)],
            ["Кубическая", crossing_range(cube), value(ISING_TEMPERATURE_3D, 6)],
        ], [88, 212, WIDTH - 300]),
        text("Средние оценки получены из пересечений кривых. Диапазоны "
             "учитывают разброс между запусками и размерами решётки (раздел 7)."),
        PageBreak(),
    ]


def model() -> list[Flowable]:
    return [
        heading("1. Постановка задачи и энергия модели"),
        text(r"Решётка состоит из $V=M^d$ ячеек, где $M$ обозначает длину стороны, "
             r"а $d$ равна 2 на плоскости и 3 в объёме. Для половинного заполнения "
             r"берём чётное $M$ и $N=V/2$. Для ячейки $i$ число $n_i$ равно единице, "
             "если она занята, "
             "и нулю, если пуста. В одной ячейке помещается одна частица."),
        text("Ближайшие соседи имеют общую сторону в 2D или грань в 3D. "
             "Противоположные края соединены. Например, из правого края можно "
             "перейти сразу в левый. У каждой ячейки четыре соседа на плоскости "
             "и шесть в кубе."),
        subheading("Какая конфигурация имеет меньшую энергию"),
        text(r"Две занятые соседние ячейки образуют связь энергией $-\varepsilon$. "
             r"Делим физическую энергию на $\varepsilon$ и считаем каждую связь "
             "один раз. Произведение двух чисел заполнения равно единице только "
             "у занятой пары.", LEAD),
        equation(r"E = -\sum_{\langle i,j\rangle} n_i n_j,"
                 r"\qquad \sum_i n_i = N", 1),
        text(r"В расчёте $T$ показывает отношение тепловой энергии к энергии "
             r"одной связи. $T_{\mathrm{физ}}$ измеряется в кельвинах, "
             r"$k_{\mathrm{Б}}$ обозначает постоянную Больцмана.", LEAD),
        equation(r"T = \dfrac{k_{\mathrm{Б}}\,T_{\mathrm{физ}}}{\varepsilon}", 2),
        subheading("Чего ожидать при нагревании"),
        text("При большой температуре почти все расстановки равновероятны. "
             "Вероятность, что обе ячейки выбранной пары заняты, равна "
             r"$N/V$, умноженному на $(N-1)/(V-1)$. Всего соседних пар $dV$: "
             "у каждой ячейки по два соседа вдоль каждой оси, а каждую пару "
             "делим между её двумя концами.", LEAD),
        equation(r"\dfrac{\langle E\rangle_{\infty}}{V}"
                 r" = -d\,\dfrac{N(N-1)}{V(V-1)}", 3),
        text(r"При низкой температуре частицы выигрывают энергию, собираясь вместе. "
             r"Если половина решётки заполнена сплошной полосой или слоем, граница "
             r"между занятыми и пустыми ячейками состоит из двух сторон по $M^{d-1}$ "
             r"рёбер, так что $P=2M^{d-1}$. Подсчёт "
             r"сторон занятых ячеек даёт $2dN=2B+P$, где $B$ обозначает число связей. "
             "По (1) энергия равна минус числу связей.", LEAD),
        equation(r"\dfrac{E_{\mathrm{слой}}}{V}"
                 r" = \dfrac{-dN+P/2}{V} = -\dfrac{d}{2}+\dfrac{1}{M}", 4),
        text("Формулы (3) и (4) дают два ориентира для графиков. В первом случае "
             "частицы перемешаны. Во втором они образуют плотный слой."),
        PageBreak(),
    ]


def validation_rows(
    validation: tuple[ValidationPoint, ...], lattice: str,
) -> list[list[str]]:
    return [
        [
            lattice, value(check.temperature),
            value(check.exact.energy_per_site, 5),
            rf"${tex_number(check.energy.mean, 5)}"
            rf"\pm {tex_number(check.energy.stderr, 5)}$",
            value(check.exact.heat_capacity_per_site, 5),
            rf"${tex_number(check.heat_capacity.mean, 5)}"
            rf"\pm {tex_number(check.heat_capacity.stderr, 5)}$",
        ]
        for check in validation
    ]


def method(
    flat_checks: tuple[ValidationPoint, ...], cube_checks: tuple[ValidationPoint, ...],
) -> list[Flowable]:
    return [
        heading("2. Перенос частицы и проверка программы"),
        subheading("Как меняется энергия при переносе"),
        text(r"Выбираем занятую ячейку $i$ и пустую $j$. Числа $b_i$ и $b_j$ "
             "показывают, сколько у них занятых соседей до переноса. Уход частицы "
             "из ячейки "
             r"$i$ разрывает $b_i$ связей. На новом месте появляется $b_j$ связей, "
             r"за вычетом одной, если $i$ и $j$ соседствуют. Частица из $i$ уже ушла.",
             LEAD),
        equation(r"\Delta E = b_i-b_j+\mathbf{1}_{i\sim j}", 5),
        text(r"Например, у двух соседних ячеек может быть по два занятых соседа "
             r"до переноса. Тогда рвутся две связи и появляется одна. Получается "
             r"$\Delta E=2-2+1=1$. По правилу Метрополиса [2] перенос принимается "
             "всегда, когда энергия снижается или остаётся прежней. При росте энергии "
             "программа сравнивает вероятность приёма со случайным числом.", LEAD),
        equation(r"p=\min\!\left(1,\,\exp\!\left(-\dfrac{\Delta E}{T}\right)\right)",
                 6),
        text(r"В примере при $T=0{,}50$ шанс переноса равен $e^{-2}\approx 0{,}135$. "
             r"При $T=0$ шаги с ростом энергии отклоняются. Число частиц в любом "
             "переносе сохраняется."),
        text(r"Прямой и обратный переносы предлагаются с одинаковой вероятностью "
             r"$1/[N(V-N)]$. По (6) отношение вероятностей их приёма равно "
             r"$\exp(-\Delta E/T)$. Это отношение совпадает с отношением весов "
             "двух состояний, поэтому в равновесии правило даёт нужные частоты."),
        subheading("Проверка полным перебором"),
        text(r"На малой решётке можно выписать все расстановки и их энергии $E_s$. "
             r"Вес расстановки пропорционален $\exp(-E_s/T)$. Чтобы получить "
             "точное среднее, складываем энергии с этими весами и делим на сумму "
             "весов.", LEAD),
        equation(r"\langle E\rangle"
                 r" = \dfrac{\sum_s E_s\,e^{-E_s/T}}{\sum_s e^{-E_s/T}}", 7),
        text(f"Перебрали {comb(CHECK_LATTICE.sites, CHECK_LATTICE.particles)} "
             r"расстановок на решётке $3\times3$ с четырьмя частицами и "
             f"{comb(CHECK_CUBE.sites, CHECK_CUBE.particles)} в кубе со стороной "
             "3 с двумя частицами. В кубе у 81 соседней пары энергия $-1$, "
             f"у остальных $0$. Для сравнения сделали {CHECK_RUNS} запусков "
             f"при каждом $T$, по {CHECK_SAMPLING.production} свипов замеров."),
        table_caption("Таблица 1. Полный перебор и средние Монте-Карло"),
        table([
            ["Решётка", "$T$", "$E/V$, точно", "$E/V$, расчёт",
             "$c$, точно", "$c$, расчёт"],
            *validation_rows(flat_checks, "Квадрат"),
            *validation_rows(cube_checks, "Куб"),
        ], [59, 39, 67, 119, 65, WIDTH - 349]),
        text("После знака $\\pm$ указана ошибка среднего по запускам. "
             "Различия со значениями перебора сопоставимы с этими ошибками."),
        PageBreak(),
    ]


def start_difference(point: TemperaturePoint) -> float:
    random = [run.energy_per_site for run in point.chains if not run.settings.stripe]
    layer = [chain.energy_per_site for chain in point.chains if chain.settings.stripe]
    return abs(sum(random) / len(random) - sum(layer) / len(layer))


def sampling_page(flat: ExperimentResults, cube: ExperimentResults) -> list[Flowable]:
    def sizes(results: ExperimentResults) -> str:
        return "$" + ",\\ ".join(map(str, results.parameters.sizes)) + "$"

    def temperatures(results: ExperimentResults) -> str:
        grid = results.parameters.temperatures
        return f"{len(grid)} от {value(grid[0])} до {value(grid[-1])}"

    def runs(results: ExperimentResults) -> str:
        random_runs = results.parameters.random_runs
        layer_runs = results.parameters.stripe_runs
        return f"{random_runs} случайных + {layer_runs} из слоя"

    largest_flat = flat.parameters.sizes[-1]
    largest_cube = cube.parameters.sizes[-1]
    flat_near = flat.parameters.convergence_temperatures[-1]
    cube_near = cube.parameters.convergence_temperatures[-1]
    flat_gap = start_difference(flat.points[largest_flat, flat_near])
    cube_gap = start_difference(cube.points[largest_cube, cube_near])
    flat_step, cube_step = (flat.parameters.sampling.sample_every,
                            cube.parameters.sampling.sample_every)
    return [
        heading("3. Как проводили расчёт"),
        text("Для каждого размера решётки и каждой температуры запускали несколько "
             "независимых расчётов. В части запусков клетки заняты случайно, "
             "в остальных частицы собраны в плотную полосу или слой. Сравнение "
             "этих двух стартов помогает понять, достаточно ли долго ждали "
             "перед измерениями."),
        text("Один <b>свип</b> означает столько попыток переноса, сколько ячеек "
             "в решётке. В это число входят и отклонённые попытки. В первые свипы "
             "система выходит на равновесие, то есть её средние перестают заметно "
             "меняться со временем."),
        table_caption("Таблица 2. Серии расчётов при половинном заполнении"),
        table([
            ["Параметр", "Квадратная решётка", "Кубическая решётка"],
            ["Сторона $M$", sizes(flat), sizes(cube)],
            ["Число и диапазон температур", temperatures(flat), temperatures(cube)],
            ["Запуски на один размер и температуру", runs(flat), runs(cube)],
            ["Свипы до начала замеров",
             str(flat.parameters.sampling.burn_in),
             str(cube.parameters.sampling.burn_in)],
            ["Свипы для замеров",
             str(flat.parameters.sampling.production),
             str(cube.parameters.sampling.production)],
            ["Запись состояния",
             f"каждые {flat_step} свипов", f"каждые {cube_step} свипов"],
        ], [216, 134, WIDTH - 350]),
        figure("convergence",
               f"Рис. 1. Энергия для двух стартов на квадратной решётке "
               f"$M={largest_flat}$. Пунктир отмечает начало замеров.", width=432),
        figure("convergence_3d",
               f"Рис. 2. Такая же проверка на кубической решётке "
               f"$M={largest_cube}$.", width=432),
        text(f"Около перехода разница средних энергий на ячейку между двумя "
             f"стартами составила {value(flat_gap, 4)} "
             f"на квадратной решётке и {value(cube_gap, 4)} "
             "на кубической. Для расчёта средних использовали участок после "
             "пунктира, где энергия колеблется около примерно постоянного уровня. "
             "Крупные области всё ещё могут менять форму."),
        PageBreak(),
    ]


def observables() -> list[Flowable]:
    return [
        heading("4. Какие величины показывают переход"),
        subheading("Энергия и теплоёмкость"),
        text(r"По (1) считаем энергию каждой записанной расстановки. Делим на $V$, "
             "чтобы сравнивать разные размеры решётки. Чем больше занятых соседних "
             "пар, тем ниже энергия. На графике берём среднее по замерам."),
        text("Теплоёмкость показывает, насколько растёт средняя энергия при "
             r"нагревании. Из (7) её можно найти по разбросу энергий. Производная "
             r"веса $e^{-E_s/T}$ по температуре даёт множитель $E_s/T^2$. При "
             "дифференцировании дроби (7) появляются два слагаемых: средний квадрат "
             "энергии и квадрат её среднего.", LEAD),
        equation(r"c=\dfrac{1}{V}\dfrac{d\langle E\rangle}{dT}"
                 r"=\dfrac{\langle E^2\rangle-\langle E\rangle^2}{VT^2}", 8),
        text("Считаем (8) внутри каждого запуска после начала измерений, затем "
             "усредняем оценки по запускам. Широкий максимум теплоёмкости "
             "показывает область, где энергия меняется быстрее всего."),
        subheading("Есть ли на решётке плотная область"),
        text(r"Средняя доля занятых ячеек $N/V$ постоянна. Поэтому сравниваем "
             "заполнение разных частей решётки. Для каждой оси используем волну "
             "с одним полным периодом от края до края. Если частицы распределены "
             "почти равномерно, вклады из разных мест компенсируются. Если частицы "
             "собраны в полосу или слой, компенсация слабее."),
        text(r"Координата $r_{i,a}$ показывает положение ячейки $i$ на оси $a$. "
             r"Вклад волны вдоль этой оси равен $A_a$. Комплексная экспонента "
             r"записывает синус и косинус вместе ($\mathrm{i}^2=-1$). Берём "
             "квадрат модуля, чтобы сдвиг полосы не менял ответ, и складываем "
             "по всем осям, чтобы учесть её поворот на прямой угол.", LEAD),
        equation(r"A_a=\dfrac{1}{V}\sum_i n_i\,e^{2\pi\mathrm{i}r_{i,a}/M},"
                 r"\qquad Q=\sum_{a=1}^{d}|A_a|^2", 9),
        subheading("Как сравниваем размеры решётки"),
        text(r"Вблизи перехода связь между заполнением двух ячеек убывает с "
             r"расстоянием $r$ примерно как $r^{-x}$ [4, 5]. После возведения $A_a$ "
             r"в квадрат возникают произведения заполнений двух ячеек. На "
             r"расстоянии $r$ таких вкладов на одну ячейку порядка $r^{d-1}$. "
             r"Исходную ячейку можно выбрать $V$ способами, поэтому из делителя "
             r"$V^2$ в (9) остаётся $V=M^d$. Получаем оценку", LEAD),
        equation(r"\langle Q\rangle \sim \dfrac{1}{M^d}\sum_{r=1}^{M}r^{d-1-x}"
                 r"\sim \dfrac{M^{d-x}}{M^d}=M^{-x}"),
        text("Умножаем среднее на обратную степень. В области перехода графики "
             "для разных размеров тогда должны сближаться.", LEAD),
        equation(r"S_M(T)=M^x\langle Q\rangle,\qquad"
                 r"x=1/4\ (d=2),\quad x\approx1{,}036\ (d=3)", 10),
        text(r"У каждой кривой есть своя ошибка измерения и поправка от конечного "
             r"размера. Поэтому дальше ищем пересечения соседних размеров и "
             "сравниваем оценки между собой."),
        PageBreak(),
    ]


def dimension_results(results: ExperimentResults, square: bool) -> list[Flowable]:
    size = results.parameters.sizes[-1]
    temperatures = results.parameters.snapshot_temperatures
    cold = results.points[size, temperatures[0]]
    center = results.points[size, temperatures[len(temperatures) // 2]]
    hot = results.points[size, temperatures[-1]]
    suffix = "" if square else "_3d"
    names = ("5. Квадратная решётка", "6. Кубическая решётка")
    snapshot_index, transition_index = (3, 4) if square else (5, 6)
    sample_table, peaks_table = (3, 4) if square else (5, 6)
    shape = "плотная полоса" if square else "плотный слой"
    cold_name = value(temperatures[0])
    center_name = value(center.temperature)
    hot_name = value(hot.temperature)
    points = results.curve(size)
    peaks = [
        max(results.curve(side), key=lambda point: point.heat_capacity.mean)
        for side in results.parameters.sizes
    ]
    heat_comment = (
        "При увеличении решётки максимум уходит к более высоким температурам. "
        "Это согласуется со смещением области резкого роста энергии на конечных "
        "решётках. Для численной оценки перехода используем верхнюю панель."
        if square else
        "Для самого малого куба максимум из измеренных значений пришёлся на "
        "нижний край температурной сетки. По теплоёмкости здесь можно судить "
        "о широком диапазоне нагрева. Для оценки перехода берём пересечения "
        "кривых на верхней панели."
    )
    cold_limit = stripe_energy_per_site(size, results.parameters.dimensions)
    hot_limit = hot_energy_per_site(points[0].lattice)
    cube_color_note = "" if square else " Чем больше занятых соседей, тем темнее кубик."
    return [
        heading(names[0] if square else names[1]),
        text(f"Показана решётка со стороной $M={size}$. При $T$, равной {cold_name}, "
             f"видна {shape}. При {center_name} плотная область даёт менее "
             f"выраженный рисунок, а при {hot_name} частицы перемешаны "
             "по всей решётке."),
        figure(f"equilibrium{suffix}",
               f"Рис. {snapshot_index}. Сверху состояния в конце первых запусков."
               f"{cube_color_note} Снизу средняя энергия на ячейку "
               "и два ориентира из (3) и (4).",
               width=WIDTH),
        table_caption(f"Таблица {sample_table}. Измерения при $M={size}$"),
        table([
            ["Температура $T$", "Средняя энергия $E/V$", "Средняя величина $Q$"],
            *[
                [
                    value(point.temperature),
                    value(point.energy.mean, 4),
                    value(float(np.mean([run.mean_mode for run in point.chains])), 4),
                ]
                for point in (cold, center, hot)
            ],
        ], [120, 166, WIDTH - 286]),
        text(f"У плотного слоя из (4) энергия на ячейку равна {value(cold_limit, 4)}, "
             f"а у полностью перемешанной решётки из (3) она равна "
             f"{value(hot_limit, 4)}. При нагревании энергия растёт, потому что "
             "занятых соседних пар становится меньше. Величина $Q$ при этом "
             "падает, что согласуется с исчезновением плотной области на снимках."),
        PageBreak(),
        heading("5.1. Поиск перехода на квадратной решётке" if square else
                "6.1. Поиск перехода на кубической решётке"),
        text(f"На рисунке {transition_index} сравниваем все размеры. "
             "При низкой температуре на верхнем графике кривая самой большой "
             "решётки выше остальных. При нагревании она проходит под кривыми "
             "меньших размеров. Между этими режимами и ищем переход."),
        figure(f"transition{suffix}",
               f"Рис. {transition_index}. Сверху величина $S_M(T)$ из (10), снизу "
               "теплоёмкость из (8). Отрезки показывают ошибку среднего по запускам. "
               "Пунктир отмечает значение для бесконечной решётки.",
               width=WIDTH),
        table_caption(f"Таблица {peaks_table}. Максимумы теплоёмкости"),
        table([
            ["Сторона $M$", "Температура максимума", "Теплоёмкость $c$"],
            *[
                [f"${point.lattice.side}$", value(point.temperature),
                 value(point.heat_capacity.mean, 3)]
                for point in peaks
            ],
        ], [120, 166, WIDTH - 286]),
        text(heat_comment),
        PageBreak(),
    ]


def interpolation_example(results: ExperimentResults) -> list[Flowable]:
    if not results.crossings:
        return []
    crossing = results.crossings[-1]
    small, large = crossing.sizes
    previous = results.parameters.temperatures[0]
    for current in results.parameters.temperatures[1:]:
        if previous <= crossing.temperature <= current:
            first = (results.points[large, previous].scaled_mode.mean
                     - results.points[small, previous].scaled_mode.mean)
            second = (results.points[large, current].scaled_mode.mean
                      - results.points[small, current].scaled_mode.mean)
            if first > 0 >= second:
                return [
                    text(f"Например, для квадратных решёток $M={small}$ и $M={large}$ "
                         f"разность $D$ равна {value(first, 5)} при {value(previous)} "
                         f"и {value(second, 5)} при {value(current)}. Подстановка "
                         f"в (11) даёт {value(crossing.temperature, 4)}."),
                ]
        previous = current
    return []


def crossing_rows(results: ExperimentResults, label: str) -> list[list[str]]:
    return [
        [
            label, f"${crossing.sizes[0]}$ и ${crossing.sizes[1]}$",
            value(crossing.temperature, 3),
            interval(crossing.lower, crossing.upper, 3),
        ]
        for crossing in results.crossings
    ]


def comparison(flat: ExperimentResults, cube: ExperimentResults) -> list[Flowable]:
    return [
        heading("7. Температура перехода и сравнение с теорией"),
        subheading("Число из пересечения кривых"),
        text(r"Берём разность $D(T)=S_{M_2}(T)-S_{M_1}(T)$ для двух соседних "
             "размеров. Ниже перехода эта разность положительная, выше она "
             "становится отрицательной. Соединяем две соседние точки с разными "
             r"знаками прямой. $T_a$ и $T_b$ обозначают температуры этих точек. "
             "Берём промежуток, где разность быстрее всего падает через ноль.",
             LEAD),
        equation(r"T_\ast = T_a + (T_b-T_a)\,"
                 r"\dfrac{D(T_a)}{D(T_a)-D(T_b)}", 11),
        *interpolation_example(flat),
        table_caption("Таблица 7. Пересечения кривых и разброс оценок"),
        table([
            ["Решётка", "Стороны", "Пересечение", "Средние 68% повторных оценок"],
            *crossing_rows(flat, "Квадратная"),
            *crossing_rows(cube, "Кубическая"),
        ], [94, 85, 100, WIDTH - 279]),
        text(f"Для каждой пары {flat.parameters.bootstrap_samples} раз собирали новый "
             "набор из готовых запусков и пересчитывали пересечение. Набор мог "
             "содержать один запуск несколько раз. Число запусков с каждым "
             "типом старта сохранялось. Так получен диапазон в таблице. "
             "Разница между парами показывает влияние размера решётки."),
        subheading("Откуда берутся значения для бесконечной решётки"),
        text(r"Положим $s_i=2n_i-1$. Знак $+1$ соответствует частице, $-1$ пустой "
             "ячейке. При подстановке в (1) из каждой пары получается постоянное "
             "слагаемое, слагаемые с одним знаком и произведение двух знаков.", LEAD),
        equation(r"E=-\dfrac{dV}{4}-\dfrac{d}{2}\sum_i s_i"
                 r"-\dfrac{1}{4}\sum_{\langle i,j\rangle}s_i s_j", 12),
        text(r"При половинном заполнении сумма знаков равна нулю. Постоянная "
             r"добавка не меняет разности энергий. Остаётся модель Изинга с $J=1/4$. "
             "Для квадратной решётки решение Онзагера [3] даёт следующее условие "
             "и температуру.", LEAD),
        equation(r"\sinh\!\left(\dfrac{2J}{T_\mathrm{c}}\right)=1"
                 r"\quad\Rightarrow\quad T_\mathrm{c}^{(2D)}"
                 r"=\dfrac{1}{2\ln(1+\sqrt{2})}\approx0{,}567296", 13),
        text(r"Для кубической решётки опубликована численная оценка "
             r"$K_\mathrm{c}=J/T_\mathrm{c}=0{,}221654626$ [6]. "
             "Подставляем энергию связи этой модели.", LEAD),
        equation(r"T_\mathrm{c}^{(3D)}=\dfrac{1}{4K_\mathrm{c}}\approx1{,}127881", 14),
        PageBreak(),
    ]


def conclusions(flat: ExperimentResults, cube: ExperimentResults) -> list[Flowable]:
    flat_sizes = "$" + ",\\ ".join(map(str, flat.parameters.sizes)) + "$"
    cube_sizes = "$" + ",\\ ".join(map(str, cube.parameters.sizes)) + "$"
    return [
        heading("8. Выводы"),
        text("1. При охлаждении частицы образуют плотную полосу на плоскости "
             "или плотный слой в кубе. При нагревании число связей уменьшается "
             "и занятые ячейки распределяются по решётке более равномерно."),
        text(f"2. Для квадратных решёток со сторонами {flat_sizes} "
             f"получили {crossing_range(flat)}. Точное значение "
             f"{value(ISING_TEMPERATURE, 6)} лежит в этом широком диапазоне. "
             "Оценки для двух пар размеров отличаются заметно сильнее, "
             "чем повторные оценки для одной пары."),
        text(f"3. Для кубов со сторонами {cube_sizes} получили {crossing_range(cube)}. "
             "Численный "
             f"ориентир {value(ISING_TEMPERATURE_3D, 6)} близок к пересечениям. "
             "В кубе переход происходит примерно при вдвое большей температуре, "
             "чем на плоскости."),
        text("4. Проверка с полным перебором показала, что расчёт воспроизводит "
             "среднюю энергию и её разброс. Запуски из случайной расстановки и "
             "плотного слоя дали близкую энергию после начального участка. "
             "Положение максимума теплоёмкости меняется с размером, поэтому "
             "температуру перехода оценивали по распределению частиц."),
        text("5. Оценки относятся к половинному заполнению и периодическим "
             "границам. Чтобы уточнить температуру для бесконечной решётки, "
             "понадобятся большие размеры и более длинные запуски. Свипы считают "
             "попытки переноса, а перевод этого счёта в физическое время требует "
             "отдельной модели движения."),
        heading("Источники"),
        text("[1] Попов П. В. Цифровизация физических процессов. Программа курса "
             "и задания ВШПИ, 2026. С. 10-11, 14-15."),
        text('[2] Metropolis N. et al. Equation of State Calculations by Fast '
             'Computing Machines. <link href="https://doi.org/10.1063/1.1699114" '
             'color="#163c56">J. Chem. Phys. 21, 1087-1092 (1953).</link>'),
        text('[3] Onsager L. Crystal Statistics. I. A Two-Dimensional Model with an '
             'Order-Disorder Transition. '
             '<link href="https://doi.org/10.1103/PhysRev.65.117" '
             'color="#163c56">Phys. Rev. 65, 117-149 (1944).</link>'),
        text('[4] Wu T. T., McCoy B. M., Tracy C. A., Barouch E. Spin-spin correlation '
             'functions for the two-dimensional Ising model. '
             '<link href="https://doi.org/10.1103/PhysRevB.13.316" '
             'color="#163c56">Phys. Rev. B 13, 316-374 (1976).</link>'),
        text('[5] Hasenbusch M. Finite size scaling study of lattice models '
             'in the three-dimensional Ising universality class. '
             '<link href="https://doi.org/10.1103/PhysRevB.82.174433" '
             'color="#163c56">Phys. Rev. B 82, 174433 (2010).</link>'),
        text('[6] Ferrenberg A. M., Xu J., Landau D. P. Pushing the limits of Monte '
             'Carlo simulations for the three-dimensional Ising model. '
             '<link href="https://doi.org/10.1103/PhysRevE.97.043301" '
             'color="#163c56">Phys. Rev. E 97, 043301 (2018).</link>'),
    ]


def build_report(
    flat: ExperimentResults, cube: ExperimentResults,
    flat_checks: tuple[ValidationPoint, ...], cube_checks: tuple[ValidationPoint, ...],
) -> None:
    """Собрать отчёт из расчётов на квадратной и кубической решётках."""
    for name, weight in ((FONT, "normal"), (BOLD, "bold")):
        properties = FontProperties(family="DejaVu Sans", weight=weight)
        path = font_manager.findfont(properties)
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for result, suffix in ((flat, ""), (cube, "_3d")):
        for name, chart in create_figures(result).items():
            chart.savefig(FIGURES_DIR / f"{name}{suffix}.png", dpi=FIGURE_DPI)
            plt.close(chart)
    document = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, topMargin=46,
                                 bottomMargin=59, leftMargin=MARGIN, rightMargin=MARGIN)
    story = (
        introduction(flat, cube) + model() + method(flat_checks, cube_checks)
        + sampling_page(flat, cube) + observables()
        + dimension_results(flat, square=True) + dimension_results(cube, square=False)
        + comparison(flat, cube) + conclusions(flat, cube)
    )
    document.build(story, onFirstPage=cover, onLaterPages=footer)
    print(f"Отчёт собран: {PDF_PATH}")


def main() -> None:
    print("Считаем квадратные решётки.", flush=True)
    flat = run_experiments()
    print("Считаем кубические решётки.", flush=True)
    cube = run_experiments(SCAN_3D)
    flat_checks = run_validation()
    cube_checks = run_validation(CHECK_CUBE, SCAN_3D.snapshot_temperatures)
    build_report(flat, cube, flat_checks, cube_checks)


if __name__ == "__main__":
    main()
