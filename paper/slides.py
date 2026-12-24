"""Build paper/slides.pptx. Charts are native PowerPoint charts filled from reports/tables."""

import re
from pathlib import Path

import polars as pl
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import (
    XL_CHART_TYPE,
    XL_LABEL_POSITION,
    XL_LEGEND_POSITION,
    XL_TICK_LABEL_POSITION,
    XL_TICK_MARK,
)
from pptx.enum.dml import MSO_THEME_COLOR as TC
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

PAPER = Path(__file__).resolve().parent
THEME = {"dk1": "16262E", "lt1": "FFFFFF", "dk2": "4F5F67", "lt2": "EEF3F5", "accent1": "257DE0",
         "accent2": "F47230", "accent3": "00A383", "accent4": "9FB0B8", "accent5": "0F3D4C",
         "accent6": "EE7FAC"}  # fmt: skip
INK, WHITE, MUTED, PALE = TC.TEXT_1, TC.BACKGROUND_1, TC.TEXT_2, TC.BACKGROUND_2
BLUE, ORANGE, GREEN, GREY, DEEP = (
    TC.ACCENT_1, TC.ACCENT_2, TC.ACCENT_3, TC.ACCENT_4, TC.ACCENT_5,
)  # fmt: skip
LEFT, WIDTH = 0.6, 12.13


def read(name: str) -> pl.DataFrame:
    return pl.read_csv(PAPER.parent / f"reports/tables/{name}.csv", infer_schema_length=None)


def base() -> Presentation:
    """Default template turned into a 16:9 deck with our fonts, colours and title position."""
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    master = prs.slide_master
    part = next(r.target_part for r in master.part.rels.values() if r.reltype.endswith("/theme"))
    xml = part.blob.decode()
    for name, value in THEME.items():
        xml = re.sub(rf"<a:{name}>.*?</a:{name}>",
                     f'<a:{name}><a:srgbClr val="{value}"/></a:{name}>', xml, flags=re.S)  # fmt: skip
    xml = re.sub(r'(<a:(?:major|minor)Font>\s*<a:latin typeface=)"[^"]*"', r'\1"Arial"', xml)
    part._blob = xml.encode()
    keep = {"Title Only"}
    for layout in list(prs.slide_layouts):
        if layout.name not in keep:
            prs.slide_layouts.remove(layout)
    for owner in (master, prs.slide_layouts[0]):
        for shape in list(owner.placeholders):
            kind = shape.placeholder_format.type
            if "TITLE" in str(kind):
                box(shape, LEFT, 0.45, WIDTH, 1.0)
            elif "SLIDE_NUMBER" in str(kind):
                box(shape, 12.0, 6.95, 0.73, 0.3)
            elif "BODY" in str(kind):
                box(shape, LEFT, 1.7, WIDTH, 5)
            else:
                shape._element.getparent().remove(shape._element)
    style = master._element.find(qn("p:txStyles")).find(qn("p:titleStyle")).find(qn("a:lvl1pPr"))
    style.set("algn", "l")
    run = style.find(qn("a:defRPr"))
    run.set("sz", "3000")
    run.set("b", "1")
    return prs


def box(shape, x: float, y: float, w: float, h: float) -> None:
    shape.left, shape.top, shape.width, shape.height = map(Inches, (x, y, w, h))


prs = base()


def slide(title: str, who: str, notes: str, dark: bool = False):
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = title
    s.shapes.title.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    s.shapes.title.text_frame.margin_left = Emu(0)
    if dark:
        s.background.fill.solid()
        s.background.fill.fore_color.theme_color = DEEP
        s.shapes.title.text_frame.paragraphs[0].runs[0].font.color.theme_color = WHITE
    s.notes_slide.notes_text_frame.text = f"Presenter: {who}\n\n{notes.strip()}"
    return s


def text(s, x, y, w, h, content, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, gap=8):  # fmt: skip
    """Text box. `content` is a string or a list of paragraphs; **bold** is understood."""
    t = s.shapes.add_textbox(*map(Inches, (x, y, w, h))).text_frame
    fill_text(t, content, size, color, bold, align, anchor, gap)
    t.margin_left = t.margin_right = t.margin_top = t.margin_bottom = Emu(0)
    return t


def fill_text(t, content, size, color, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
              gap=8):  # fmt: skip
    t.word_wrap, t.vertical_anchor = True, anchor
    for i, line in enumerate([content] if isinstance(content, str) else content):
        p = t.paragraphs[0] if i == 0 else t.add_paragraph()
        p.alignment, p.space_after = align, Pt(gap)
        for j, piece in enumerate(re.split(r"\*\*", line)):
            if piece:
                r = p.add_run()
                r.text, r.font.size, r.font.bold = piece, Pt(size), bold or j % 2 == 1
                r.font.color.theme_color = color


def card(s, x, y, w, h, fill=PALE, content=None, size=16, color=INK, shape=MSO_SHAPE.RECTANGLE,
         align=PP_ALIGN.LEFT, bold=False, anchor=MSO_ANCHOR.MIDDLE):  # fmt: skip
    c = s.shapes.add_shape(shape, *map(Inches, (x, y, w, h)))
    c.fill.solid()
    c.fill.fore_color.theme_color = fill
    c.line.fill.background()
    c.shadow.inherit = False
    if content is not None:
        t = c.text_frame
        t.margin_left = t.margin_right = Inches(0.08 if w < 1.5 else 0.25)
        fill_text(t, content, size, color, bold, align, anchor, 6)
    return c


def big(s, x, y, w, number, label, color=BLUE, label_color=INK):
    text(s, x, y, w, 1.0, number, size=60, color=color, bold=True)
    text(s, x, y + 1.05, w, 1.0, label, size=16, color=label_color)


def chart(s, x, y, w, h, kind, cats, series, colors, title=None, fmt="0.00", labels=True,
          low=None, high=None, gap=60, overlap=None, legend=True, axis_title=None, unit=None):  # fmt: skip
    d = CategoryChartData()
    d.categories = cats
    for name, values in series.items():
        d.add_series(name, values)
    c = s.shapes.add_chart(kind, *map(Inches, (x, y, w, h)), d).chart
    c.font.size = Pt(13)
    c.font.color.theme_color = MUTED
    c.has_title = title is not None
    if title:
        c.chart_title.text_frame.text = title
        f = c.chart_title.text_frame.paragraphs[0].runs[0].font
        f.size, f.bold = Pt(15), True
        f.color.theme_color = INK
    c.has_legend = legend and len(series) > 1
    if c.has_legend:
        c.legend.position, c.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        c.legend.font.size = Pt(13)
    v, k = c.value_axis, c.category_axis
    v.major_gridlines.format.line.color.rgb = RGBColor.from_string("E1E7EA")
    v.format.line.fill.background()
    k.format.line.color.theme_color = GREY
    k.has_major_gridlines = False
    k.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    if low is not None:
        v.minimum_scale = low
    if high is not None:
        v.maximum_scale = high
    if unit:
        v.major_unit = unit
    v.tick_labels.number_format, v.tick_labels.number_format_is_linked = fmt, False
    if axis_title:
        k.has_title = True
        k.axis_title.text_frame.text = axis_title
        f = k.axis_title.text_frame.paragraphs[0].runs[0].font
        f.size, f.bold = Pt(13), False
        f.color.theme_color = MUTED
    plot = c.plots[0]
    line = kind == XL_CHART_TYPE.LINE
    if not line:
        plot.gap_width = gap
        if overlap is not None:
            plot.overlap = overlap
    for ser, color in zip(plot.series, colors, strict=True):
        if line:
            ser.format.line.color.theme_color, ser.format.line.width = color, Pt(2.5)
            ser.smooth = False
        else:
            ser.invert_if_negative = False
            ser.format.fill.solid()
            ser.format.fill.fore_color.theme_color = color
    if labels:
        plot.has_data_labels = True
        plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
        plot.data_labels.font.size = Pt(13)
        plot.data_labels.font.color.theme_color = INK
        stacked = kind in (XL_CHART_TYPE.BAR_STACKED, XL_CHART_TYPE.COLUMN_STACKED)
        if not stacked:
            plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
            v.visible = False
            v.has_major_gridlines = False
    return c


COLUMN, BAR, STACKED, LINE = (XL_CHART_TYPE.COLUMN_CLUSTERED, XL_CHART_TYPE.BAR_CLUSTERED,
                              XL_CHART_TYPE.BAR_STACKED, XL_CHART_TYPE.LINE)  # fmt: skip
models = {r["model"]: r for r in read("test_models").to_dicts()}
rule, logit = models["hour_rule"], models["logit_vm"]

# 1 ------------------------------------------------------------------------------------------
s = slide("What looks like early warning", "Borjan", """
Welcome. We studied early warning of sepsis with public intensive care data from the PhysioNet
Challenge 2019. Our question was not "how high can we score?" but "what does a good score on these
data actually mean?". The talk has three parts: the problem and the data, our own model, and five
ways to mislead yourself.""", dark=True)  # fmt: skip
box(s.shapes.title, LEFT, 2.3, 11.5, 1.0)
s.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(48)
text(s, LEFT, 3.5, 10.5, 1.2, "An interpretable hazard model for sepsis, and five ways the "
     "PhysioNet 2019 data can mislead", size=24, color=WHITE)  # fmt: skip
text(s, LEFT, 5.7, 10, 0.5, "Borjan Dimeski, Andrej, Martin", size=18, color=WHITE)

# 2 ------------------------------------------------------------------------------------------
s = slide("A clock earns most of the challenge score", "Borjan", f"""
The main result first. This rule looks at nothing but the ICU hour: from hour 54 on, it raises an
alarm for everyone. On test patients it reaches a utility of {rule['utility']:.3f}. Our logistic
model with 37 patient features reaches {logit['utility']:.3f}, and boosted trees with 262 features
{models['lgbm_all']['utility']:.3f}. Zero means never alarming, one means perfect alarms.
The best official score in the challenge was 0.360, on other, hidden patients.
The rest of the talk explains why this happens and how we found out.""")  # fmt: skip
big(s, LEFT, 2.0, 3.6, f"{rule['utility']:.2f}", ["**Alarm for everyone from hour 54**", "No patient information at all"], ORANGE)  # fmt: skip
big(s, 4.8, 2.0, 3.6, f"{logit['utility']:.2f}", ["**Our logistic model**", "37 clinical and missingness features, plus ICU time"])  # fmt: skip
big(s, 9.0, 2.0, 3.7, f"{models['lgbm_all']['utility']:.2f}", ["**Boosted trees**", "262 features, including ICU time"])  # fmt: skip
card(s, LEFT, 5.2, WIDTH, 1.1, content="Utility on test patients: 0 = never alarm, 1 = best possible alarms. We ask how much of a score describes the **patient**, and how much the **data collection**.", size=18)  # fmt: skip

# 3 ------------------------------------------------------------------------------------------
s = slide("The challenge rewards alarms close to onset", "Borjan", """
Each hour we decide: alarm or no alarm. Alarms count from 12 hours before to 3 hours after clinical
onset, and most of all 6 hours before. Missing a case costs up to 2 points. Each false alarm hour
costs only 0.05. The label in the data is already shifted: it turns positive 6 hours before onset.
We call that hour T. Everything we predict refers to T.""")  # fmt: skip
x0, per_h = 1.2, 0.52


def at(hour: float) -> float:
    return x0 + (hour + 16) * per_h


card(s, at(-16), 3.0, 4 * per_h, 0.8, GREY, "Too early", 14, INK, align=PP_ALIGN.CENTER)
card(s, at(-12), 3.0, 15 * per_h, 0.8, GREEN, "Alarm is rewarded", 16, WHITE, align=PP_ALIGN.CENTER, bold=True)  # fmt: skip
card(s, at(3), 3.0, 2 * per_h, 0.8, GREY, "Too late", 14, INK, align=PP_ALIGN.CENTER)
for hour, top, bottom in ((-12, "−12 h", ""), (-6, "−6 h", "Label turns positive (T)\nBest moment: +1"), (0, "0", "Clinical onset"), (3, "+3 h", "")):  # fmt: skip
    text(s, at(hour) - 0.6, 2.5, 1.2, 0.4, top, 16, INK, True, PP_ALIGN.CENTER)
    if bottom:
        text(s, at(hour) - 1.5, 4.0, 3.0, 0.8, bottom.split("\n"), 14, MUTED, align=PP_ALIGN.CENTER, gap=2)  # fmt: skip
for i, (n, label) in enumerate((("−2", "at worst, for a missed case"), ("−0.05", "for each false alarm hour"))):  # fmt: skip
    text(s, LEFT + i * 6.2, 5.4, 2.4, 0.9, n, 44, ORANGE, True)
    text(s, LEFT + (1.3 if i == 0 else 8.4), 5.65, 3.8, 0.5, label, 18)

# 4 ------------------------------------------------------------------------------------------
s = slide("Top teams did worse than silence at a new hospital", "Andrej", """
We read the challenge papers by decision. Two things stand out. First, the top scores are within
0.03 of each other, so they cannot be ranked reliably. Second, hospital C, which nobody had seen.
All four papers that report it are below zero there: raising no alarm at all would have been better.
Ranking still worked at C for Singh et al., with an AUROC of about 0.8. The alarms did not.
The winners also reported that a model using only time reaches 0.282.""")  # fmt: skip
teams = {"Du et al.": (0.409, 0.396, -0.042), "Zabihi et al.": (0.422, 0.395, -0.146),
         "Singh et al.": (0.401, 0.407, -0.094), "Yang et al.": (0.430, 0.422, -0.048)}  # fmt: skip
chart(s, LEFT, 1.6, 8.0, 5.2, COLUMN, list(teams),
      {f"Hospital {h}": [v[i] for v in teams.values()] for i, h in enumerate("ABC")},
      [BLUE, GREY, ORANGE], "Official utility on hidden test patients", low=-0.25, high=0.5, overlap=-5)  # fmt: skip
text(s, 9.1, 2.1, 3.6, 4.2, ["**Known hospitals A and B**", "Around 0.4 for everyone. The gaps are too small to rank.", "", "**New hospital C**", "All below 0. Never alarming would have been better."], 18)  # fmt: skip

# 5 ------------------------------------------------------------------------------------------
rates = read("eda_event_rates")
ends = read("eda_last_hours").pivot("septic", index="last_hour", values="patients")
ends = ends.with_columns(pl.col("last_hour").cast(pl.Int64))
ends = pl.DataFrame({"last_hour": list(range(0, 101))}).join(ends, on="last_hour", how="left").fill_null(0)  # fmt: skip
s = slide("Records without sepsis stop at hour 60", "Borjan", """
This is the most important plot in our project. It counts how many records end at each ICU hour.
397 records of training patients without sepsis end at hour 59. At hour 60 it is 4. Septic patients
have no such limit. So whoever is still in the data at hour 65 is almost surely septic.
On the right, the consequence: the event rate jumps more than tenfold. 37% of all events happen at
hour 60 or later. We simulated two explanations. If long stays had been cut at hour 60, thousands
of records would pile up at hour 59. They do not. So we think long stays were left out. Only the
organisers could confirm that.""")  # fmt: skip
c = chart(s, LEFT, 1.6, 6.6, 5.2, LINE, [str(h) if h % 10 == 0 else " " for h in ends["last_hour"]],
          {"Not septic": ends["false"].to_list(), "Septic": ends["true"].to_list()}, [BLUE, ORANGE],
          "Training patients by last recorded hour", "#,##0", labels=False, axis_title="ICU hour")  # fmt: skip
skip = c.category_axis._element.makeelement(qn("c:tickLblSkip"), {"val": "1"})
c.category_axis._element.find(qn("c:noMultiLvlLbl")).addprevious(skip)
c.category_axis.major_tick_mark = XL_TICK_MARK.NONE
c.category_axis.tick_labels.offset = 50
c.category_axis.tick_labels.font.size = Pt(13)
c.category_axis._element.find(qn("c:txPr")).find(qn("a:bodyPr")).set("rot", "0")
order = ["0-6 h", "7-12 h", "13-24 h", "25-48 h", "49-59 h", "60+ h"]
chart(s, 7.4, 1.6, 5.4, 5.2, COLUMN, order,
      {f"Hospital {h}": rates.filter(hospital=h)["per_1000"].to_list() for h in "AB"}, [BLUE, GREY],
      "Sepsis events per 1,000 hours at risk", "0.0", overlap=-5, gap=40).plots[0].data_labels.font.size = Pt(11)  # fmt: skip

# 6 ------------------------------------------------------------------------------------------
s = slide("Our model asks one question every hour", "Andrej", """
The discrete-time hazard: given that the label has not turned positive yet, what is the probability
that it does so in this hour? Each patient becomes a row of zeros and at most one 1, at hour T.
Hours after T are removed, because the question no longer makes sense. The likelihood is the product
of these conditional probabilities, which is exactly a logistic regression on patient-hours.
We wrote the fitting code ourselves and checked it against statsmodels. For a 6-hour risk we keep
the current measurements and move only the clock forward.""")  # fmt: skip
card(s, LEFT, 1.7, WIDTH, 1.2, DEEP, "log-odds of an event this hour  =  baseline for the ICU period  +  features × coefficients", 20, WHITE, align=PP_ALIGN.CENTER)  # fmt: skip
text(s, LEFT, 3.3, 9, 0.4, "One septic patient in the training data", 16, MUTED)
for i in range(12):
    event, after = i == 8, i > 8
    card(s, LEFT + i * 1.01, 3.8, 0.93, 0.85, ORANGE if event else (PALE if after else BLUE),
         "–" if after else str(int(event)), 22, MUTED if after else WHITE, align=PP_ALIGN.CENTER, bold=True)  # fmt: skip
text(s, LEFT, 4.8, 8.0, 0.4, "At risk: not yet positive", 14, MUTED)
text(s, LEFT + 8 * 1.01 - 0.3, 4.8, 1.5, 0.4, "Hour T", 14, INK, True, PP_ALIGN.CENTER)
text(s, LEFT + 9 * 1.01 + 0.3, 4.8, 2.7, 0.4, "Removed", 14, MUTED)
text(s, LEFT, 5.6, WIDTH, 1.2, ["**6-hour risk:** combine the next six hazards, but keep the current measurements. Only the clock moves.", "**Second model:** logistic regression for “positive within the next 6 hours”."], 18)  # fmt: skip

# 7 ------------------------------------------------------------------------------------------
co = {r["term"]: r for r in read("model_coefficients").filter(model="hazard_vm_48").to_dicts()}
terms = ["never_lactate", "map", "log_preicu", "fio2", "wbc_high", "hr", "temp_high", "resp"]
s = slide("Clinical signs point the right way, but weakly", "Andrej", f"""
These are coefficients of the hazard model for the first 48 hours, per standard deviation.
Fast breathing, fever, high heart rate and white cells go with more risk, higher blood pressure with
less. That agrees with clinical knowledge. The largest bar is not physiology: "lactate never
measured yet" has an odds ratio of {co['never_lactate'] and 2.718281828 ** co['never_lactate']['coefficient']:.2f}. It is a yes/no variable, so its size is not directly
comparable, but the message is clear: the model learns from what doctors order.
Intervals for all 37 features are in the paper. Coefficients are associations, not causes.""")  # fmt: skip
short = {"never_lactate": "Lactate never measured yet (yes/no)", "map": "Mean arterial pressure", "log_preicu": "Hours in hospital before ICU", "fio2": "Oxygen fraction (FiO2)", "wbc_high": "White cells above 12", "hr": "Heart rate", "temp_high": "Temperature above 37.5", "resp": "Respiratory rate"}  # fmt: skip
terms.sort(key=lambda t: co[t]["coefficient"])
chart(s, LEFT, 1.6, 8.2, 5.2, BAR, [short[t] for t in terms],
      {"Log odds ratio": [co[t]["coefficient"] for t in terms]}, [BLUE],
      "Hazard model, first 48 hours: change in log-odds", low=-1.1, high=0.5, gap=45)  # fmt: skip
text(s, 9.2, 2.1, 3.5, 4.4, ["**Septic patients differ early**", "Heart rate is 3.9 beats higher 24 hours before the label. There is no sudden change to catch.", "", "**The strongest signal is a decision**", "Ordering a lactate test is something a clinician does, not something a patient has."], 18)  # fmt: skip

# 8 ------------------------------------------------------------------------------------------
sim = {r["scenario"]: r for r in read("simulation_recovery").filter(term="x1").to_dicts()}
s = slide("On synthetic data the code finds the truth", "Martin", f"""
Before real data we rehearsed. We simulated patients with known coefficients, 1,000 times, and ran
the same code. The bias is below 0.3% for all coefficients, and 95% intervals contain the truth in
93.4 to 95.9% of cases. Then we broke things on purpose. Keeping rows after the event as
positive shrinks the coefficient by {-sim['after_event_as_1']['bias_pct']:.0f}%. A feature that is measured in only 15% of hours loses a
third of its effect. That matters for our lab values: small coefficients may partly reflect rare
measurement. A simulation checks the code. It says nothing about medicine.""")  # fmt: skip
names = {"correct": "Everything correct", "clipped": "Extreme values clipped", "after_event_as_0": "Hours after event kept as 0", "hidden_differences": "Hidden patient differences", "shifted_ahead": "Features from the next hour", "after_event_as_1": "Hours after event kept as 1", "sparse_measurements": "Measured in 15% of hours"}  # fmt: skip
keys = list(names)[::-1]
chart(s, LEFT, 1.6, 7.8, 5.2, BAR, [names[k] for k in keys],
      {"Error": [sim[k]["bias_pct"] / 100 for k in keys]}, [ORANGE],
      "Error in a known coefficient", "0%", low=-0.42, high=0.12, gap=45)  # fmt: skip
big(s, 8.9, 1.9, 3.8, f"{sim['correct']['coverage'] * 100:.1f}%", ["**of the 95% intervals contain the truth**", "1,000 simulated datasets, feature 1"])  # fmt: skip
text(s, 8.9, 4.7, 3.8, 1.8, "Lesson for real data: weak lab coefficients may partly come from rare measurement.", 18)  # fmt: skip

# 9 ------------------------------------------------------------------------------------------
lk = {(r["metric"], r["risk"]): r["estimate"] for r in read("test_leakage").filter(feature_set="values_missingness").to_dicts()}  # fmt: skip
s = slide("Trap 1: a “6-hour risk” that sees the future", "Andrej", f"""
To get a 6-hour risk one can multiply six hourly hazards. The rows for those six hours are already
in the table, so the mistake is easy: we use measurements nobody has yet. The model is the same in
both bars, only the inputs differ. The AUROC rises from {lk['auroc', 'frozen']:.3f} to {lk['auroc', 'leaky']:.3f}, and among patients at the
same ICU hour from {lk['auroc_same_hour', 'frozen']:.3f} to {lk['auroc_same_hour', 'leaky']:.3f}. The dangerous part is that the inflated number looks plausible.
Nobody would question it.""")  # fmt: skip
chart(s, LEFT, 1.6, 7.4, 5.2, COLUMN, ["All patient-hours", "Same ICU hour"],
      {"Honest: current values": [lk["auroc", "frozen"], lk["auroc_same_hour", "frozen"]],
       "Leaky: real future values": [lk["auroc", "leaky"], lk["auroc_same_hour", "leaky"]]},
      [BLUE, ORANGE], "AUROC on test patients", "0.000", low=0.5, high=0.85, overlap=-5, gap=80)  # fmt: skip
text(s, 8.6, 2.1, 4.1, 4.3, ["**Same model, other inputs**", "The leaky version uses measurements from the next 6 hours.", "", "**A small, believable gain**", "0.798 does not look suspicious. That makes it dangerous.", "", "Bars start at 0.5, the value of guessing."], 18)  # fmt: skip

# 10 -----------------------------------------------------------------------------------------
rs = {(r["model"], r["arm"]): r["estimate"] for r in read("validation_row_split").filter(target="y_window", metric="auroc").to_dicts()}  # fmt: skip
s = slide("Trap 2: splitting rows instead of patients", "Martin", f"""
Both versions are scored on exactly the same rows. The only difference: with a row split, other
hours of the same patients were in the training data. Logistic regression gains almost nothing.
Flexible trees jump from {rs['Flexible trees', 'patient split']:.2f} to {rs['Flexible trees', 'row split']:.2f}. They recognise the patient. If we had tested only our own
simple model, we would have called row splitting harmless.
A published paper reports 0.96 on these data, and its text describes a row split. We repeated its
steps: 0.966 with rows, 0.793 with patients. We did not run their code, so this is a sufficient
explanation and not a proof. These numbers are from validation patients.""")  # fmt: skip
chart(s, LEFT, 1.6, 7.4, 5.2, COLUMN, ["Logistic regression", "Flexible trees"],
      {arm.capitalize(): [rs[m, arm] for m in ("Logistic regression", "Flexible trees")] for arm in ("patient split", "row split")},
      [BLUE, ORANGE], "AUROC on identical validation rows", "0.000", low=0.5, high=1.0, overlap=-5, gap=80)  # fmt: skip
text(s, 8.6, 2.1, 4.1, 4.3, ["**A flexible model memorises patients**", "Age, hours before ICU and ICU hour alone reach 0.904 with a row split.", "", "**A published 0.96**", "Repeating the steps described in one paper gives 0.966 by row, 0.793 by patient.", "", "Bars start at 0.5."], 18)  # fmt: skip

# 11 -----------------------------------------------------------------------------------------
ho = {r["term"]: r for r in read("model_hospitals").to_dicts()}
s = slide("Trap 3: gaps in the data speak the local dialect", "Borjan", """
Septic patients are tested more often, so the gaps carry information. But they describe what doctors
do, and hospitals differ. "Lactate never measured" lowers the risk in hospital A and raises it in B.
For pH it is the other way round. On validation patients the missingness features seemed to help
within hospital A, by 0.020 AUROC. On test patients that shrank to 0.006, with an interval that
includes zero. We expected a gain at home and a loss abroad. We could confirm neither for the
logistic model. We report the test result.""")  # fmt: skip
chart(s, LEFT, 1.6, 7.4, 5.2, COLUMN, ["Lactate never measured yet", "pH never measured yet"],
      {"Hospital A": [ho[t]["coefficient"] for t in ("never_lactate", "never_ph")], "Hospital B": [ho[t]["coefficient_B"] for t in ("never_lactate", "never_ph")]},
      [BLUE, ORANGE], "Change in log-odds of sepsis, model fitted per hospital", low=-2.0, high=0.8, overlap=-5, gap=80)  # fmt: skip
text(s, 8.6, 2.1, 4.1, 4.3, ["**Same gap, opposite meaning**", "Missingness records habits of the hospital.", "", "**No gain we could confirm**", "Training and testing in A: AUROC +0.020 on validation, only +0.006 on test patients (−0.008 to 0.020)."], 18)  # fmt: skip

# 12 -----------------------------------------------------------------------------------------
names12 = {"hour_rule": "Alarm from hour 54", "logit_vm_notime": "Logistic, no ICU time", "logit_vm": "Logistic", "hazard_vm": "Hazard", "lgbm_all": "Boosted trees, 262 features"}  # fmt: skip
keys = list(names12)[::-1]
s = slide("Trap 4: after hour 60 the clock does the work", "Borjan", f"""
Here we split the utility by when it is earned. The orange part comes from hour 60 and later, and it
is practically the same for the clock rule and for every model that sees ICU time. In the first 48 hours, where a warning
would really help, our logistic model earns only {logit['utility_to_48h']:.3f}.
The same happens to the AUROC. Time alone gets 0.717. If we compare only patients at the same ICU
hour, time alone gets exactly 0.5, and the logistic model drops from {logit['auroc']:.3f} to {logit['auroc_same_hour']:.3f}.
The models do know something: the logistic model beats the rule by 0.063, and the interval excludes
zero. But most of the score is the clock.""")  # fmt: skip
chart(s, LEFT, 1.6, 8.0, 5.2, STACKED, [names12[k] for k in keys],
      {label: [models[k][col] for k in keys] for label, col in (("Hours 1–48", "utility_to_48h"), ("49–59", "utility_49_59h"), ("60 and later", "utility_from_60h"))},
      [BLUE, GREEN, ORANGE], "Utility on test patients, by the ICU hour in which it is earned", labels=False, low=0, high=0.4, gap=45, overlap=100, unit=0.1)  # fmt: skip
big(s, 9.2, 1.9, 3.6, f"{logit['auroc']:.2f}", "AUROC of the logistic model over all patient-hours", ORANGE)  # fmt: skip
big(s, 9.2, 4.3, 3.6, f"{logit['auroc_same_hour']:.2f}", "when only patients at the same ICU hour are compared. The clock alone gets 0.50.")  # fmt: skip

# 13 -----------------------------------------------------------------------------------------
lead = {(r["model"], r["group"]): r["share_already_alarmed"] for r in read("test_lead_time").filter(hours_before_onset=0).to_dicts()}  # fmt: skip
s = slide("Trap 5: a good score, but who gets warned?", "Martin", f"""
All three alarms here disturb about 20% of patients without sepsis. For patients whose label comes
after hour 48, simply waiting warns everybody. For patients whose label comes in the first two days,
the logistic model warns {100 * lead['logit_vm', 'label by hour 48']:.0f}% before onset, boosted trees {100 * lead['lgbm_all', 'label by hour 48']:.0f}%. Those are the majority: 226 of 386.
Calibration tells a similar story. Overall we predict the right number of events. But in hospital A
21% more happen than predicted, and in B 19% fewer. The errors cancel in the total.""")  # fmt: skip
chart(s, LEFT, 1.6, 7.8, 5.2, COLUMN, ["Label in the first 48 hours", "Label after hour 48"],
      {n: [lead[m, g] for g in ("label by hour 48", "label after hour 48")] for m, n in (("hour_rule", "Clock rule"), ("logit_vm", "Logistic"), ("lgbm_all", "Boosted trees"))},
      [GREY, BLUE, GREEN], "Septic patients warned before clinical onset", "0%", low=0, high=1.1, overlap=-5, gap=60)  # fmt: skip
text(s, 8.9, 2.1, 3.8, 4.4, ["**Early cases are mostly missed**", "All three alarms disturb about 20% of patients without sepsis.", "", "**Errors cancel in totals**", "Observed over expected events: 1.03 overall, but 1.21 in hospital A and 0.81 in B."], 18)  # fmt: skip

# 14 -----------------------------------------------------------------------------------------
s = slide("A Bayesian model adds certainty, not insight", "Andrej", """
We fitted the same likelihood with priors, on a subset with 172 events and 8 features. Technically
everything is fine: the chains agree and there are no divergences. The results are nearly identical
to maximum likelihood, because the data outweigh our weak priors. What we gain is an interval for
each risk: for a typical hour the upper end is 2.4 times the lower end. We tried an alarm that
requires 80% certainty. At the same number of false alarms it was not better, 41 against 42%.
And the most important lesson: these intervals cover the coefficients only. The model does not know
that its data stop at hour 60.""")  # fmt: skip
for i, (n, a, b) in enumerate((
    ("0.67", "**Same ranking**", "Validation AUROC is 0.671 for the Bayesian model and for maximum likelihood."),
    ("2.4×", "**Visible uncertainty**", "Upper over lower end of the 95% interval of the risk, for a typical hour."),
    ("41%", "**No better alarms**", "Septic patients warned when the alarm needs 80% certainty. The posterior mean gets 42%."),
)):  # fmt: skip
    card(s, LEFT + i * 4.14, 1.8, 3.85, 3.4)
    text(s, LEFT + i * 4.14 + 0.3, 2.05, 3.3, 1.0, n, 54, BLUE, True)
    text(s, LEFT + i * 4.14 + 0.3, 3.2, 3.3, 1.9, [a, b], 17)
card(s, LEFT, 5.6, WIDTH, 0.95, DEEP, "No interval warned us that the data stop at hour 60. A plot did.", 22, WHITE, align=PP_ALIGN.CENTER, bold=True)  # fmt: skip

# 15 -----------------------------------------------------------------------------------------
s = slide("What we would tell the next student", "All", """
Five habits, one from each trap. If you remember one thing: before modelling, plot when the records
end, separately for patients with and without the outcome. It costs ten lines of code.
Our limits: two hospitals and no third one, 386 septic test patients, and we cannot prove why long
stays are missing. We do not claim a state-of-the-art model or clinical usefulness.
An AI assistant wrote most of the code and the first drafts; the repository documents every run.
Thank you. We are happy to take questions.""", dark=True)  # fmt: skip
for i, line in enumerate((
    "Plot when records end, separately for both outcomes",
    "Compare every model with a rule that knows only the clock",
    "Split by patient, and test the split with a model that can memorise",
    "For every risk about the future, check where its inputs come from",
    "Look at each hospital and period, because errors cancel in totals",
)):  # fmt: skip
    y = 1.75 + i * 0.95
    card(
        s, LEFT, y, 0.65, 0.65, ORANGE, str(i + 1), 20, WHITE, MSO_SHAPE.OVAL, PP_ALIGN.CENTER, True
    )
    text(s, LEFT + 1.0, y, 11, 0.65, line, 22, WHITE, anchor=MSO_ANCHOR.MIDDLE)

# Slide numbers and alternative text
for i, s in enumerate(prs.slides, 1):
    if i not in (1, len(prs.slides)):
        text(s, 12.1, 6.98, 0.63, 0.3, str(i), 11, MUTED, align=PP_ALIGN.RIGHT)
    for sh in s.shapes:
        if sh.has_chart:
            sh._element.nvGraphicFramePr.cNvPr.set(
                "descr", f"Chart: {sh.chart.chart_title.text_frame.text}"
            )
prs.core_properties.title = "What looks like early warning"
prs.core_properties.author = "Borjan Dimeski, Andrej, Martin"
prs.save(PAPER / "slides.pptx")
print(f"paper/slides.pptx written ({len(prs.slides)} slides)")
